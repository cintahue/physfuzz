"""
Manifold-Constrained Adversarial State Search

- mutate(state, robot_config) -> MutationResult
- mutate_batch(states, robot_config) -> List[MutationResult]
"""
import time
import numpy as np
from typing import Optional, List, Callable, Union, Tuple, Any
from dataclasses import dataclass
from physfuzz.utils import get_logger

from .types import (
    RobotConfig,
    MutationConfig,
    MutationResult,
    ManifoldConfig,
    ObjectiveConfig,
    KinematicsModel,
    HAS_TORCH,
    ArrayType,
    split_state,
    merge_state,
    clip_state
)
from .manifold import ManifoldOperator
from .constraint import (
    ConstraintInterface,
    JointLimitConstraint,
    CompositeConstraint,
    ConstraintConfig,
    BodyCollisionConstraint,
)
from .task_constraint import (
    create_walking_constraint,
    WalkingPhase,
    WalkingConstraint,
    NoPenetrationConstraint,
)
from .objective import (
    ObjectiveInterface,
    GeometricDangerObjective,
    AdaptiveDangerObjective
)

if HAS_TORCH:
    import torch

logger = get_logger("MCASS.Mutator")

class TaskConstraintMode:
    WALKING = "walking"

@dataclass
class MutatorConfig:
    mutation: MutationConfig
    manifold: ManifoldConfig
    objective: ObjectiveConfig
    constraint: ConstraintConfig
    constraint_strength: str = 'normal'  # 'weak', 'normal', 'strong', 'always'
    task_mode: str = TaskConstraintMode.WALKING
    enable_no_penetration: bool = False
    projection_min_ratio: float = 0.05
    ground_height: float = 0.0
    no_penetration_margin: float = 0.002
    no_penetration_beta: float = 50.0
    no_penetration_beta_29dof: float = 100.0
    no_penetration_margin_29dof: float = 0.005  # 5mm
    no_penetration_beta_override: float = 0.0
    no_penetration_margin_override: float = 0.0
    force_double_support: bool = False
    enable_body_collision: bool = True
    body_collision_margin: float = 0.005
    body_collision_beta: float = 50.0
    body_collision_beta_29dof: float = 80.0
    body_collision_active_only: bool = True
    body_collision_activation_distance: float = 0.05
    body_collision_fd_eps: float = 1e-4

    @classmethod
    def default(cls) -> 'MutatorConfig':
        return cls(
            mutation=MutationConfig(),
            manifold=ManifoldConfig(),
            objective=ObjectiveConfig(),
            constraint=ConstraintConfig(),
            task_mode=TaskConstraintMode.WALKING,
            enable_no_penetration=True,
            projection_min_ratio=0.05,
            no_penetration_margin=0.002,
            no_penetration_beta=50.0,
            no_penetration_beta_29dof=100.0,
            no_penetration_margin_29dof=0.005,
            no_penetration_beta_override=0.0,
            no_penetration_margin_override=0.0,
            enable_body_collision=True,
            body_collision_margin=0.005,
            body_collision_beta=50.0,
            body_collision_beta_29dof=80.0,
            body_collision_active_only=True,
            body_collision_activation_distance=0.05,
            body_collision_fd_eps=1e-4,
        )

    @classmethod
    def strong_constraint(cls) -> 'MutatorConfig':
        return cls(
            mutation=MutationConfig(),
            manifold=ManifoldConfig(),
            objective=ObjectiveConfig(),
            constraint=ConstraintConfig(always_active=True),
            task_mode=TaskConstraintMode.WALKING,
            enable_no_penetration=True,
            constraint_strength='always',
        )

class Mutator:
    def __init__(self, config: Optional[MutatorConfig] = None):
        self.config = config or MutatorConfig.default()
        self.manifold_op = ManifoldOperator(self.config.manifold)

    def _build_fk_jac(self, kinematics: KinematicsModel, foot_links: Tuple[str, str]):
        def fk_fn(q):
            return {
                foot_links[0]: kinematics.compute_foot_position(q, 'left',  normalized=True),
                foot_links[1]: kinematics.compute_foot_position(q, 'right', normalized=True)
            }
        def jac_fn(q):
            return {
                foot_links[0]: kinematics.compute_foot_jacobian(q, 'left',  normalized=True),
                foot_links[1]: kinematics.compute_foot_jacobian(q, 'right', normalized=True)
            }
        return fk_fn, jac_fn

    def _detect_phase(self, state: ArrayType, robot_config: RobotConfig, kinematics: Any) -> WalkingPhase:
        q = state[:robot_config.num_joints]
        try:
            pos_l = kinematics.compute_foot_position(q, 'left',  normalized=True)
            pos_r = kinematics.compute_foot_position(q, 'right', normalized=True)
            z_l = pos_l[2] if isinstance(pos_l, np.ndarray) else pos_l[2].item()
            z_r = pos_r[2] if isinstance(pos_r, np.ndarray) else pos_r[2].item()
            threshold = 0.05
            contact_l = z_l < threshold
            contact_r = z_r < threshold
            if contact_l and contact_r:
                return WalkingPhase.DOUBLE_SUPPORT
            elif contact_l:
                return WalkingPhase.LEFT_SUPPORT
            elif contact_r:
                return WalkingPhase.RIGHT_SUPPORT
            else:
                return WalkingPhase.FLIGHT
        except Exception:
            return WalkingPhase.DOUBLE_SUPPORT

    def _try_add_body_collision(
        self,
        out: List[ConstraintInterface],
        robot_config: RobotConfig,
        kinematics,
    ) -> None:
        """q: np.ndarray (n_joints,)"""
        cfg = self.config
        if not getattr(cfg, 'enable_body_collision', True):
            return
        if kinematics is None:
            return
        if not hasattr(kinematics, 'get_contact_distances'):
            logger.debug(
                "[BodyCollision] kinematics has no get_contact_distances(); "
                "BodyCollisionConstraint disabled. "
                "Implement kinematics.get_contact_distances(q) to enable."
            )
            return
        n_joints = robot_config.num_joints
        if n_joints >= 25:
            beta = float(getattr(cfg, 'body_collision_beta_29dof', 80.0))
        else:
            beta = float(getattr(cfg, 'body_collision_beta', 50.0))
        dist_fn = kinematics.get_contact_distances
        jac_fn  = getattr(kinematics, 'get_contact_jacobian', None)
        try:
            bc = BodyCollisionConstraint(
                robot_config=robot_config,
                dist_fn=dist_fn,
                jac_fn=jac_fn,
                margin=float(getattr(cfg, 'body_collision_margin', 0.005)),
                beta=beta,
                active_only=bool(getattr(cfg, 'body_collision_active_only', True)),
                activation_distance=float(getattr(cfg, 'body_collision_activation_distance', 0.05)),
                fd_eps=float(getattr(cfg, 'body_collision_fd_eps', 1e-4)),
                name="BodyCollision",
            )
            out.append(bc)
            logger.debug(
                f"[BodyCollision] DOF={n_joints} beta={beta} "
                f"margin={cfg.body_collision_margin:.4f} "
                f"act_dist={getattr(cfg,'body_collision_activation_distance',0.05):.3f}m "
                f"jac={'analytic' if jac_fn else 'FD'}"
            )
        except Exception as e:
            logger.warning(f"[BodyCollision] init failed: {e}")

    def _auto_task_constraints(
        self,
        state: ArrayType,
        robot_config: RobotConfig,
        kinematics: Optional[KinematicsModel],
        foot_links: Optional[Tuple[str, str]]
    ) -> List[ConstraintInterface]:
        # Builds the three task constraints described in the paper:
        # foot-ground non-penetration, stance-phase walking lock, and body-
        # segment interpenetration. Joint-limit proximity (the fourth) is
        # added by the caller in `mutate`.
        cfg = self.config
        out: List[ConstraintInterface] = []
        if kinematics is None or foot_links is None:
            return out
        fk_fn, jac_fn = self._build_fk_jac(kinematics, foot_links)
        if cfg.enable_no_penetration:
            n_joints = robot_config.num_joints
            if n_joints >= 25:
                auto_beta   = float(getattr(cfg, 'no_penetration_beta_29dof',   100.0))
                auto_margin = float(getattr(cfg, 'no_penetration_margin_29dof',   0.005))
            else:
                auto_beta   = float(cfg.no_penetration_beta)
                auto_margin = float(cfg.no_penetration_margin)
            _beta_override   = float(getattr(cfg, 'no_penetration_beta_override',   0.0))
            _margin_override = float(getattr(cfg, 'no_penetration_margin_override', 0.0))
            final_beta   = _beta_override   if _beta_override   > 0.0 else auto_beta
            final_margin = _margin_override if _margin_override > 0.0 else auto_margin
            no_pen = NoPenetrationConstraint(
                robot_config=robot_config,
                foot_links=list(foot_links),
                fk_fn=fk_fn,
                fk_jacobian_fn=jac_fn,
                ground_height=cfg.ground_height,
                margin=final_margin,
                beta=final_beta,
            )
            out.append(no_pen)
            logger.debug(
                f"[NoPen] DOF={n_joints} beta={final_beta} margin={final_margin:.4f} "
                f"foot_links={list(foot_links)}"
            )
        phase = (WalkingPhase.DOUBLE_SUPPORT if cfg.force_double_support
                 else self._detect_phase(state, robot_config, kinematics))
        walking_c = create_walking_constraint(
            robot_config,
            fk_fn=fk_fn,
            fk_jacobian_fn=jac_fn,
            foot_links=foot_links,
            phase=phase,
            mode="z_only",
        )
        out.append(walking_c)
        self._try_add_body_collision(out, robot_config, kinematics)
        return out

    def _mix_tangent_noise(self, g_tangent, null_space, is_torch: bool):
        """g_step = normalize(g_tangent + rho * N @ xi)"""
        rho = float(self.config.mutation.random_ratio)
        if rho <= 0.0:
            return g_tangent
        # null_space shape: (state_dim, null_dim)
        if null_space is None or null_space.shape[1] == 0:
            return g_tangent
        if is_torch:
            xi = torch.randn((null_space.shape[1],), device=g_tangent.device, dtype=g_tangent.dtype)
            noise = null_space @ xi  # (state_dim,)
            gt_norm = torch.norm(g_tangent) + 1e-12
            nz_norm = torch.norm(noise) + 1e-12
            noise = noise * (gt_norm / nz_norm)
            return (1.0 - rho) * g_tangent + rho * noise
        else:
            xi = np.random.randn(null_space.shape[1])
            noise = null_space @ xi
            gt_norm = np.linalg.norm(g_tangent) + 1e-12
            nz_norm = np.linalg.norm(noise) + 1e-12
            noise = noise * (gt_norm / nz_norm)
        if np.random.rand() <  0.01:
            logger.debug(f"Mutated with noise in null space: noise={noise}")
        return (1.0 - rho) * g_tangent + rho * noise

    def mutate(
        self,
        state: ArrayType,
        robot_config: RobotConfig,
        num_steps: Optional[int] = None,
        step_size: Optional[float] = None,
        objective: Optional[ObjectiveInterface] = None,
        constraint: Optional[ConstraintInterface] = None,
        task_constraint: Optional[ConstraintInterface] = None,
        kinematics: Optional[KinematicsModel] = None,
        disable_task_constraints: Optional[bool] = False,
        foot_links: Optional[Tuple[str, str]] = None,           # ("left_ankle", "right_ankle")
        policy: Optional[Any] = None,
        static_mode: bool = False
    ) -> MutationResult:
        """
        Args:
        Returns:
            MutationResult
        """
        cfg = self.config.mutation
        num_steps = num_steps or cfg.num_steps
        eta = step_size or cfg.step_size
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        logger.debug(f"Start mutation. Steps={num_steps}, StepSize={eta}")
        if objective is None:
            objective = AdaptiveDangerObjective(
                robot_config,
                kinematics=kinematics,
                policy=policy,
                config=self.config.objective
            )
        constraints_list: List[ConstraintInterface] = []
        if cfg.use_manifold_projection:
            if constraint is not None:
                constraints_list.append(constraint)
            else:
                jl = JointLimitConstraint(robot_config, self.config.constraint)
                constraints_list.append(jl)
            if task_constraint:
                constraints_list.append(task_constraint)
            elif kinematics is not None and foot_links is not None and cfg.use_manifold_projection:
                if not disable_task_constraints:
                    constraints_list.extend(self._auto_task_constraints(state, robot_config, kinematics, foot_links))
            combined_constraint = CompositeConstraint(constraints_list)
            if np.random.rand() < 0.005:
                names = [c.__class__.__name__ for c in constraints_list]
                logger.debug(
                    f"[Constraints] active={names} | "
                    f"manifold_mode={getattr(self.config,'manifold_mode','?')} | "
                    f"no_pen={self.config.enable_no_penetration}"
                )
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        if is_torch:
            current = state.clone()
            original = state.clone()
        else:
            current = state.copy()
            original = state.copy()
        _n_joints = robot_config.num_joints
        if static_mode:
            if is_torch:
                current[_n_joints:] = 0.0
                original[_n_joints:] = 0.0
            else:
                current[_n_joints:] = 0.0
                original[_n_joints:] = 0.0
        original_danger = objective.compute(current)    # Interface method 1
        if np.random.rand() < 0.02:
            for c in constraints_list:
                Jc = c.jacobian(current)
                nnz = (int(np.sum(np.linalg.norm(Jc, axis=1) > 1e-10))
                       if not (HAS_TORCH and isinstance(Jc, torch.Tensor))
                       else int((torch.norm(Jc, dim=1) > 1e-10).sum().item()))
                logger.debug(
                    f"[JacRows] {c.__class__.__name__}: "
                    f"rows={Jc.shape[0]}, nnz_rows={nnz}"
                )
                if c.__class__.__name__ == 'NoPenetrationConstraint' and nnz == 0:
                    pen_report = getattr(c, 'get_penetration_report', lambda: {})()
                    logger.warning(
                        f"[NoPen] INACTIVE: all Jacobian rows are zero! "
                        f"foot_links={getattr(c, 'foot_links', '?')} "
                        f"penetrations={pen_report} "
                        f"→ Check that foot_links names match FK dict keys."
                    )
                if c.__class__.__name__ == 'BodyCollisionConstraint':
                    report = getattr(c, 'get_collision_report', lambda: {})()
                    logger.debug(
                        f"[BodyCollision] active_pairs={report.get('active_pairs', '?')} "
                        f"max_pen={report.get('max_penetration_m', 0.0)*1000:.2f}mm"
                    )
        for step in range(num_steps):
            if cfg.use_gradient:
                danger_grad = objective.gradient(current)   # Interface method 2
            else:
                if is_torch:
                    danger_grad = torch.randn_like(current)
                else:
                    danger_grad = np.random.randn(len(current))
            if cfg.gradient_clip is not None:
                if is_torch:
                    grad_norm_pre = torch.norm(danger_grad)
                    if grad_norm_pre > cfg.gradient_clip:
                        danger_grad = danger_grad * (cfg.gradient_clip / grad_norm_pre)
                else:
                    grad_norm_pre = np.linalg.norm(danger_grad)
                    if grad_norm_pre > cfg.gradient_clip:
                        danger_grad = danger_grad * (cfg.gradient_clip / grad_norm_pre)
            if static_mode:
                if is_torch:
                    danger_grad[_n_joints:] = 0.0
                else:
                    danger_grad[_n_joints:] = 0.0
            active_constraints_detected = False
            raw_norm = float(torch.norm(danger_grad).item()
                             if is_torch else np.linalg.norm(danger_grad))
            if cfg.use_manifold_projection:
                constraint_jac = combined_constraint.jacobian(current)
                if is_torch:
                    row_norms = torch.norm(constraint_jac, dim=1)
                    active_rows = row_norms > 1e-10
                    if torch.any(active_rows):
                        constraint_jac = constraint_jac[active_rows, :]
                        active_constraints_detected = True
                else:
                    row_norms = np.linalg.norm(constraint_jac, axis=1)
                    active_rows = row_norms > 1e-10
                    if np.any(active_rows):
                        constraint_jac = constraint_jac[active_rows, :]
                        active_constraints_detected = True
                if np.random.rand() < 0.1:
                    logger.debug(
                        f"Step {step}: active_constraints="
                        f"{int(np.sum(row_norms > 1e-10))}"
                    )
                if constraint_jac.shape[0] > 0 and active_constraints_detected:
                    null_space = self.manifold_op.compute_null_space(constraint_jac)
                    if null_space.shape[1] > 0:
                        proj_result = self.manifold_op.project_to_tangent(
                            danger_grad, null_space)
                        g_tangent = proj_result.projected_gradient
                        g_tangent = self._mix_tangent_noise(
                            g_tangent, null_space, is_torch)
                        tan_norm = float(torch.norm(g_tangent).item()
                                         if is_torch else np.linalg.norm(g_tangent))
                        if np.random.rand() < 0.2:
                            proj_ratio = tan_norm / (raw_norm + 1e-12)
                            logger.debug(
                                f"Manifold Proj: rank={constraint_jac.shape[0]} "
                                f"null_dim={null_space.shape[1]} "
                                f"|g|={raw_norm:.4f}->{tan_norm:.4f} "
                                f"retention={proj_ratio:.2%}"
                            )
                    else:
                        logger.debug("Manifold Locked: zero null space")
                        g_tangent = danger_grad * 0.0
                        tan_norm  = 0.0
                else:
                    g_tangent = danger_grad
                    tan_norm  = raw_norm
            else:
                g_tangent = danger_grad
                tan_norm  = raw_norm
            g_norm = float(torch.norm(g_tangent).item()
                           if is_torch else np.linalg.norm(g_tangent))
            if g_norm < 1e-8:
                continue
            step_direction = g_tangent / g_norm
            proj_min = float(getattr(self.config, 'projection_min_ratio', 0.05))
            if proj_min > 0 and raw_norm > 1e-8:
                retention = g_norm / raw_norm
                if retention < proj_min:
                    effective_eta = eta * (retention / proj_min)
                else:
                    effective_eta = eta
            else:
                effective_eta = eta
            current = current + effective_eta * step_direction
            if cfg.use_manifold_projection and active_constraints_detected:
                if self.config.manifold.correction_max_iters > 0:
                    def constraint_fn_wrapper(s):
                        res = combined_constraint.residual(s)
                        jac = combined_constraint.jacobian(s)
                        return res, jac
                    try:
                        res_check, _ = constraint_fn_wrapper(current)
                        if res_check is not None:
                            correction_res = self.manifold_op.manifold_correction(
                                current,
                                constraint_fn_wrapper
                            )
                            if correction_res.converged or correction_res.final_violation < 1e-3:
                                diff = correction_res.corrected_state - current
                                diff_norm = torch.norm(diff) if is_torch else np.linalg.norm(diff)
                                if diff_norm > 1e-6:
                                    if np.random.rand() < 0.2:
                                        logger.debug(f"Manifold Correction: drift={diff_norm:.6f}, iters={correction_res.num_iterations}")
                                current = correction_res.corrected_state
                    except Exception as e:
                        logger.warning(f"Manifold correction failed: {e}")
            if cfg.respect_limits and not cfg.use_manifold_projection:
                current = clip_state(current, robot_config)
            if static_mode:
                current[_n_joints:] = 0.0
        delta = current - original
        if is_torch:
            magnitude = torch.norm(delta).item()
            if magnitude > 1e-8:
                direction = delta / magnitude
            else:
                direction = torch.zeros_like(delta)
        else:
            magnitude = float(np.linalg.norm(delta))
            if magnitude > 1e-8:
                direction = delta / magnitude
            else:
                direction = np.zeros_like(delta)
        final_danger = objective.compute(current)
        if cfg.use_manifold_projection:
            constraint_result = combined_constraint.compute(current)
        logger.debug(f"Mutation Done. DeltaMag={magnitude:.4f} Danger: {original_danger:.4f}->{final_danger:.4f}")
        return MutationResult(
            mutated_state=current,
            original_state=original,
            delta=delta,
            direction=direction,    # Normalized direction logic omitted for brevity
            magnitude=magnitude,
            danger_score=float(final_danger),
            original_danger=float(original_danger),
            constraint_violation=float(constraint_result.violation) if cfg.use_manifold_projection else 0.0,
            on_manifold=constraint_result.violation < 1e-4 if cfg.use_manifold_projection else 0.0,
            num_steps=num_steps,
            success=True
        )

    def mutate_batch(
        self,
        states: List[ArrayType],
        robot_config: RobotConfig,
        **kwargs
    ) -> List[MutationResult]:
        return [self.mutate(s, robot_config, **kwargs) for s in states]

def mutate(
    state: ArrayType,
    robot_config: RobotConfig,
    step_size: float = 0.01,
    num_steps: int = 1,
    use_gradient: bool = True,
    use_manifold: bool = True,
    random_ratio: float = 0.0,
    task_constraint: Optional[ConstraintInterface] = None,
    always_constrain: bool = False
) -> MutationResult:
    """
    Args:
    Returns:
        MutationResult
    """
    config = MutatorConfig(
        mutation=MutationConfig(
            step_size=step_size,
            num_steps=num_steps,
            use_gradient=use_gradient,
            use_manifold_projection=use_manifold,
            random_ratio=random_ratio
        ),
        manifold=ManifoldConfig(),
        objective=ObjectiveConfig(),
        constraint=ConstraintConfig(always_active=always_constrain)
    )
    mutator = Mutator(config)
    return mutator.mutate(state, robot_config, task_constraint=task_constraint)

def mutate_random(
    state: ArrayType,
    robot_config: RobotConfig,
    step_size: float = 0.01,
    num_steps: int = 1
) -> MutationResult:
    return mutate(
        state, robot_config,
        step_size=step_size,
        num_steps=num_steps,
        use_gradient=False,
        use_manifold=False,
        random_ratio=1.0
    )

def mutate_gradient(
    state: ArrayType,
    robot_config: RobotConfig,
    step_size: float = 0.01,
    num_steps: int = 10
) -> MutationResult:
    return mutate(
        state, robot_config,
        step_size=step_size,
        num_steps=num_steps,
        use_gradient=True,
        use_manifold=False,
        random_ratio=0.0
    )

def mutate_mcass(
    state: ArrayType,
    robot_config: RobotConfig,
    step_size: float = 0.01,
    num_steps: int = 10,
    task_constraint: Optional[ConstraintInterface] = None,
    always_constrain: bool = False
) -> MutationResult:
    return mutate(
        state, robot_config,
        step_size=step_size,
        num_steps=num_steps,
        use_gradient=True,
        use_manifold=True,
        random_ratio=0.0,
        task_constraint=task_constraint,
        always_constrain=always_constrain
    )

def mutate_hybrid(
    state: ArrayType,
    robot_config: RobotConfig,
    step_size: float = 0.01,
    num_steps: int = 10,
    random_ratio: float = 0.3,
    task_constraint: Optional[ConstraintInterface] = None
) -> MutationResult:
    return mutate(
        state, robot_config,
        step_size=step_size,
        num_steps=num_steps,
        use_gradient=True,
        use_manifold=True,
        random_ratio=random_ratio,
        task_constraint=task_constraint
    )
