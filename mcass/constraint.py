import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Optional, List, Callable
from dataclasses import dataclass
from physfuzz.utils import get_logger

from .types import (
    RobotConfig,
    ConstraintResult,
    HAS_TORCH,
    ArrayType,
    split_state
)

if HAS_TORCH:
    import torch

logger = get_logger("MCASS.Constraint")

@dataclass
class ConstraintConfig:
    margin: float = 0.05
    active_threshold: float = 0.1
    viability_gain: float = 1.0
    velocity_threshold: float = 0.8
    always_active: bool = False
    use_abs_threshold: bool = True
    threshold_abs_min: float = 0.1
    threshold_abs_max: float = 0.3

class ConstraintInterface(ABC):
    @property
    @abstractmethod
    def dim(self) -> int:
        pass

    @property
    @abstractmethod
    def state_dim(self) -> int:
        pass

    @abstractmethod
    def residual(self, state: ArrayType) -> ArrayType:
        pass

    @abstractmethod
    def jacobian(self, state: ArrayType) -> ArrayType:
        pass

    def compute(self, state: ArrayType) -> ConstraintResult:
        res = self.residual(state)
        jac = self.jacobian(state)
        max_violation = 0.0
        norm_violation = 0.0
        if HAS_TORCH and isinstance(res, torch.Tensor):
            norm_violation = torch.norm(res).item()
            if res.numel() > 0:
                max_violation = torch.max(res).item()
        else:
            norm_violation = float(np.linalg.norm(res))
            if res.size > 0:
                max_violation = np.max(res)
        if max_violation > 1e-3:
            constraint_name = self.__class__.__name__
            logger.debug(f"[{constraint_name}] Violation Max: {max_violation:.4f} | Norm: {norm_violation:.4f}")
        return ConstraintResult(residual=res, jacobian=jac, violation=norm_violation)

    def is_satisfied(self, state: ArrayType, tolerance: float = 1e-6) -> bool:
        res = self.residual(state)
        if HAS_TORCH and isinstance(res, torch.Tensor):
            return torch.norm(res).item() < tolerance
        return float(np.linalg.norm(res)) < tolerance

class JointLimitConstraint(ConstraintInterface):
    def __init__(
        self,
        robot_config: RobotConfig,
        config: Optional[ConstraintConfig] = None
    ):
        self.robot_config = robot_config
        self.config = config or ConstraintConfig()
        self._n = robot_config.num_joints
        self._state_dim = robot_config.state_dim

    @property
    def dim(self) -> int:
        return 2 * self._n

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def _get_active_mask(self, q: ArrayType) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.robot_config
        if HAS_TORCH and isinstance(q, torch.Tensor):
            q_np = q.detach().cpu().numpy()
        else:
            q_np = np.asarray(q)
        q_min = cfg.joint_limits_lower
        q_max = cfg.joint_limits_upper
        q_range = q_max - q_min
        dist_to_lower_abs = q_np - q_min
        dist_to_upper_abs = q_max - q_np
        dist_to_lower = dist_to_lower_abs / np.maximum(q_range, 1e-8)
        dist_to_upper = dist_to_upper_abs / np.maximum(q_range, 1e-8)
        if self.config.use_abs_threshold:
            per_joint_thr = np.clip(
                self.config.active_threshold * q_range,
                self.config.threshold_abs_min,
                self.config.threshold_abs_max,
            )
        else:
            per_joint_thr = None
        if self.config.always_active:
            near_lower = dist_to_lower < 0.3
            near_upper = dist_to_upper < 0.3
            lower_active = near_lower & (dist_to_lower <= dist_to_upper)
            upper_active = near_upper & (dist_to_upper < dist_to_lower)
        else:
            if per_joint_thr is not None:
                lower_active = dist_to_lower_abs < per_joint_thr
                upper_active = dist_to_upper_abs < per_joint_thr
            else:
                threshold = self.config.active_threshold
                lower_active = dist_to_lower < threshold
                upper_active = dist_to_upper < threshold
            both_active = lower_active & upper_active
            if np.any(both_active):
                for i in range(self._n):
                    if both_active[i]:
                        if dist_to_lower[i] <= dist_to_upper[i]:
                            upper_active[i] = False
                        else:
                            lower_active[i] = False
        if np.random.rand() < 0.002:
            logger.debug(
                f"[JointLimitActive] lower={np.sum(lower_active)} upper={np.sum(upper_active)} "
                f"thr={self.config.active_threshold} always={self.config.always_active}"
            )
            idxL = np.where(lower_active)[0].tolist()
            idxU = np.where(upper_active)[0].tolist()
            logger.debug(f"[JointLimitIdx] lower_idx={idxL} upper_idx={idxU}")
        return lower_active, upper_active

    def residual(self, state: ArrayType) -> ArrayType:
        cfg = self.robot_config
        margin = self.config.margin
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        q = state[:self._n]
        if is_torch:
            q_min = torch.tensor(cfg.joint_limits_lower + margin,
                                device=state.device, dtype=state.dtype)
            q_max = torch.tensor(cfg.joint_limits_upper - margin,
                                device=state.device, dtype=state.dtype)
            lower_violation = torch.clamp(q_min - q, min=0)
            upper_violation = torch.clamp(q - q_max, min=0)
            return torch.cat([lower_violation, upper_violation])
        else:
            q_min = cfg.joint_limits_lower + margin
            q_max = cfg.joint_limits_upper - margin
            lower_violation = np.maximum(0, q_min - q)
            upper_violation = np.maximum(0, q - q_max)
            return np.concatenate([lower_violation, upper_violation])

    def jacobian(self, state: ArrayType) -> ArrayType:
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        q = state[:self._n]
        lower_active, upper_active = self._get_active_mask(q)
        if is_torch:
            J = torch.zeros((2 * self._n, self._state_dim),
                           device=state.device, dtype=state.dtype)
            for i in range(self._n):
                if lower_active[i]:
                    J[i, i] = -1.0  # ∂(q_min - q)/∂q = -1
                if upper_active[i]:
                    J[self._n + i, i] = 1.0  # ∂(q - q_max)/∂q = 1
        else:
            J = np.zeros((2 * self._n, self._state_dim))
            for i in range(self._n):
                if lower_active[i]:
                    J[i, i] = -1.0
                if upper_active[i]:
                    J[self._n + i, i] = 1.0
        return J

    def get_active_jacobian(self, state: ArrayType) -> ArrayType:
        J_full = self.jacobian(state)
        is_torch = HAS_TORCH and isinstance(J_full, torch.Tensor)
        if is_torch:
            row_norms = torch.norm(J_full, dim=1)
            active_rows = row_norms > 1e-10
            if not torch.any(active_rows):
                return torch.zeros((0, self._state_dim), device=J_full.device)
            return J_full[active_rows, :]
        else:
            row_norms = np.linalg.norm(J_full, axis=1)
            active_rows = row_norms > 1e-10
            if not np.any(active_rows):
                return np.zeros((0, self._state_dim))
            return J_full[active_rows, :]

class BodyCollisionConstraint(ConstraintInterface):
    """
    dist_fn(q: np.ndarray) -> np.ndarray[float]
    Jacobian  ∂r_k/∂q = -sigmoid(β·pen_k) · (∂d_k/∂q)
                  ∂r_k/∂q = sigmoid(β·pen_k) · ∂pen_k/∂q = -σ_k · ∂d_k/∂q
    """
    def __init__(
        self,
        robot_config: RobotConfig,
        dist_fn: Callable[['np.ndarray'], 'np.ndarray'],
        jac_fn: Optional[Callable[['np.ndarray'], 'np.ndarray']] = None,
        margin: float = 0.005,
        beta: float = 50.0,
        active_only: bool = True,
        activation_distance: float = 0.0,
        fd_eps: float = 1e-4,
        name: str = "BodyCollision",
    ):
        from typing import Callable as _C  # local import for type hint only
        self.robot_config = robot_config
        self._n = robot_config.num_joints
        self._state_dim = robot_config.state_dim
        self.dist_fn = dist_fn
        self.jac_fn = jac_fn
        self.margin = margin
        self.beta = beta
        self.active_only = active_only
        self.activation_distance = activation_distance
        self.fd_eps = fd_eps
        self.name = name
        self._last_active_k: int = 0
        self._last_max_pen: float = 0.0

    @property
    def dim(self) -> int:
        return self._last_active_k

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def _q_from_state(self, state: ArrayType) -> np.ndarray:
        if HAS_TORCH and isinstance(state, torch.Tensor):
            return state[:self._n].detach().cpu().numpy().astype(np.float64)
        return np.asarray(state[:self._n], dtype=np.float64)

    def _get_distances(self, q: np.ndarray) -> np.ndarray:
        try:
            d = np.asarray(self.dist_fn(q), dtype=np.float64).ravel()
            return d
        except Exception as e:
            logger.warning(f"[{self.name}] dist_fn failed: {e}")
            return np.array([], dtype=np.float64)

    def _get_dist_jacobian(self, q: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
        K = int(np.sum(active_mask))
        if K == 0:
            return np.zeros((0, self._n), dtype=np.float64)
        if self.jac_fn is not None:
            try:
                J_full = np.asarray(self.jac_fn(q), dtype=np.float64)
                if J_full.ndim == 2 and J_full.shape[0] == len(active_mask):
                    return J_full[active_mask, :]
            except Exception as e:
                logger.debug(f"[{self.name}] jac_fn failed ({e}), falling back to FD")
        d0 = self._get_distances(q)
        J = np.zeros((K, self._n), dtype=np.float64)
        active_indices = np.where(active_mask)[0]
        for i in range(self._n):
            qp, qm = q.copy(), q.copy()
            qp[i] += self.fd_eps
            qm[i] -= self.fd_eps
            dp = self._get_distances(qp)
            dm = self._get_distances(qm)
            if len(dp) == len(active_mask) and len(dm) == len(active_mask):
                J[:, i] = (dp[active_mask] - dm[active_mask]) / (2.0 * self.fd_eps)
        return J

    def residual(self, state: ArrayType) -> ArrayType:
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        q = self._q_from_state(state)
        dists = self._get_distances(q)
        if len(dists) == 0:
            self._last_active_k = 0
            self._last_max_pen  = 0.0
            if is_torch:
                return torch.zeros(0, device=state.device, dtype=state.dtype)
            return np.zeros(0, dtype=np.float64)
        pen = self.margin - dists
        if self.active_only:
            active_mask = pen > 0.0
        else:
            active_mask = np.ones(len(pen), dtype=bool)
        if self.activation_distance > 0.0:
            active_mask = active_mask & (dists <= self.activation_distance)
        pen_active = pen[active_mask]
        K = len(pen_active)
        self._last_active_k = K
        self._last_max_pen  = float(np.max(pen_active)) if K > 0 else 0.0
        if K == 0:
            if is_torch:
                return torch.zeros(0, device=state.device, dtype=state.dtype)
            return np.zeros(0, dtype=np.float64)
        # softplus
        r = np.where(
            self.beta * pen_active > 80.0,
            pen_active,
            np.log1p(np.exp(np.clip(self.beta * pen_active, -80, 80))) / self.beta
        )
        if is_torch:
            return torch.tensor(r, device=state.device, dtype=state.dtype)
        return r.astype(np.float64)

    def jacobian(self, state: ArrayType) -> ArrayType:
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        q = self._q_from_state(state)
        dists = self._get_distances(q)
        if len(dists) == 0:
            if is_torch:
                return torch.zeros((0, self._state_dim), device=state.device, dtype=state.dtype)
            return np.zeros((0, self._state_dim), dtype=np.float64)
        pen = self.margin - dists
        if self.active_only:
            active_mask = pen > 0.0
        else:
            active_mask = np.ones(len(pen), dtype=bool)
        if self.activation_distance > 0.0:
            active_mask = active_mask & (dists <= self.activation_distance)
        K = int(np.sum(active_mask))
        if K == 0:
            if is_torch:
                return torch.zeros((0, self._state_dim), device=state.device, dtype=state.dtype)
            return np.zeros((0, self._state_dim), dtype=np.float64)
        pen_active = pen[active_mask]
        beta_pen = np.clip(self.beta * pen_active, -80.0, 80.0)
        sigma = 1.0 / (1.0 + np.exp(-beta_pen))  # shape (K,)
        # ∂d_k/∂q  shape (K, n_joints)
        Jd = self._get_dist_jacobian(q, active_mask)  # (K, n_joints)
        # ∂r_k/∂q = -σ_k · (∂d_k/∂q)
        # shape (K, n_joints)
        J_q = -(sigma[:, np.newaxis] * Jd)
        J_full = np.zeros((K, self._state_dim), dtype=np.float64)
        J_full[:, :self._n] = J_q
        if is_torch:
            return torch.tensor(J_full, device=state.device, dtype=state.dtype)
        return J_full

    def get_collision_report(self) -> dict:
        return {
            "active_pairs": self._last_active_k,
            "max_penetration_m": self._last_max_pen,
        }

class CompositeConstraint(ConstraintInterface):
    def __init__(self, constraints: List[ConstraintInterface]):
        self.constraints = constraints
        self._dim = sum(c.dim for c in constraints)
        self._state_dim = constraints[0].state_dim if constraints else 0

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def residual(self, state: ArrayType) -> ArrayType:
        if not self.constraints:
            if HAS_TORCH and isinstance(state, torch.Tensor):
                return torch.tensor([], device=state.device)
            return np.array([])
        residuals = [c.residual(state) for c in self.constraints]
        if HAS_TORCH and isinstance(residuals[0], torch.Tensor):
            return torch.cat(residuals)
        return np.concatenate(residuals)

    def jacobian(self, state: ArrayType) -> ArrayType:
        if not self.constraints:
            if HAS_TORCH and isinstance(state, torch.Tensor):
                return torch.zeros((0, self._state_dim), device=state.device)
            return np.zeros((0, self._state_dim))
        jacobians = [c.jacobian(state) for c in self.constraints]
        if HAS_TORCH and isinstance(jacobians[0], torch.Tensor):
            return torch.vstack(jacobians)
        return np.vstack(jacobians)


def create_joint_constraint(
    robot_config: RobotConfig,
    margin: float = 0.05,
) -> ConstraintInterface:
    return JointLimitConstraint(robot_config, ConstraintConfig(margin=margin))

def get_active_constraint_jacobian(
    state: ArrayType,
    robot_config: RobotConfig,
    margin: float = 0.05
) -> ArrayType:
    config = ConstraintConfig(margin=margin)
    constraint = JointLimitConstraint(robot_config, config)
    return constraint.get_active_jacobian(state)
