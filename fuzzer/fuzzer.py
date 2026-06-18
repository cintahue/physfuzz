import sys
import time
import numpy as np
from pathlib import Path
from typing import Optional, Callable, Dict, Any, List, Tuple
import torch

from .types import (
    Seed, CrashInfo, CrashType,
    FuzzerConfig, FuzzerStats,
    MutationStrategy, InjectionMode
)
from .seed import SeedManager
from .coverage import CoverageManager
from .detector import CrashDetector, DetectorConfig, create_detector_from_config
from .reporter import Reporter
from physfuzz.mcass import AdaptiveDangerObjective, ObjectiveConfig
from physfuzz.mcass.adapter import DifferentiableObservationAdapter

from ..utils import get_logger

class PhysFuzz:
    """Coverage-guided fuzzer for DRL humanoid locomotion policies.
    Example:
        config = FuzzerConfig(max_episodes=1000, output_dir="fuzz_results")
        fuzzer = PhysFuzz(config)
        fuzzer.set_executor(executor)
        fuzzer.set_policy(policy_fn)
        fuzzer.set_robot_config(robot_config)
        fuzzer.run()
    """
    def __init__(self, config: Optional[FuzzerConfig] = None):
        self.config = config or FuzzerConfig()
        self._executor = None
        self._policy_fn: Optional[Callable] = None
        self._raw_policy = None
        self._robot_config = None
        self._mutator = None
        self._seed_manager: Optional[SeedManager] = None
        self._detector: Optional[CrashDetector] = None
        self._reporter: Optional[Reporter] = None
        self._stats = FuzzerStats()
        self._coverage_manager = CoverageManager()
        self._last_new_joint_ep = 0
        self._escape_active = False
        self._manual_focus_joint: Optional[str] = None
        self._initialized = False
        self._running = False
        self._task_constraint = None
        self._obs_adapter = None
        self._wrapped_policy = None
        self._objective_instance = None
        self._epistemic_only_objective = None
        self._on_crash_callbacks: List[Callable] = []
        self._on_episode_callbacks: List[Callable] = []
        self._logger = get_logger("Fuzzer")

    def set_executor(self, executor):
        """
        - reset() -> observation
        - step(action) -> StepResult
        - get_state() -> (qpos, qvel)
        - set_state(qpos, qvel)
        """
        self._executor = executor
        if hasattr(self, '_coverage_manager'):
            self._coverage_manager.executor = executor

    def set_policy(self, policy_fn: Callable[[np.ndarray], np.ndarray]):
        """policy_fn: observation -> action"""
        self._policy_fn = policy_fn

    def set_raw_policy(self, policy):
        self._raw_policy = policy

    def set_robot_config(self, robot_config):
        self._robot_config = robot_config

    def set_task_constraint(self, constraint):
        self._task_constraint = constraint

    def add_crash_callback(self, callback: Callable[[CrashInfo], None]):
        self._on_crash_callbacks.append(callback)

    def add_episode_callback(self, callback: Callable[[int, Dict], None]):
        self._on_episode_callbacks.append(callback)

    def initialize(self):
        if self._executor is None:
            raise ValueError("Executor not set. Call set_executor() first.")
        if self._policy_fn is None:
            raise ValueError("Policy not set. Call set_policy() first.")
        if self._robot_config is None:
            raise ValueError("Robot config not set. Call set_robot_config() first.")
        try:
            from physfuzz.mcass import Mutator, MutatorConfig
        except ImportError:
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).parent.parent))
            from mcass import Mutator, MutatorConfig
        mutator_cfg = MutatorConfig.default()
        if self.config.static_mode is not None and self.config.force_strategy == "mcass":
            mutator_cfg.task_mode = "walking"
            mutator_cfg.enable_no_penetration = True
            mutator_cfg.no_penetration_margin = 0.0002
            mutator_cfg.no_penetration_beta = 50.0
            mutator_cfg.force_double_support = True
        self._mutator = Mutator(mutator_cfg)
        # ══════════════════════════════════════════════════════════════════
        # ══════════════════════════════════════════════════════════════════
        if self.config.baseline:
            _noise_std = float(getattr(self.config, 'baseline_obs_noise_std', 0.02))
            if hasattr(self._executor, '_obs_noise_std'):
                self._executor._obs_noise_std = _noise_std
                self._logger.info(
                    f"[Baseline] obs noise enabled: std={_noise_std:.4f} "
                    f"(simulates sensor noise; natural fall-rate baseline)"
                )
            else:
                self._logger.warning(
                    "[Baseline] Executor does not support _obs_noise_std. "
                    "obs noise will NOT be applied."
                )
        if getattr(self.config, 'coverage_guided_random', False):
            self.config.favor_high_danger = False
            _cov_strat = self.config.force_strategy or 'auto'
            self._logger.info(
                f"[Coverage-Guided Random] Seed selection: coverage-first (favor_high_danger=False). "
                f"Mutator strategy: {_cov_strat}. "
                f"Map-Elites coverage infrastructure: RETAINED."
            )
        if getattr(self.config, 'disable_manifold_correction', False):
            try:
                self._mutator.config.manifold.correction_max_iters = 0
                self._logger.info(
                    "[Ablation] disable_manifold_correction=True: "                    "ManifoldOperator correction_max_iters=0 (Projection-only mode)."
                )
            except AttributeError:
                try:
                    self._mutator.config.correction_max_iters = 0
                    self._logger.info(
                        "[Ablation] disable_manifold_correction=True (compat path): "                        "correction_max_iters=0."
                    )
                except AttributeError:
                    self._logger.warning(
                        "[Ablation] disable_manifold_correction=True but cannot find "                        "correction_max_iters in mutator config. Ablation NOT applied."
                    )
        # ══════════════════════════════════════════════════════════════════
        self._seed_manager = SeedManager(
            self.config,
            num_joints=self._robot_config.num_joints
        )
        self._detector = create_detector_from_config(
            self.config,
            self._robot_config,
            executor=self._executor,
        )
        self._reporter = Reporter(
            output_dir=self.config.output_dir,
            save_trajectory=self.config.save_trajectory,
            log_interval=self.config.log_interval,
            dedup_threshold=self.config.crash_dedup_threshold,
            fuzzer_config=self.config,
        )
        self._init_policy_wrapper()
        if self._executor and self._executor.model_info:
            joint_names = self._executor.model_info.joint_names
        else:
            joint_names = [f"Joint_{i}" for i in range(self._robot_config.num_joints)]
        self._reporter.save_robot_info(self._robot_config, joint_names)
        self._add_initial_seeds()
        # ── Baseline strategy instances (MDPFuzz / DRLFuzz) ──────────────
        self._mdpfuzz: Optional['MDPFuzzStrategy'] = None
        self._drlfuzz: Optional['DRLFuzzStrategy'] = None
        if self.config.force_strategy in ("mdpfuzz", "drlfuzz"):
            from physfuzz.baselines import MDPFuzzStrategy, DRLFuzzStrategy
            rc = self._robot_config
            _ll = np.array(rc.joint_limits_lower, dtype=np.float64)
            _lu = np.array(rc.joint_limits_upper, dtype=np.float64)
            if self.config.force_strategy == "mdpfuzz":
                self._mdpfuzz = MDPFuzzStrategy(
                    n_joints=rc.num_joints,
                    limits_lower=_ll,
                    limits_upper=_lu,
                )
                self._logger.info("[Baseline] MDPFuzz strategy initialized "
                                  f"(GMM K={self._mdpfuzz.coverage.gmm_marginal.K})")
            else:
                self._drlfuzz = DRLFuzzStrategy(
                    n_joints=rc.num_joints,
                    limits_lower=_ll,
                    limits_upper=_lu,
                )
                self._drlfuzz.initialize_pool()
                self._logger.info("[Baseline] DRLFuzz strategy initialized "
                                  f"(pool={self._drlfuzz.pool_size}, "
                                  f"delta={self._drlfuzz.coverage.delta:.3f})")
        self._initialized = True
        self._reporter.log("Fuzzer initialized")

    def _init_policy_wrapper(self):
        raw_policy = self._raw_policy
        if raw_policy is None:
            self._logger.debug("No raw policy set, skipping wrapper init.")
            return
        device = 'cpu'
        try:
            template_obs = None
            if hasattr(self._executor, 'obs_buf') and self._executor.obs_buf is not None:
                if isinstance(self._executor.obs_buf, torch.Tensor):
                    template_obs = self._executor.obs_buf.detach().cpu().numpy().flatten()
                else:
                    template_obs = self._executor.obs_buf.flatten()
            elif hasattr(self._executor, '_obs') and self._executor._obs is not None:
                template_obs = self._executor._obs.flatten()
            if template_obs is None:
                if hasattr(self._executor, 'obs_builder') and self._executor.obs_builder is not None:
                    try:
                        self._executor.obs_builder.reset()
                        template_obs = self._executor.get_obs().copy()
                        self._logger.info(
                            f"[Wrapper] template_obs from obs_builder.reset()+get_obs() "
                            f"(dim={template_obs.shape[0]})"
                        )
                    except Exception as e:
                        self._logger.warning(f"[Wrapper] obs_builder get_obs failed: {e}, falling back to zeros")
                        template_obs = None
            if template_obs is None:
                obs_dim = 47
                if hasattr(self._executor, 'obs_builder') and self._executor.obs_builder is not None:
                    obs_dim = self._executor.obs_builder.obs_dim
                elif self._robot_config.num_joints == 29:
                    obs_dim = 480
                self._logger.info(f"[Wrapper] Executor buffer empty. Creating fallback template_obs (dim={obs_dim})")
                template_obs = np.zeros(obs_dim, dtype=np.float32)
            feature_indices = None
            if hasattr(self._executor, 'obs_builder') and self._executor.obs_builder is not None:
                term_info = self._executor.obs_builder.get_term_info()
                if 'joint_pos_rel' in term_info and 'joint_vel_rel' in term_info:
                    pos_scale = float(term_info['joint_pos_rel']['scale'][0])
                    vel_scale = float(term_info['joint_vel_rel']['scale'][0])
                    hl = int(term_info['joint_pos_rel']['history_length'])
                    feature_indices = {
                        'pos_start': term_info['joint_pos_rel']['offset'],
                        'vel_start': term_info['joint_vel_rel']['offset'],
                        'dof_pos_scale': pos_scale,
                        'dof_vel_scale': vel_scale,
                        'history_length': hl,
                    }
                    self._logger.info(
                        f"[Wrapper] feature_indices from obs_builder: "
                        f"pos={feature_indices['pos_start']}, vel={feature_indices['vel_start']}, "
                        f"pos_scale={pos_scale}, vel_scale={vel_scale}, history={hl}"
                    )
            self._obs_adapter = DifferentiableObservationAdapter(
                self._robot_config,
                template_obs,
                feature_indices=feature_indices,
            ).to(device)
            class AdaptedPolicy(torch.nn.Module):
                def __init__(self, adapter, policy):
                    super().__init__()
                    self.adapter = adapter
                    self.policy = policy

                def forward(self, state):
                    # state (24,) -> Adapter -> obs (47,) -> Policy -> action
                    obs = self.adapter(state)
                    return self.policy(obs)
            if hasattr(raw_policy, 'flatten_parameters'):
                raw_policy.flatten_parameters()
            for m in raw_policy.modules():
                if hasattr(m, 'flatten_parameters'): m.flatten_parameters()
            self._wrapped_policy = AdaptedPolicy(self._obs_adapter, raw_policy)
            self._logger.info(f"Policy wrapped successfully. Input: State({self._robot_config.state_dim}) -> Adapter -> Obs({template_obs.shape[0]})")
        except Exception as e:
            self._logger.warning(f"Failed to initialize Policy Wrapper: {e}")
            self._wrapped_policy = None

    def _get_adaptive_objective(self, focus_mask=None, primitive_name: Optional[str] = None) -> AdaptiveDangerObjective:
        if self._wrapped_policy is None and self._raw_policy is not None:
            self._init_policy_wrapper()
        policy_to_use = self._wrapped_policy
        if self.config.disable_epistemic:
            policy_to_use = None
        kinematics_to_use = self._executor
        if self.config.disable_walking:
            kinematics_to_use = None
        geometric = True
        if self.config.disable_geometric:
            self._logger.info("Disabling geometric constraints.")
            geometric = False
        if self._objective_instance is None:
            self._objective_instance = AdaptiveDangerObjective(
                self._robot_config,
                geometric=geometric,
                kinematics=kinematics_to_use,
                policy=policy_to_use,
                config=ObjectiveConfig(),
                # primitive=primitive_name  # remove pose primitive object
            )
        obj = self._objective_instance
        if focus_mask is not None:
            obj.set_joint_weights(focus_mask)
        else:
            obj.set_joint_weights(np.ones(self._robot_config.num_joints, dtype=np.float32))
        is_static = bool(getattr(self.config, 'static_mode', False))
        if obj.config.static_mode != is_static:
            obj.config.static_mode = is_static
        return obj

    def _get_epistemic_only_objective(self, focus_mask=None) -> AdaptiveDangerObjective:
        if self._wrapped_policy is None and self._raw_policy is not None:
            self._init_policy_wrapper()
        policy_to_use = self._wrapped_policy
        if self.config.disable_epistemic:
            self._logger.warning("[EpiOnly] disable_epistemic=True, falling back to full objective")
            return self._get_adaptive_objective(focus_mask)
        if self._epistemic_only_objective is None:
            self._epistemic_only_objective = AdaptiveDangerObjective(
                self._robot_config,
                geometric=False,
                kinematics=None,
                policy=policy_to_use,
                config=ObjectiveConfig(),
            )
        obj = self._epistemic_only_objective
        if focus_mask is not None:
            obj.set_joint_weights(focus_mask)
        else:
            obj.set_joint_weights(np.ones(self._robot_config.num_joints, dtype=np.float32))
        is_static = bool(getattr(self.config, 'static_mode', False))
        if obj.config.static_mode != is_static:
            obj.config.static_mode = is_static
        return obj

    def _compute_adaptive_danger(self, state: np.ndarray) -> float:
        if self._robot_config is None: return 0.0
        obj = self._get_adaptive_objective()
        try:
            return obj.compute(state)
        except Exception as e:
            self._logger.warning(f"Danger computation failed: {e}")
            return 0.0

    def _add_initial_seeds(self, num_seeds: int = 10):
        default_pose = self._robot_config.default_pose
        if self.config.sanity_check:
            seed = self._seed_manager.create_initial_seed(default_pose, noise_scale=0.0)
            self._seed_manager.add_seed(seed)
            self._stats.seeds_created = 1
            self._logger.info(
                "Sanity Check Mode: 1 clean seed (noise_scale=0.0). "
                "Validates that policy runs without any perturbation."
            )
            return
        if self.config.baseline:
            _baseline_noise_q = float(getattr(self.config, 'baseline_obs_noise_std', 0.02))
            n_seeds = 15
            seed0 = self._seed_manager.create_initial_seed(default_pose, noise_scale=0.0)
            self._seed_manager.add_seed(seed0)
            for _ in range(n_seeds - 1):
                seed_n = self._seed_manager.create_initial_seed(
                    default_pose, noise_scale=_baseline_noise_q
                )
                self._seed_manager.add_seed(seed_n)
            self._stats.seeds_created = n_seeds
            self._logger.info(
                f"[Baseline] Added {n_seeds} seeds "
                f"(1 clean + {n_seeds-1} with pose noise std≈{_baseline_noise_q:.4f}). "
                f"Obs noise std={getattr(self.config,'baseline_obs_noise_std',0.02):.4f} "
                f"applied per-step in executor."
            )
            return
        p = getattr(self.config, "initial_seeds_path", None)
        if p and self.config.use_yaml_seeds:
            try:
                p = str(p)
                self._logger.info(f"[InitSeeds] Loading seeds from yaml: {p}")
                def _clip_qdq(q, dq):
                    q = np.clip(q, self._robot_config.joint_limits_lower, self._robot_config.joint_limits_upper)
                    dq = np.clip(dq, -self._robot_config.velocity_limits, self._robot_config.velocity_limits)
                    return q, dq
                # POLICY_TO_SDK = argsort(SDK_TO_POLICY)
                _reorder_fn = None
                try:
                    _jmap = getattr(self._executor.config.control, 'joint_ids_map', None)
                    if _jmap is None and self._robot_config.num_joints == 29:
                        from physfuzz.utils.robot_config_parser import _SDK_TO_POLICY_29
                        _policy_to_sdk = np.argsort(_SDK_TO_POLICY_29).astype(np.int32)
                        _reorder_fn = lambda q, dq: (q[_policy_to_sdk], dq[_policy_to_sdk])
                        self._logger.info("[InitSeeds] mjlab identity map: applying policy→SDK reorder to yaml seeds.")
                except Exception as _e:
                    self._logger.debug(f"[InitSeeds] reorder_fn setup failed: {_e}")
                _base_reorder = _reorder_fn
                if getattr(self.config, 'static_mode', False):
                    def _static_reorder_fn(q, dq, _base=_base_reorder, _n=self._robot_config.num_joints):
                        if _base is not None:
                            q, dq = _base(q, dq)
                        return q, np.zeros_like(dq)
                    _reorder_fn = _static_reorder_fn
                added = self._seed_manager.create_initial_seeds_from_yaml(
                    p,
                    noise_q=float(getattr(self.config, "initial_seeds_noise_q", 0.0)),
                    noise_dq=0.0 if getattr(self.config, 'static_mode', False) else float(getattr(self.config, "initial_seeds_noise_dq", 0.0)),
                    copies=int(getattr(self.config, "initial_seeds_copies", 1)),
                    clip_limits_fn=_clip_qdq,
                    danger_fn=self._compute_adaptive_danger,
                    coverage_fn=self._coverage_manager.check_joint_novelty_detailed,
                    reorder_fn=_reorder_fn,
                )
                self._stats.seeds_created = added
                self._logger.info(f"[InitSeeds] Added {added} seeds from yaml.")
                if added > 0:
                    return
            except Exception as e:
                self._logger.warning(f"[InitSeeds] Failed to load yaml seeds: {e}")
                if not getattr(self.config, "initial_seeds_use_default_fallback", True):
                    raise
        seed = self._seed_manager.create_initial_seed(default_pose, noise_scale=0.0)
        seed.danger_score = float(self._compute_adaptive_danger(seed.state))
        is_new, grid_id, idx_tuple, feats = self._coverage_manager.check_joint_novelty_detailed(seed.joint_positions, seed.joint_velocities)
        seed.coverage_hash = int(grid_id)
        seed.context = seed.context or {}
        seed.context.update({"source": "default", "joint_idx_tuple": idx_tuple, "joint_feats": feats})
        self._seed_manager.add_seed(seed)
        for i in range(num_seeds - 1):
            seed = self._seed_manager.create_initial_seed(default_pose, noise_scale=0.1)
            seed.danger_score = float(self._compute_adaptive_danger(seed.state))
            is_new, grid_id, idx_tuple, feats = self._coverage_manager.check_joint_novelty_detailed(seed.joint_positions, seed.joint_velocities)
            seed.coverage_hash = int(grid_id)
            seed.context = seed.context or {}
            seed.context.update({"source": "default_noise", "joint_idx_tuple": idx_tuple, "joint_feats": feats})
            self._seed_manager.add_seed(seed)
        q_lo = self._robot_config.joint_limits_lower
        q_hi = self._robot_config.joint_limits_upper
        n_random_init = 5
        for _ in range(n_random_init):
            q_rand = np.random.uniform(q_lo, q_hi)
            dq_rand = np.zeros_like(q_rand)
            seed_r = self._seed_manager.create_seed(
                joint_positions=q_rand,
                joint_velocities=dq_rand,
                danger_score=0.0,
            )
            try:
                seed_r.danger_score = float(self._compute_adaptive_danger(seed_r.state))
                is_new, grid_id, idx_tuple, feats = self._coverage_manager.check_joint_novelty_detailed(q_rand, dq_rand)
                seed_r.coverage_hash = int(grid_id)
                seed_r.context = {"source": "random_init", "joint_idx_tuple": idx_tuple, "joint_feats": feats}
            except Exception:
                pass
            self._seed_manager.add_seed(seed_r)
        self._stats.seeds_created = num_seeds + n_random_init

    def run(
        self,
        max_episodes: Optional[int] = None,
        stop_on_crash: bool = False
    ):
        if not self._initialized:
            self.initialize()
        max_episodes = max_episodes or self.config.max_episodes
        self._running = True
        self._reporter.log(f"Starting fuzzing for {max_episodes} episodes")
        try:
            while self._running and self._stats.total_episodes < max_episodes:
                crash = self._run_episode()
                if crash and stop_on_crash:
                    self._reporter.log("Stopping due to crash")
                    break
        except KeyboardInterrupt:
            self._reporter.log("Interrupted by user")
        self._running = False
        if self.config.baseline and hasattr(self._executor, '_obs_noise_std'):
            self._executor._obs_noise_std = 0.0
        self._finalize()

    def _analyze_mutation_impact(self, original: np.ndarray, mutated: np.ndarray) -> str:
        if original is None or mutated is None:
            return "Unknown"
        n = self._robot_config.num_joints
        q_orig = original[:n]
        q_mut = mutated[:n]
        diff = q_mut - q_orig
        abs_diff = np.abs(diff)
        top_indices = np.argsort(abs_diff)[-3:][::-1]
        descriptions = []
        joint_names = None
        if self._executor and self._executor.model_info:
            joint_names = self._executor.model_info.joint_names
        for idx in top_indices:
            if abs_diff[idx] < 1e-3:
                continue
            name = joint_names[idx] if joint_names and idx < len(joint_names) else f"Joint_{idx}"
            val = diff[idx]
            descriptions.append(f"{name}({val:+.2f})")
        if not descriptions:
            return "No_Significant_Change"
        return " | ".join(descriptions)

    def _run_episode(self) -> Optional[CrashInfo]:
        self._stats.total_episodes += 1
        try:
            _pre_z = float(self._executor.data.qpos[2]) if hasattr(self._executor, 'data') and self._executor.data is not None else float('nan')
        except Exception:
            _pre_z = float('nan')
        try:
            if hasattr(self._executor, 'obs_builder') and self._executor.obs_builder is not None:
                self._executor.obs_builder.reset()
                # self._logger.info(f"[FUZZER_DIAG] _run_episode ep={self._stats.total_episodes} | obs_builder.reset() called | base_z_before={_pre_z:.4f}")
            if hasattr(self._executor, '_last_action') and self._executor._last_action is not None:
                _la_norm = float(np.linalg.norm(self._executor._last_action))
                self._executor._last_action = np.zeros_like(self._executor._last_action)
                # self._logger.info(f"[FUZZER_DIAG] _run_episode ep={self._stats.total_episodes} | _last_action zeroed (was norm={_la_norm:.4f})")
        except Exception:
            pass
        if self._mdpfuzz is not None and self._mdpfuzz.corpus_size > 0:
            mdp_seed = self._mdpfuzz.select_seed()
            if mdp_seed is not None:
                seed = self._seed_manager.create_seed(
                    joint_positions=mdp_seed.q,
                    joint_velocities=np.zeros_like(mdp_seed.q),
                    danger_score=0.0,
                )
            else:
                seed = self._seed_manager.select_seed()
        elif self._drlfuzz is not None:
            q_pool, pool_idx = self._drlfuzz.get_next_seed()
            seed = self._seed_manager.create_seed(
                joint_positions=q_pool,
                joint_velocities=np.zeros(self._robot_config.num_joints),
                danger_score=0.0,
            )
            seed._drlfuzz_pool_idx = pool_idx
        else:
            seed = self._seed_manager.select_seed()
        if seed is None:
            seed = self._seed_manager.create_initial_seed(
                self._robot_config.default_pose,
                noise_scale=0.1
            )
        ESCAPE_PATIENCE_EP = int(getattr(self.config, 'escape_patience_episodes', 10))
        if (self._stats.total_episodes - self._last_new_joint_ep) > ESCAPE_PATIENCE_EP:
            if self._seed_manager and hasattr(self._seed_manager, "queue"):
                ref = None
                ctx = getattr(seed, "context", {}) or {}
                ref = ctx.get("joint_idx_tuple", None)
                if ref is not None:
                    self._seed_manager.queue.set_escape_mode(True, ref)
                    if not self._escape_active:
                        self._logger.info(f"[ESCAPE] Enabled escape mode, ref_idx={ref}")
                    self._escape_active = True
        if seed.danger_score == 0.0 or seed.generation == 0:
            try:
                real_score = self._compute_adaptive_danger(seed.state)
                if abs(real_score - seed.danger_score) > 0.1:
                    self._logger.debug(f"Calibrating Seed {seed.id} score: {seed.danger_score} -> {real_score:.4f}")
                    seed.danger_score = real_score
            except Exception as e:
                self._logger.warning(f"Failed to calibrate seed score: {e}")
        # strategy = self._seed_manager.select_strategy()
        if self.config.force_strategy:
            try:
                strategy = MutationStrategy(self.config.force_strategy)
            except ValueError:
                self._logger.warning(f"Invalid strategy '{self.config.force_strategy}', falling back to auto.")
                strategy = self._seed_manager.select_strategy()
        else:
            strategy = self._seed_manager.select_strategy()
        stat_strategy_name = strategy.value
        if self.config.sanity_check:
            mutated_start_state = seed.state.copy()
            start_mutation_sig  = "Sanity (No Mutation, Clean State)"
            stat_strategy_name  = "Sanity"
            self._logger.debug("Sanity mode: clean run, no mutation, no injection.")
        elif self.config.baseline:
            mutated_start_state = seed.state.copy()
            start_mutation_sig  = "Baseline (No Mutation, Obs Noise)"
            stat_strategy_name  = "Baseline"
            self._logger.debug(
                f"Baseline mode: obs noise std={getattr(self._executor,'_obs_noise_std',0.0):.4f}, "
                "no mutation."
            )
        else:
            primitive_name = None
            # try:
            #     prim_prob = float(getattr(self.config, "pose_primitive_prob", 0.0))
            #     if prim_prob > 0 and np.random.rand() < prim_prob:
            #         primitive_name = str(getattr(self.config, "pose_primitive_name", "squat"))
            #         # self._logger.info(f"[Primitive] Enabled primitive='{primitive_name}' for this episode.")
            # except Exception:
            #     primitive_name = None
            _t_mut_start = time.perf_counter()
            mutated_start_state = self._mutate_seed(seed, strategy, primitive_name)
            self._stats.total_mutation_time += (time.perf_counter() - _t_mut_start)
            self._stats.total_mutations += 1
            start_mutation_sig = self._analyze_mutation_impact(seed.state, mutated_start_state)
            if getattr(self.config, 'coverage_guided_random', False):
                stat_strategy_name = f"CovGuided_{strategy.value}"
        current_mutation_sig = start_mutation_sig
        # Physical Validity Check (MuJoCo contact-based)
        episode_start_state = mutated_start_state.copy()
        _is_no_mutation_mode = self.config.baseline or self.config.sanity_check
        _episode_phys_valid = (
            True if _is_no_mutation_mode
            else getattr(self, '_last_phys_valid', False)
        )
        if self.config.enable_physical_check:
            _t_phys_start = time.perf_counter()
            self._last_phys_valid = self._perform_physical_check(mutated_start_state)
            self._stats.total_physical_check_time += (time.perf_counter() - _t_phys_start)
        else:
            self._last_phys_valid = True
        _episode_phys_valid = self._last_phys_valid
        if self.config.sanity_check:
            self._logger.info(f"Episode {self._stats.total_episodes}: Sanity Check - Executing without mutation.")
            should_inject_start = False
        else:
            should_inject_start = (
                self.config.injection_mode == InjectionMode.START or
                self.config.injection_mode == InjectionMode.RANDOM
            )
        behavior_stats = {
            "max_height": -999.0,
            "max_velocity": 0.0,
            "max_pitch": 0.0,
            "max_roll": 0.0
        }
        def compute_pitch_roll(quat):
            w, x, y, z = quat
            # Roll (x-axis rotation)
            sinr_cosp = 2 * (w * x + y * z)
            cosr_cosp = 1 - 2 * (x * x + y * y)
            roll = np.arctan2(sinr_cosp, cosr_cosp)
            # Pitch (y-axis rotation)
            sinp = 2 * (w * y - z * x)
            if np.abs(sinp) >= 1:
                pitch = np.copysign(np.pi / 2, sinp)
            else:
                pitch = np.arcsin(sinp)
            return np.abs(pitch), np.abs(roll)
        mutation_ctx = {
            "last_injection_step": 0,
            "injected_count": 0
        }
        has_crashed_this_episode = False
        non_terminal_signatures = set()
        episode_non_terminal_crashes = []
        episode_result = {"crash": None}
        def step_monitor(step_result) -> bool:
            nonlocal has_crashed_this_episode, _rb_step, _rb_has_jt, _rb_has_ab
            self._stats.total_steps += 1
            qpos = step_result.qpos
            qvel = step_result.qvel
            try:
                si = _rb_step
                if si < max_steps:
                    _rb_qpos[si, :len(qpos)] = qpos
                    if hasattr(step_result, 'action') and step_result.action is not None:
                        _rb_actions[si, :_n] = step_result.action[:_n]
                    if hasattr(step_result, 'info') and isinstance(step_result.info, dict):
                        jt = step_result.info.get('joint_targets', None)
                        if jt is not None and len(jt) >= _n:
                            _rb_jt[si, :_n] = jt[:_n]
                            _rb_has_jt = True
                        ab = step_result.info.get('applied_bias', None)
                        if ab is not None:
                            _rb_ab[si, :len(ab)] = ab[:_n]
                            _rb_has_ab = True
                _rb_step += 1
            except Exception:
                pass
            if len(qpos) >= 7 and len(qvel) >= 6:
                z_height = qpos[2]
                if z_height > behavior_stats["max_height"]:
                    behavior_stats["max_height"] = z_height
                xy_vel_sq = qvel[0]*qvel[0] + qvel[1]*qvel[1]
                if xy_vel_sq > behavior_stats.get("_max_vel_sq", 0.0):
                    behavior_stats["_max_vel_sq"] = xy_vel_sq
                    behavior_stats["max_velocity"] = float(np.sqrt(xy_vel_sq))
                # q = [qw, qx, qy, qz] (MuJoCo convention: qpos[3]=w, [4]=x, [5]=y, [6]=z)
                qw, qx, qy, qz = qpos[3], qpos[4], qpos[5], qpos[6]
                sinp = 2.0 * (qw * qy - qz * qx)
                sinp_c = max(-1.0, min(1.0, sinp))
                abs_pitch = abs(np.arcsin(sinp_c)) if abs(sinp_c) < 1.0 else abs(np.copysign(1.5707963, sinp_c))
                sinr_cosp = 2.0 * (qw * qx + qy * qz)
                cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
                abs_roll  = abs(np.arctan2(sinr_cosp, cosr_cosp))
                if abs_pitch > behavior_stats["max_pitch"]:
                    behavior_stats["max_pitch"] = abs_pitch
                if abs_roll > behavior_stats["max_roll"]:
                    behavior_stats["max_roll"] = abs_roll
            crash_obj = self._check_crash(step_result) # Returns Optional[Crash]
            if crash_obj:
                has_crashed_this_episode = True
                # qpos, qvel = self._executor.get_state()
                current_state = np.concatenate([qpos, qvel])
                sc = min(_rb_step, max_steps)
                try:
                    _traj_list    = _rb_qpos[:sc].tolist()
                    _actions_list = _rb_actions[:sc].tolist()
                except Exception:
                    _traj_list    = []
                    _actions_list = []
                # augment crash details with replay metadata
                try:
                    if crash_obj.info is None:
                        crash_obj.info = {}
                    crash_obj.info.update({
                        'replay_trace_len': int(step_result.step_count),
                        'has_replay_joint_targets': _rb_has_jt,
                        'has_replay_applied_bias':  _rb_has_ab,
                        'replay_joint_targets': _rb_jt[:sc].tolist() if _rb_has_jt else None,
                        'replay_applied_bias':  _rb_ab[:sc].tolist() if _rb_has_ab else None,
                    })
                except Exception:
                    pass
                crash_info = CrashInfo(
                    crash_type=crash_obj.type,
                    seed=seed,
                    final_state=current_state,
                    step=step_result.step_count,
                    message=crash_obj.message,
                    details=crash_obj.info,
                    is_terminal=crash_obj.is_terminal,
                    signature=crash_obj.signature,
                    mutation_signature=current_mutation_sig,
                    start_state=episode_start_state,
                    trajectory=_traj_list,
                    actions=_actions_list,
                    physical_valid=False,
                    init_diag=init_diag,
                )
                crash_info.physical_valid = _episode_phys_valid
                if crash_obj.is_terminal:
                    episode_result["crash"] = crash_info
                    return True # Stop Executor
                else:
                    if crash_obj.signature not in non_terminal_signatures:
                        non_terminal_signatures.add(crash_obj.signature)
                        episode_non_terminal_crashes.append(crash_info)
                        self._logger.warning(f"Step {step_result.step_count}: {crash_obj.message}")
                    return False # Continue Executor
            return False
        def speed_control_callback(step_result):
            target_dt = 0.02 / self.config.speed
            time.sleep(target_dt)
            return step_monitor(step_result)
        max_steps = self.config.max_steps_per_episode
        self._executor.reset()
        # max_steps   = self.config.max_steps_per_episode
        _nq = self._executor.model.nq  if self._executor.model else 36
        _n  = self._robot_config.num_joints
        _rb_qpos    = np.empty((max_steps, _nq), dtype=np.float32)  # qpos
        _rb_actions = np.empty((max_steps, _n),  dtype=np.float32)  # action
        _rb_jt      = np.empty((max_steps, _n),  dtype=np.float32)  # joint_targets (optional)
        _rb_ab      = np.empty((max_steps, _n),  dtype=np.float32)  # applied_bias (optional)
        _rb_has_jt  = False
        _rb_has_ab  = False
        _rb_step    = 0
        replay_traj_qpos     = _rb_qpos
        replay_actions       = _rb_actions  # alias
        replay_joint_targets = _rb_jt       # alias
        replay_applied_bias  = _rb_ab       # alias
        trajectory = None
        init_diag: Optional[Dict[str, Any]] = None
        if should_inject_start:
            if not self.config.baseline:
                self._logger.debug(f"Injecting start mutation (Strategy: {strategy.value})")
            if (getattr(self.config, 'static_mode', False) and
                getattr(self.config, 'use_teleport_init', False) and
                hasattr(self._executor, 'teleport_init_to_pose')):
                n = self._robot_config.num_joints
                q_target = mutated_start_state[:n].copy()
                settle_steps    = getattr(self.config, 'teleport_settle_steps',    20)
                settle_kp_scale = getattr(self.config, 'teleport_settle_kp_scale', 1.0)
                settle_kd_scale = getattr(self.config, 'teleport_settle_kd_scale', 2.0)
                ok, diag = self._executor.teleport_init_to_pose(
                    q_target,
                    settle_steps=settle_steps,
                    settle_kp_scale=settle_kp_scale,
                    settle_kd_scale=settle_kd_scale,
                )
                if not ok:
                    self._logger.warning(f"[StaticInit] Teleport init failed: {diag}")
                    return None
                else:
                    init_diag = diag
                    _q_err  = diag.get('q_err_mj', float('nan'))
                    _base_z = diag.get('base_z_final', float('nan'))
                    _ncon   = diag.get('ncon_final', -1)
                    self._logger.info(
                        f"[StaticInit] Teleport init ok | "
                        f"q_err_mj={_q_err:.4f}  "
                        f"base_z={_base_z:.4f}  "
                        f"ncon={_ncon}"
                    )
                    ip = diag.get('impulse_probe') if isinstance(diag, dict) else None
                    if isinstance(ip, dict) and 'is_anomalous' in ip:
                        tag = "ANOMALY" if ip['is_anomalous'] else "clean"
                        self._logger.info(
                            f"[ImpulseProbe] {tag} triggers={ip.get('triggers', [])} "
                            f"qvel_j={ip.get('qvel_joint_norm_after', 0):.4f} "
                            f"base_vz_delta={ip.get('base_vz_delta', 0):+.4f} "
                            f"max_cf={ip.get('max_contact_f_after', 0):.1f}N "
                            f"pen={ip.get('max_penetration_before_mm', 0):.2f}mm"
                        )
            else:
                self._set_joint_state(mutated_start_state)
        else:
            self._set_joint_state(seed.state)
        # print(f"joint_limits(SDK): {self._robot_config.joint_limits_lower, self._robot_config.joint_limits_upper}")
        _t_roll_start = time.perf_counter()
        trajectory = self._executor.run_episode(
            max_steps=max_steps,
            # warmup_steps=20,
            warmup_steps=0,
            # mutation_callback=mutation_hook,
            # step_callback=step_monitor,
            step_callback=speed_control_callback,
            reset_at_start=False
        )
        self._stats.total_rollout_time += (time.perf_counter() - _t_roll_start)
        if has_crashed_this_episode:
            self._stats.successful_mutations += 1
        terminal_crash = episode_result["crash"]
        if self.config.save_trajectory and trajectory:
            traj_qpos = [f.qpos for f in trajectory.frames]
            traj_actions = [f.action for f in trajectory.frames]
            if terminal_crash:
                # Prefer always-on replay buffers; only fill missing
                if terminal_crash.trajectory is None or len(terminal_crash.trajectory) < len(traj_qpos):
                    terminal_crash.trajectory = traj_qpos
                if terminal_crash.actions is None or len(terminal_crash.actions) < len(traj_actions):
                    terminal_crash.actions = traj_actions
            for c in episode_non_terminal_crashes:
                pass
        for c in episode_non_terminal_crashes:
            self._handle_crash(c, stat_strategy_name)
        is_behavior_novel = False
        _skip_novelty = self.config.baseline or self.config.sanity_check
        if not terminal_crash and not _skip_novelty:
            if hasattr(self, '_coverage_manager'):
                try:
                    is_novel, grid_id = self._coverage_manager.check_behavior_novelty(
                        behavior_stats["max_height"],
                        behavior_stats["max_velocity"],
                        behavior_stats["max_pitch"],
                        behavior_stats["max_roll"]
                    )
                    if is_novel:
                        is_behavior_novel = True
                        # self._logger.info(f"[BEHAVIOR] New! Grid:{grid_id} (H:{behavior_stats['max_height']:.2f} V:{behavior_stats['max_velocity']:.2f})")
                        self._logger.info(
                            f"[BEHAVIOR] New! Grid:{grid_id} "
                            f"(H:{behavior_stats['max_height']:.2f} "
                            f"V:{behavior_stats['max_velocity']:.2f} "
                            f"P:{behavior_stats['max_pitch']:.2f} "
                            f"R:{behavior_stats['max_roll']:.2f})"
                        )
                        self._coverage_manager.register_behavior_grid(grid_id)
                except AttributeError:
                    pass
        # ── Baseline feedback: MDPFuzz / DRLFuzz post-rollout updates ─────
        _n_rb = _rb_step
        if _n_rb > 0:
            _n_joints = self._robot_config.num_joints
            try:
                _qpos_nq = _rb_qpos[:_n_rb]
                if _qpos_nq.shape[1] >= 7 + _n_joints:
                    _joint_traj = _qpos_nq[:, 7:7+_n_joints].astype(np.float64)
                else:
                    _joint_traj = _qpos_nq[:, :_n_joints].astype(np.float64)
            except Exception:
                _joint_traj = None
            if self._mdpfuzz is not None and _joint_traj is not None:
                try:
                    freshness = self._mdpfuzz.update_coverage(_joint_traj)
                    danger_val = self._compute_adaptive_danger(mutated_start_state)
                    mdp_reward = -danger_val
                    sensitivity = 0.0
                    n_probes = self._mdpfuzz.n_sensitivity_probes
                    delta_s = self._mdpfuzz.sensitivity_delta
                    for _ in range(n_probes):
                        q_probe = mutated_start_state[:_n_joints] + \
                                  np.random.randn(_n_joints) * delta_s
                        q_probe = np.clip(q_probe,
                                          self._robot_config.joint_limits_lower,
                                          self._robot_config.joint_limits_upper)
                        s_probe = mutated_start_state.copy()
                        s_probe[:_n_joints] = q_probe
                        d_probe = self._compute_adaptive_danger(s_probe)
                        sensitivity += abs(-d_probe - mdp_reward)
                    sensitivity /= max(n_probes, 1)
                    if freshness < self._mdpfuzz.coverage.threshold or \
                       has_crashed_this_episode:
                        self._mdpfuzz.add_or_update_seed(
                            q=mutated_start_state[:_n_joints],
                            reward=mdp_reward,
                            sensitivity=sensitivity,
                            coverage=freshness,
                            original_q=seed.joint_positions,
                        )
                    if terminal_crash:
                        self._mdpfuzz.record_crash()
                except Exception as e:
                    self._logger.debug(f"[MDPFuzz] post-rollout feedback failed: {e}")
            if self._drlfuzz is not None and _joint_traj is not None:
                try:
                    self._drlfuzz.record_rollout_states(_joint_traj)
                    pool_idx = getattr(seed, '_drlfuzz_pool_idx', None)
                    if pool_idx is not None:
                        danger_val = self._compute_adaptive_danger(mutated_start_state)
                        self._drlfuzz.report_score(pool_idx, -danger_val)
                    if self._drlfuzz._needs_selection:
                        self._drlfuzz.end_of_iteration()
                        self._logger.info(
                            f"[DRLFuzz] Iteration {self._drlfuzz.iteration} complete, "
                            f"coverage={self._drlfuzz.coverage.size}")
                except Exception as e:
                    self._logger.debug(f"[DRLFuzz] post-rollout feedback failed: {e}")
        if terminal_crash:
            self._handle_crash(terminal_crash, stat_strategy_name)
        _skip_seed_update = self.config.baseline or self.config.sanity_check
        if not _skip_seed_update:
            # joint_limit: +1, velocity_limit: +2, self_collision: +2,
            _CRASH_BONUS_MAP = {
                CrashType.JOINT_LIMIT:    1.0,
                CrashType.VELOCITY_LIMIT: 2.0,
                CrashType.SELF_COLLISION: 2.0,
                CrashType.DIVERGENCE:     10.0,
                CrashType.FALL:           10.0,
            }
            b_crash = 0.0
            if self.config.enable_crash_bonus and _episode_phys_valid:
                all_crashes = list(episode_non_terminal_crashes)
                if terminal_crash:
                    all_crashes.append(terminal_crash)
                for c in all_crashes:
                    b_crash += _CRASH_BONUS_MAP.get(c.crash_type, 1.0)
            b_behavior = 0.0
            if self.config.enable_behavior_bonus:
                if is_behavior_novel:
                    b_behavior = 5.0
                # elif len(episode_non_terminal_crashes) > 0 and b_crash == 0.0:
                #     b_behavior = 0.5
            _t_seed_start = time.perf_counter()
            self._maybe_add_seed(
                seed, mutated_start_state, strategy,
                bonus_behavior=b_behavior,
                bonus_crash=b_crash,
                primitive_name=primitive_name,
            )
            self._stats.total_seed_mgmt_time += (time.perf_counter() - _t_seed_start)
        self._update_mutation_stats(stat_strategy_name, terminal_crash is not None)
        if self._stats.total_episodes % 10 == 0:
            self._reporter.log_progress(self._stats, coverage_manager=self._coverage_manager)
        return terminal_crash

    def _select_focus_mask(self) -> Optional[np.ndarray]:
        if self._robot_config is None: return None
        joint_names = self._executor.model_info.joint_names
        n = self._robot_config.num_joints
        if not joint_names or len(joint_names) != n:
            mask = np.ones(n, dtype=np.float32) * 0.1
            target_indices = np.random.choice(n, size=n//4, replace=False)
            mask[target_indices] = 1.0
            return mask
        if self._manual_focus_joint:
            mask = np.ones(n, dtype=np.float32) * 0.1
            hits = 0
            for i, name in enumerate(joint_names):
                if self._manual_focus_joint in name:
                    mask[i] = 1.0
                    hits += 1
            if hits > 0:
                # print(f"  [Focus] Manual target: {self._manual_focus_joint} ({hits} joints)")
                return mask
            else:
                self._logger.warning(f"Focus joint '{self._manual_focus_joint}' not found. Using random.")
        groups = {
            "left_leg": ["left_hip", "left_knee", "left_ankle"],
            "right_leg": ["right_hip", "right_knee", "right_ankle"],
            "arms": ["shoulder", "elbow", "wrist", "arm"],
            "torso": ["torso", "waist", "hip_roll", "hip_yaw"],
            "all": []
        }
        group_name = np.random.choice(list(groups.keys()))
        keywords = groups[group_name]
        if group_name == "all":
            return np.ones(n, dtype=np.float32)
        mask = np.ones(n, dtype=np.float32) * 0.1
        hits = 0
        for i, name in enumerate(joint_names):
            for kw in keywords:
                if kw in name:
                    mask[i] = 1.0
                    hits += 1
                    break
        if hits == 0:
            return np.ones(n, dtype=np.float32)
        # print(f"  [Focus] Targeting {group_name} ({hits} joints)")
        return mask

    def _select_leg_focus_mask(self) -> np.ndarray:
        n = self._robot_config.num_joints if self._robot_config else 0
        if n <= 0:
            return np.array([], dtype=np.float32)
        weights = np.ones(n, dtype=np.float32) * 0.1
        names = getattr(self._robot_config, "joint_names", None) or []
        leg_idxs: List[int] = []
        if names:
            for i, nm in enumerate(names[:n]):
                s = nm.lower()
                if ("hip" in s) or ("knee" in s) or ("ankle" in s):
                    leg_idxs.append(i)
        if (not leg_idxs) and n == 12:
            leg_idxs = list(range(n))
        for i in leg_idxs:
            if 0 <= i < n:
                weights[i] = 1.0
        return weights

    def _calculate_adaptive_energy(self) -> float:
        cfg = self.config.mutation_energy_schedule
        base_step = self.config.mutation_step_size
        steps_since_crash = self._stats.total_steps
        if not hasattr(self, '_last_crash_step'):
            self._last_crash_step = 0
        delta = self._stats.total_steps - self._last_crash_step
        factor = 1.0 + min(4.0, delta / 5000.0)
        return base_step * factor

    def _mutate_seed(
        self,
        seed: Seed,
        strategy: MutationStrategy,
        primitive_name: Optional[str] = None
    ) -> np.ndarray:
        try:
            from physfuzz.mcass import mutate_random
            from physfuzz.mcass.types import clip_state
        except ImportError:
            from mcass import mutate_random
            from physfuzz.mcass.types import clip_state
        mcass_input_state = seed.state
        robot_config = self._robot_config
        _is_static = bool(getattr(self.config, 'static_mode', False))
        if _is_static:
            mcass_input_state = mcass_input_state.copy()
            mcass_input_state[robot_config.num_joints:] = 0.0
        if self._stats.total_mutations == 0:
            self._logger.debug(f"DEBUG: RobotConfig NumJoints: {robot_config.num_joints}")
        step_size = self.config.mutation_step_size
        num_steps = self.config.mutation_num_steps
        current_step_size = step_size
        current_num_steps = num_steps
        current_strategy = strategy
        if self.config.enable_adaptive_mutation and current_strategy not in (
            MutationStrategy.MDPFUZZ, MutationStrategy.DRLFUZZ
        ):
            danger = seed.danger_score
            if danger > 30.0:
                current_step_size *= 0.5
                current_num_steps = int(current_num_steps * 1.5)
                # if current_strategy == MutationStrategy.RANDOM:
                #     current_strategy = MutationStrategy.HYBRID
                self._logger.debug(f"Adaptive: High Danger ({danger:.1f}) -> Fine tuning (Step={current_step_size:.3f})")
            elif danger < 5.0:
                current_step_size *= 1.5
                current_num_steps = max(1, int(current_num_steps * 0.8))
                self._logger.debug(f"Adaptive: Safe Zone -> Exploration (Step={current_step_size:.3f})")
        _big_jump_prob = float(getattr(self.config, 'big_jump_prob', 0.10))
        _is_physfuzz_strategy = current_strategy not in (
            MutationStrategy.RANDOM, MutationStrategy.MDPFUZZ, MutationStrategy.DRLFUZZ
        )
        if (_is_physfuzz_strategy
                and _big_jump_prob > 0
                and np.random.rand() < _big_jump_prob):
            _mult = float(getattr(self.config, 'big_jump_step_multiplier', 8.0))
            _bj_steps = int(getattr(self.config, 'big_jump_num_steps', 3))
            current_step_size *= _mult
            current_num_steps = _bj_steps
            self._logger.debug(
                f"[BigJump] Triggered: step={current_step_size:.3f} "
                f"× {_mult}, steps={_bj_steps}"
            )
        #   total_displacement = step_size × num_steps
        # MDPFuzz: σ = total / √n_joints (E[||ΔN(0,σ²I)||] ≈ σ√n = total)
        _total_budget = current_step_size * current_num_steps
        if current_strategy == MutationStrategy.DRLFUZZ:
            current_step_size = _total_budget
            current_num_steps = 1
        elif current_strategy == MutationStrategy.MDPFUZZ:
            _n_j = robot_config.num_joints
            current_step_size = _total_budget / max(np.sqrt(_n_j), 1.0)  # σ = total/√n
            current_num_steps = 1
        focus_mask = None
        _use_smart_focus = (
            self.config.enable_smart_focus
            and self._wrapped_policy is not None
            and current_strategy not in (MutationStrategy.MDPFUZZ, MutationStrategy.DRLFUZZ)
        )
        if _use_smart_focus:
            try:
                from physfuzz.mcass.objective import EpistemicDangerObjective
                temp_epi = EpistemicDangerObjective(self._wrapped_policy)
                device = 'cpu'
                try:
                    if hasattr(self._wrapped_policy, 'parameters'):
                        device = next(self._wrapped_policy.parameters()).device
                    elif hasattr(self._wrapped_policy, 'device'):
                        device = self._wrapped_policy.device
                except:
                    pass
                state_t = torch.tensor(mcass_input_state, dtype=torch.float32, device=device, requires_grad=True)
                grad_t = temp_epi.gradient(state_t)
                if isinstance(grad_t, torch.Tensor):
                    grad_np = grad_t.detach().cpu().numpy()
                else:
                    grad_np = grad_t
                n = robot_config.num_joints
                pos_grad = np.abs(grad_np[:n])
                if np.max(pos_grad) > 1e-6:
                    pos_grad = pos_grad / np.max(pos_grad)
                    focus_mask = pos_grad + 0.2
                    self._logger.debug(f"Smart Focus Active. Top joint idx: {np.argmax(pos_grad)}")
                else:
                    focus_mask = self._select_focus_mask()
            except Exception as e:
                self._logger.warning(f"Smart focus calculation failed: {e}. Fallback to random.")
                focus_mask = self._select_focus_mask()
        else:
            focus_mask = self._select_focus_mask()
        # primitive_name = None
        # if getattr(self.config, "pose_primitive_prob", 0.0) > 0:
        #     if np.random.rand() < self.config.pose_primitive_prob:
        #         primitive_name = getattr(self.config, "pose_primitive_name", "squat")
        # primitive_name = None # None first
        if primitive_name is not None:
            try:
                focus_mask = self._select_leg_focus_mask()
            except Exception:
                pass
        objective = self._get_adaptive_objective(focus_mask, primitive_name=primitive_name)
        epi_only_objective = None
        if current_strategy in (MutationStrategy.DRLFUZZ, MutationStrategy.GRADIENT):
            epi_only_objective = self._get_epistemic_only_objective(focus_mask)
        kinematics_model = self._executor
        foot_links = ("left_ankle_roll_link", "right_ankle_roll_link")
        try:
            if self._mutator is None: self.initialize()
            if current_strategy == MutationStrategy.RANDOM:
                self._mutator.config.mutation.use_manifold_projection = False
                self._mutator.config.mutation.use_gradient = False
                result = mutate_random(mcass_input_state, robot_config, current_step_size, current_num_steps)
            elif current_strategy == MutationStrategy.MDPFUZZ:
                # ── MDPFuzz (ISSTA'22): random perturbation, no gradient, no manifold ──
                from physfuzz.mcass.types import MutationResult
                n = robot_config.num_joints
                q_orig = mcass_input_state[:n].copy()
                if self._mdpfuzz is not None:
                    q_mut = self._mdpfuzz.mutate(q_orig, step_size=current_step_size)
                else:
                    q_mut = q_orig + np.random.randn(n) * current_step_size
                    q_mut = np.clip(q_mut, robot_config.joint_limits_lower, robot_config.joint_limits_upper)
                mutated_state = mcass_input_state.copy()
                mutated_state[:n] = q_mut
                result = MutationResult(
                    mutated_state=mutated_state,
                    original_state=mcass_input_state,
                    delta=q_mut - q_orig,
                    direction=q_mut - q_orig,
                    magnitude=float(np.linalg.norm(q_mut - q_orig)),
                    danger_score=0.0,
                    original_danger=float(seed.danger_score),
                    constraint_violation=0.0,
                    on_manifold=False,
                    num_steps=1,
                    success=True,
                )
            elif current_strategy == MutationStrategy.DRLFUZZ:
                # ── DRLFuzz (JSS'24): single-step gradient ascent, no manifold ──
                from physfuzz.mcass.types import MutationResult
                n = robot_config.num_joints
                q_orig = mcass_input_state[:n].copy()
                _grad_obj = epi_only_objective if epi_only_objective is not None else objective
                try:
                    grad = _grad_obj.gradient(mcass_input_state)[:n]
                except Exception:
                    grad = np.random.randn(n)
                if self._drlfuzz is not None:
                    q_mut = self._drlfuzz.mutate_single_step(
                        q_orig, grad, step_size=current_step_size
                    )
                else:
                    grad_norm = np.linalg.norm(grad)
                    if grad_norm > 1e-10:
                        q_mut = q_orig + current_step_size * grad / grad_norm
                    else:
                        q_mut = q_orig + np.random.randn(n) * current_step_size
                    q_mut = np.clip(q_mut, robot_config.joint_limits_lower, robot_config.joint_limits_upper)
                mutated_state = mcass_input_state.copy()
                mutated_state[:n] = q_mut
                danger = 0.0
                try:
                    danger = float(objective.compute(mutated_state))
                except Exception:
                    pass
                result = MutationResult(
                    mutated_state=mutated_state,
                    original_state=mcass_input_state,
                    delta=q_mut - q_orig,
                    direction=q_mut - q_orig,
                    magnitude=float(np.linalg.norm(q_mut - q_orig)),
                    danger_score=danger,
                    original_danger=float(seed.danger_score),
                    constraint_violation=0.0,
                    on_manifold=False,
                    num_steps=1,
                    success=True,
                )
            else:
                self._mutator.config.mutation.use_gradient = True
                self._mutator.config.mutation.step_size = current_step_size
                self._mutator.config.mutation.num_steps = current_num_steps
                self._mutator.config.mutation.random_ratio = (
                    float(getattr(self.config, 'hybrid_random_ratio', 0.01))
                    if current_strategy == MutationStrategy.HYBRID else 0.0
                )
                if current_strategy == MutationStrategy.GRADIENT:
                    self._mutator.config.mutation.use_manifold_projection = False
                else:
                    self._mutator.config.mutation.use_manifold_projection = True
                use_manifold = (current_strategy in [MutationStrategy.MCASS, MutationStrategy.HYBRID])
                mutate_objective = objective
                if current_strategy == MutationStrategy.GRADIENT and epi_only_objective is not None:
                    mutate_objective = epi_only_objective
                result = self._mutator.mutate(
                    state=mcass_input_state,
                    robot_config=robot_config,
                    objective=mutate_objective,
                    kinematics=kinematics_model,
                    policy=self._wrapped_policy,
                    foot_links=foot_links if use_manifold else None,
                    # task_constraint=self._task_constraint if use_manifold else None
                    task_constraint=None,
                    disable_task_constraints=self.config.disable_task_constraints,
                    static_mode=_is_static,
                )
            mutated_state = result.mutated_state
            seed._danger_before_mutation = float(seed.danger_score)
            seed._danger_after_mutation  = float(result.danger_score) if hasattr(result, 'danger_score') else None
            try:
                log_prob = float(getattr(self.config, "log_objective_components_prob", 0.02))
                if (primitive_name is not None) or (np.random.rand() < log_prob):
                    if hasattr(objective, "compute_components"):
                        comp_before = objective.compute_components(mcass_input_state)
                        comp_after = objective.compute_components(mutated_state)
                        self._logger.info(
                            "[ObjComp] "
                            f"prim={primitive_name} | "
                            f"Total {comp_before.get('total',0):.3f}->{comp_after.get('total',0):.3f} | "
                            f"Geo(limit/dev/vel/rand) {comp_before.get('geo_limit',0):.3f}/{comp_before.get('geo_dev',0):.3f}/{comp_before.get('geo_vel',0):.3f}/{comp_before.get('geo_rand',0):.3f} -> "
                            f"{comp_after.get('geo_limit',0):.3f}/{comp_after.get('geo_dev',0):.3f}/{comp_after.get('geo_vel',0):.3f}/{comp_after.get('geo_rand',0):.3f} | "
                            f"Prim {comp_before.get('prim_total',0):.3f}->{comp_after.get('prim_total',0):.3f} | "
                            f"Epi {comp_before.get('epi',0):.3f}->{comp_after.get('epi',0):.3f} | "
                            f"Walk {comp_before.get('walk',0):.3f}->{comp_after.get('walk',0):.3f}"
                        )
                        if primitive_name == "squat":
                            self._logger.info(
                                "[ObjComp-Squat] "
                                f"L(hip/knee/ank) {comp_after.get('prim_left_p_hip',0):.2f}/"
                                f"{comp_after.get('prim_left_p_knee',0):.2f}/"
                                f"{comp_after.get('prim_left_p_ankle',0):.2f} | "
                                f"R(hip/knee/ank) {comp_after.get('prim_right_p_hip',0):.2f}/"
                                f"{comp_after.get('prim_right_p_knee',0):.2f}/"
                                f"{comp_after.get('prim_right_p_ankle',0):.2f} | "
                                f"Asym {comp_after.get('prim_asym',0):.2f}"
                            )
            except Exception as e:
                self._logger.debug(f"Objective component logging failed: {e}")
        except Exception as e:
            self._logger.warning(f"[Error] Mutation failed: {e}. Fallback.")
            noise = np.random.randn(len(seed.state)) * current_step_size
            mutated_state = seed.state + noise
        if self.config.static_mode:
            n = self._robot_config.num_joints
            mutated_state[n:] = 0.0
            # current_velocities = seed.state[n:]
            # mutated_state[n:] = current_velocities
        try:
            mutated_state = clip_state(mutated_state, self._robot_config)
        except ImportError:
            n = self._robot_config.num_joints
            q = mutated_state[:n]
            dq = mutated_state[n:]
            q = np.clip(q, self._robot_config.joint_limits_lower, self._robot_config.joint_limits_upper)
            dq = np.clip(dq, -self._robot_config.velocity_limits, self._robot_config.velocity_limits)
            mutated_state = np.concatenate([q, dq])
        return mutated_state

    def _perform_physical_check(self, state: np.ndarray) -> bool:
        n = self._robot_config.num_joints
        q = state[:n]
        dq = state[n:]
        self._stats.total_physical_checks += 1
        if hasattr(self._executor, "evaluate_pose_contact_metrics"):
            try:
                metrics = self._executor.evaluate_pose_contact_metrics(q, dq, align_base=True)
                pen = float(metrics["penetration_depth"])
                self._stats.penetration_depth += pen
                foot_height_min = float(metrics.get("foot_height_min", 0.0))
                self._stats.foot_height_min += foot_height_min
                foot_height_diff = float(metrics.get("foot_height_diff", 0.0))
                self._stats.foot_height_diff += foot_height_diff
                com_outside_dist = float(metrics.get("com_outside_dist", 0.0))
                self._stats.com_outside_dist += com_outside_dist
                phys_valid = metrics.get("phys_valid", False)
                if not phys_valid:
                    self._stats.physical_violations += 1
                if np.random.rand() < 1.01:
                    mark = "✓" if phys_valid else "✗"
                    self._logger.info(
                        f"[PhysValid] {mark} pen={pen*1000:.2f}mm "
                        # f"min_contact_dist={metrics['min_contact_dist']*1000:.2f}mm "
                        f"num_contacts={metrics['num_contacts']} "
                        f"foot_height_min={metrics.get('foot_height_min',0)*1000:.1f}mm "
                        f"foot_height_diff={metrics.get('foot_height_diff',0)*1000:.1f}mm "
                        f"base_height={metrics.get('base_height',0):.1f}m "
                        f"com_outside_dist={metrics.get('com_outside_dist', 0)*1000:.1f}mm "
                        f"tilt_angle_deg={metrics.get('tilt_angle_deg',0):.1f}° | "
                        f"violation_flags={metrics.get('violation_flags',0)}"
                    )
                return phys_valid
            except Exception as e:
                self._logger.warning(f"Physical check failed: {e}")
                return False
        else:
            return True

    def _set_joint_state(self, state: np.ndarray):
        n = self._robot_config.num_joints
        q = state[:n]
        dq = state[n:]
        if hasattr(self._executor, "set_joint_state_aligned") and getattr(self.config, "static_mode", False):
            self._executor.set_joint_state_aligned(q, dq)
            return
        qpos, qvel = self._executor.get_state()
        if len(qpos) >= 7 + n:
            qpos[7:7+n] = q
        if len(qvel) >= 6 + n:
            qvel[6:6+n] = dq
        self._executor.set_state(qpos, qvel)

    def _get_observation(self) -> np.ndarray:
        if hasattr(self._executor, 'get_observation'):
            return self._executor.get_observation()
        qpos, qvel = self._executor.get_state()
        return np.concatenate([qpos, qvel])

    def _check_crash(self, step_result) -> Optional[Tuple[CrashType, str, Dict]]:
        qpos, qvel = self._executor.get_state()
        n = self._robot_config.num_joints
        if len(qpos) >= 7:
            base_pos  = qpos[:3]
            base_quat = qpos[3:7]
            joint_pos_sdk = qpos[7:7+n] if len(qpos) >= 7+n else None
        else:
            base_pos  = None
            base_quat = None
            joint_pos_sdk = qpos[:n]
        if len(qvel) >= 6:
            base_lin_vel  = qvel[:3]
            base_ang_vel  = qvel[3:6]
            joint_vel_sdk = qvel[6:6+n] if len(qvel) >= 6+n else None
        else:
            base_lin_vel  = None
            base_ang_vel  = None
            joint_vel_sdk = qvel[:n]
        # joint_ids_map: SDK index i → policy index joint_ids_map[i]
        jmap = None
        try:
            jmap = getattr(self._executor.config.control, 'joint_ids_map', None)
        except Exception:
            pass
        if jmap is not None:
            jmap = np.asarray(jmap, dtype=np.int32)
            joint_pos = joint_pos_sdk[jmap] if joint_pos_sdk is not None else None
            joint_vel = joint_vel_sdk[jmap] if joint_vel_sdk is not None else None
        else:
            joint_pos = joint_pos_sdk
            joint_vel = joint_vel_sdk
        joint_torques = None
        joint_targets = None
        try:
            info = step_result.info if hasattr(step_result, 'info') else None
            if isinstance(info, dict):
                jt = info.get('joint_torques', None)
                if jt is not None:
                    jt = np.asarray(jt, dtype=np.float32)
                    joint_torques = jt[jmap] if (jmap is not None and len(jt) == n) else jt
                tgt = info.get('joint_targets', None)
                if tgt is not None:
                    joint_targets = np.asarray(tgt, dtype=np.float32)[:n]
        except Exception:
            pass
        return self._detector.detect(
            state=np.concatenate([qpos, qvel]),
            info=step_result.info if hasattr(step_result, 'info') else None,
            base_position=base_pos,
            base_orientation=base_quat,
            base_linear_velocity=base_lin_vel,
            base_angular_velocity=base_ang_vel,
            joint_positions=joint_pos,
            joint_velocities=joint_vel,
            joint_torques=joint_torques,
            joint_targets=joint_targets,
        )

    def _handle_crash(
        self,
        crash: CrashInfo,
        # strategy: MutationStrategy
        strategy_name: str
    ):
        self._stats.total_crashes += 1
        crash_type = crash.crash_type.value
        self._stats.crashes_by_type[crash_type] = \
            self._stats.crashes_by_type.get(crash_type, 0) + 1
        # strategy_name = strategy.value
        self._stats.crashes_by_strategy[strategy_name] = \
            self._stats.crashes_by_strategy.get(strategy_name, 0) + 1
        if getattr(crash, 'physical_valid', False):
            self._stats.physical_valid_crashes = \
                getattr(self._stats, 'physical_valid_crashes', 0) + 1
            self._stats.valid_crashes_by_type[crash_type] = \
                self._stats.valid_crashes_by_type.get(crash_type, 0) + 1
        else:
            self._stats.physical_invalid_crashes = \
                getattr(self._stats, 'physical_invalid_crashes', 0) + 1
        danger = crash.seed.danger_score if crash.seed else self._compute_adaptive_danger(crash.final_state)
        if crash.mutation_strategy is None:
            crash.mutation_strategy = strategy_name
        if crash.experiment_condition is None:
            crash.experiment_condition = getattr(self.config, 'experiment_condition', None)
        if crash.danger_before_mutation is None:
            if crash.seed is not None:
                crash.danger_before_mutation = getattr(crash.seed, '_danger_before_mutation', danger)
                crash.danger_after_mutation  = getattr(crash.seed, '_danger_after_mutation', None)
            else:
                crash.danger_before_mutation = danger
        self._reporter.log_crash_event(
            crash, strategy_name, danger,
            episode=self._stats.total_episodes,
        )
        current_ep = self._stats.total_episodes
        if self.config.save_all_crashes or crash.is_terminal:
            # self._reporter.save_crash(crash)
            self._reporter.save_crash(crash, episode=current_ep)
        for callback in self._on_crash_callbacks:
            callback(crash)
        self._last_crash_step = self._stats.total_steps

    def _update_mutation_stats(
        self,
        # strategy: MutationStrategy,
        strategy_name: str,
        crashed: bool
    ):
        # strategy_name = strategy.value
        self._stats.mutations_by_strategy[strategy_name] = \
            self._stats.mutations_by_strategy.get(strategy_name, 0) + 1

    def _maybe_add_seed(
        self,
        parent: Seed,
        mutated_state: np.ndarray,
        strategy: MutationStrategy,
        bonus_behavior: float = 0.0,
        bonus_crash: float = 0.0,
        primitive_name: Optional[str] = None,
    ):
        raw_danger = self._compute_adaptive_danger(mutated_state)
        # danger = compute_danger_score(mutated_state, self._robot_config)
        n = self._robot_config.num_joints
        q_mut = mutated_state[:n]
        dq_mut = mutated_state[n:]
        # is_joint_new, joint_grid_id = self._coverage_manager.check_joint_novelty(q_mut, dq_mut)
        try:
            is_joint_new, joint_grid_id, idx_tuple, feats = self._coverage_manager.check_joint_novelty_detailed(q_mut, dq_mut)
        except Exception:
            is_joint_new, joint_grid_id = self._coverage_manager.check_joint_novelty(q_mut, dq_mut)
            idx_tuple, feats = None, None
        bonus_joint = 0.0
        if is_joint_new and self.config.enable_joint_bonus:
            bonus_joint = 2.0
            self._logger.debug(f"[Discovery] New Joint Grid: {joint_grid_id}")
        admission_score = raw_danger + bonus_joint + bonus_behavior + bonus_crash
        if raw_danger > 0.0001:
            self._logger.debug(f"Seed Eval -Danger Score: {raw_danger:.4f} (Parent: {parent.danger_score:.4f})")
        accepted = False
        reason = ""
        # import random
        # if random.random() < 0.1:
        #     accepted = True
        #     reason = "Random Injection (Debug)"
        queue_size = self._seed_manager.queue.size
        max_queue_size = self._seed_manager.queue.max_size
        if queue_size < max_queue_size * 0.8:
            if admission_score > parent.danger_score - 1.0:
                accepted = True
                reason = f"Queue Filling ({queue_size}/{max_queue_size})"
        if is_joint_new and self.config.enable_joint_bonus:
            accepted = True
            reason = f"New Joint Grid {joint_grid_id}"
        elif bonus_behavior > 1.0 and self.config.enable_behavior_bonus:
            accepted = True
            reason = f"Behavior Bonus (+{bonus_behavior})"
        elif bonus_crash >= 5.0 and self.config.enable_crash_bonus:
            accepted = True
            reason = f"Crash Bonus (+{bonus_crash})"
        elif admission_score > parent.danger_score:
            accepted = True
            reason = f"Danger Improved ({parent.danger_score:.4f} -> {admission_score:.4f})"
        elif not accepted:
            n_j = self._robot_config.num_joints
            try:
                parent_q = np.asarray(parent.joint_positions, dtype=np.float64)
                displacement = float(np.linalg.norm(q_mut - parent_q[:n_j]))
            except Exception:
                displacement = 0.0
            _disp_thresh = 0.3 * np.sqrt(n_j)
            _danger_floor = parent.danger_score - 3.0
            if displacement > _disp_thresh and admission_score > _danger_floor:
                accepted = True
                reason = f"LargeDisplacement ({displacement:.2f}>{_disp_thresh:.2f}, score>{_danger_floor:.2f})"
        try:
            from pathlib import Path as _Path
            import csv as _csv
            trace_path = _Path(self.config.output_dir) / "coverage_trace.csv"
            write_header = (not trace_path.exists())
            with open(trace_path, "a", newline="") as f:
                w = _csv.writer(f)
                if write_header:
                    w.writerow([
                        "episode","parent_id","strategy","primitive",
                        "grid_id","is_joint_new",
                        "idx1","idx2","idx3","idx4",
                        "f_pose","f_spread","f_energy","f_arm",
                        "raw_danger","bonus_joint","bonus_behavior","bonus_crash","admission_score",
                        "accepted","reason"
                    ])
                i1=i2=i3=i4=f1=f2=f3=f4=""
                if idx_tuple is not None:
                    if len(idx_tuple) == 4:
                        i1,i2,i3,i4 = idx_tuple
                    else:
                        i1,i2,i3 = idx_tuple[:3]
                if feats is not None:
                    if len(feats) == 4:
                        f1,f2,f3,f4 = feats
                    else:
                        f1,f2,f3 = feats[:3]
                w.writerow([
                    int(self._stats.total_episodes),
                    int(getattr(parent,"id",-1)),
                    getattr(strategy,"value",str(strategy)),
                    "" if primitive_name is None else str(primitive_name),
                    int(joint_grid_id),
                    int(1 if is_joint_new else 0),
                    i1,i2,i3,i4,
                    f1,f2,f3,f4,
                    float(raw_danger), float(bonus_joint), float(bonus_behavior), float(bonus_crash), float(admission_score),
                    int(1 if accepted else 0),
                    str(reason)
                ])
        except Exception:
            pass
        self._logger.debug(
            f"Eval Seed | Grid: {joint_grid_id} | NewJoint: {is_joint_new} | "
            f"raw={raw_danger:.4f} +j{bonus_joint} +b{bonus_behavior} +c{bonus_crash} "
            f"= adm {admission_score:.4f} (Parent: {parent.danger_score:.4f}) | "
            f"Result: {'ACCEPT' if accepted else 'REJECT'} ({reason})"
        )
        if accepted:
            stored_danger = raw_danger + bonus_crash * 0.5
            new_seed = self._seed_manager.create_seed(
                joint_positions=q_mut,
                joint_velocities=dq_mut,
                parent=parent,
                strategy=strategy,
                danger_score=stored_danger,
            )
            new_seed.bonus_joint    = bonus_joint
            new_seed.bonus_behavior = bonus_behavior
            new_seed.bonus_crash    = bonus_crash
            new_seed.coverage_hash  = joint_grid_id
            try:
                if hasattr(new_seed, 'context'):
                    new_seed.context = {}
                    new_seed.context["joint_idx_tuple"] = idx_tuple
                    new_seed.context["joint_feats"] = feats
                    if primitive_name is not None: new_seed.context["primitive_name"] = primitive_name or "none"
            except Exception:
                pass
            if np.random.rand() < 0.5 and self.config.seed_noise_enabled and self._last_phys_valid:
                if not is_joint_new:
                    noise_std = float(getattr(self.config, 'seed_noise_std', 0.05))
                    q_noisy = q_mut + np.random.randn(*q_mut.shape) * noise_std
                    q_noisy = np.clip(q_noisy, self._robot_config.joint_limits_lower, self._robot_config.joint_limits_upper)
                    dq_noisy = dq_mut.copy()
                    if not self.config.static_mode:
                        dq_noisy += np.random.randn(*dq_mut.shape) * noise_std
                        dq_noisy = np.clip(dq_noisy, -self._robot_config.velocity_limits, self._robot_config.velocity_limits)
                    is_new, grid_id, idx_tuple, feats = \
                            self._coverage_manager.check_joint_novelty_detailed(q_noisy, dq_noisy)
                    if is_new:
                        raw_danger = self._compute_adaptive_danger(np.concatenate([q_noisy, dq_noisy]))
                        stored_danger = raw_danger + bonus_crash * 0.5
                        new_seed.joint_positions = q_noisy
                        new_seed.joint_velocities = dq_noisy
                        new_seed.danger_score = stored_danger
                        new_seed.coverage_hash = grid_id
                        if hasattr(new_seed, 'context'):
                            if new_seed.context is None:
                                new_seed.context = {}
                            new_seed.context["noise_added"] = True
                            new_seed.context["joint_idx_tuple"] = idx_tuple
                            new_seed.context["joint_feats"] = feats
                        self._coverage_manager.register_joint_grid(joint_grid_id)
            if self._seed_manager.add_seed(new_seed):
                tag = "[NEW]" if is_joint_new else "[OPT]"
                if bonus_behavior > 1.0: tag = "[BEH]" # Behavior
                self._logger.info(f"{tag} Seed added (ID: {new_seed.id}, Danger: {raw_danger:.4f}, Grid: {joint_grid_id})")
                if is_joint_new:
                    self._coverage_manager.register_joint_grid(joint_grid_id)
                    self._last_new_joint_ep = self._stats.total_episodes
                    if self._seed_manager and hasattr(self._seed_manager, "queue"):
                        self._seed_manager.queue.set_escape_mode(False, None)
                    self._escape_active = False
                self._stats.seeds_created += 1
                self._stats.max_generation = max(self._stats.max_generation, new_seed.generation)
                stats = self._coverage_manager.get_stats()
                self._stats.unique_states = stats['joint_grids'] + stats['behavior_grids']
                self._reporter.save_seed(new_seed)
                self._reporter.log_seed_event(
                    episode=self._stats.total_episodes,
                    seed=new_seed,
                    is_joint_new=is_joint_new,
                    accepted_to_queue=True,
                    reason=reason,
                    strategy=getattr(strategy, 'value', str(strategy)),
                )
            else:
                self._logger.debug(f"Queue Rejected Seed (Map-Elites Full/Worse): Grid {joint_grid_id}")
                self._reporter.log_seed_event(
                    episode=self._stats.total_episodes,
                    seed=new_seed,
                    is_joint_new=is_joint_new,
                    accepted_to_queue=False,
                    reason=f"MapElites_Rejected({reason})",
                    strategy=getattr(strategy, 'value', str(strategy)),
                )

    def _process_execution_feedback(self, seed: Seed, episode_stats: Dict):
        max_height = episode_stats.get('max_height', 0.5)
        max_vel = episode_stats.get('max_velocity', 0.0)
        # max_tilt = episode_stats.get('max_tilt', 0.0)
        max_pitch = episode_stats.get('max_pitch', 0.0)
        max_roll = episode_stats.get('max_roll', 0.0)
        is_behavior_new, behavior_grid_id = self._coverage_manager.check_behavior_novelty(
            max_height, max_vel, max_pitch, max_roll
        )
        if is_behavior_new:
            self._logger.info(f"[BEHAVIOR DISCOVERY] New Behavior! H:{max_height:.2f} V:{max_vel:.2f} P:{max_pitch:.2f} R:{max_roll:.2f}")
            self._coverage_manager.register_behavior_grid(behavior_grid_id)
            bonus_seed = self._seed_manager.create_seed(
                joint_positions=seed.joint_positions,
                joint_velocities=seed.joint_velocities,
                parent=seed,
                strategy=seed.mutation_strategy,
                danger_score=seed.danger_score + 5.0
            )
            bonus_seed.tags = ["BEHAVIOR_ELITE"]
            if self._seed_manager.add_seed(bonus_seed):
                self._logger.info(f"   -> Seed {seed.id} promoted to Elite {bonus_seed.id} due to unique behavior.")

    def _finalize(self):
        try:
            from pathlib import Path as _Path
            out_dir = _Path(self.config.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            if hasattr(self._coverage_manager, "export_joint_bins"):
                self._coverage_manager.export_joint_bins(str(out_dir / "joint_bins.csv"))
            if hasattr(self._coverage_manager, "export_behavior_bins"):
                self._coverage_manager.export_behavior_bins(str(out_dir / "behavior_bins.csv"))
        except Exception:
            pass
        self._reporter.save_stats(self._stats)
        report = self._reporter.generate_report(
            self._stats,
            self._seed_manager.stats() if self._seed_manager else None
        )
        self._logger.info(report)

    def stop(self):
        self._running = False

    @property
    def stats(self) -> FuzzerStats:
        return self._stats

    def get_crashes(self) -> List[Path]:
        if self._reporter:
            return self._reporter.list_crashes()
        return []

    def replay_crash(self, crash: CrashInfo, mode: str = 'static', speed: float = 1.0) -> bool:
        if self._executor is None:
            raise ValueError("Executor not set")
        try:
            dt = self._executor.config.simulation.control_dt
        except AttributeError:
            dt = 0.02 # Fallback defaults
        speed = float(speed)
        target_frame_time = (dt / speed) if speed > 0 else 0.0
        self._logger.info(f"[Replay] dt={dt:.4f}, speed={speed:.2f}, target_frame_time={target_frame_time:.4f}")
        self._logger.info(f"\nReplaying crash: {crash.crash_type.value} (Mode: {mode})")
        self._logger.info(f"Step: {crash.step}, Message: {crash.message}")
        # -------- Joint dims & mapping --------
        n = None
        if self._robot_config is not None:
            n = int(self._robot_config.num_joints)
        else:
            cfg = getattr(self._executor, 'config', None)
            if cfg is not None and hasattr(cfg, 'num_joints'):
                n = int(cfg.num_joints)
        if n is None:
            raise RuntimeError("Cannot determine num_joints for replay")
        cfg = getattr(self._executor, 'config', None)
        jmap = None
        if cfg is not None and hasattr(cfg, 'control'):
            jmap = getattr(cfg.control, 'joint_ids_map', None)
        if jmap is not None:
            jmap = np.asarray(jmap, dtype=np.int64)
            if jmap.shape[0] != n:
                self._logger.warning(f"joint_ids_map dim mismatch: {jmap.shape[0]} != {n}, ignore mapping")
                jmap = None
        def mj_to_policy(q_mj: np.ndarray) -> np.ndarray:
            q_mj = np.asarray(q_mj, dtype=np.float32).reshape(n)
            return q_mj.copy() if jmap is None else q_mj[jmap].copy()
        def policy_to_mj(q_pol: np.ndarray) -> np.ndarray:
            q_pol = np.asarray(q_pol, dtype=np.float32).reshape(n)
            if jmap is None:
                return q_pol.copy()
            q_mj = np.zeros(n, dtype=np.float32)
            q_mj[jmap] = q_pol
            return q_mj
        def extract_q_dq_policy():
            # Priority: start_state -> seed -> trajectory[0]
            if crash.start_state is not None:
                s = np.asarray(crash.start_state, dtype=np.float32)
                if s.shape[0] >= 2 * n:
                    return s[:n].copy(), s[n:2*n].copy()
                if s.shape[0] >= n:
                    return s[:n].copy(), np.zeros(n, dtype=np.float32)
            if crash.seed is not None and getattr(crash.seed, 'joint_positions', None) is not None:
                q = np.asarray(crash.seed.joint_positions, dtype=np.float32).reshape(-1)[:n].copy()
                dq = None
                if getattr(crash.seed, 'joint_velocities', None) is not None:
                    dq = np.asarray(crash.seed.joint_velocities, dtype=np.float32).reshape(-1)[:n].copy()
                else:
                    dq = np.zeros(n, dtype=np.float32)
                return q, dq
            if crash.trajectory is not None and len(crash.trajectory) > 0:
                s0 = np.asarray(crash.trajectory[0], dtype=np.float32).reshape(-1)
                # Common: trajectory stores qpos (nq = 7 + n)
                if s0.shape[0] >= 7 + n:
                    q_mj = s0[7:7+n]
                    return mj_to_policy(q_mj), np.zeros(n, dtype=np.float32)
            return None, None
        def init_reachable_pose(q_target_policy: np.ndarray) -> bool:
            """Use teleport init; fall back to aligned-state injection on failure."""
            self._executor.reset()
            if hasattr(self._executor, 'teleport_init_to_pose'):
                try:
                    ok, diag = self._executor.teleport_init_to_pose(q_target_policy)
                    if ok:
                        ip = diag.get('impulse_probe') if isinstance(diag, dict) else None
                        if isinstance(ip, dict) and 'is_anomalous' in ip:
                            tag = "ANOMALY" if ip['is_anomalous'] else "clean"
                            self._logger.info(
                                f"[ImpulseProbe] {tag} triggers={ip.get('triggers', [])} "
                                f"qvel_j={ip.get('qvel_joint_norm_after', 0):.4f} "
                                f"base_vz_delta={ip.get('base_vz_delta', 0):+.4f} "
                                f"max_cf={ip.get('max_contact_f_after', 0):.1f}N "
                                f"pen={ip.get('max_penetration_before_mm', 0):.2f}mm"
                            )
                        self._logger.info(f"[ReplayInit] teleport_init_to_pose ok | {diag}")
                        return True
                    self._logger.warning(f"[ReplayInit] teleport_init_to_pose failed | {diag}")
                except Exception as e:
                    self._logger.warning(f"[ReplayInit] teleport_init_to_pose exception: {e}")
            try:
                if hasattr(self._executor, 'set_joint_state_aligned'):
                    q_mj = policy_to_mj(q_target_policy)
                    dq_mj = np.zeros(n, dtype=np.float32)
                    self._executor.set_joint_state_aligned(q_mj, dq_mj, reset_orientation=True)
                    # Apply injection by stepping once
                    self._executor.step(external_action=np.zeros(n, dtype=np.float32))
                    self._logger.info("[ReplayInit] fallback set_joint_state_aligned ok")
                    return True
            except Exception as e:
                self._logger.warning(f"[ReplayInit] fallback set_joint_state_aligned failed: {e}")
            try:
                st = np.concatenate([np.asarray(q_target_policy, dtype=np.float32).reshape(n), np.zeros(n, dtype=np.float32)])
                self._set_joint_state(st)
                self._executor.step(external_action=np.zeros(n, dtype=np.float32))
                self._logger.info("[ReplayInit] fallback _set_joint_state ok")
                return True
            except Exception as e:
                self._logger.error(f"[ReplayInit] fallback _set_joint_state failed: {e}")
                return False
        if mode == 'dynamic':
            self._logger.info("Dynamic Replay: Resetting to start state and running policy...")
            # if crash.start_state is None:
            #     self._logger.error("Cannot run dynamic replay: 'start_state' is missing in crash file.")
            #     return False
            q0, _dq0 = extract_q_dq_policy()
            if q0 is None:
                self._logger.error("Cannot run dynamic replay: missing start_state/seed/trajectory[0]")
                return False
            # self._executor.reset()
            # self._set_joint_state(crash.start_state)
            if not init_reachable_pose(q0):
                return False
            self._logger.info("Dynamic Replay: running policy from reachable init pose...")
            # self._logger.info("Running simulation for 2000 steps...")
            def progress_monitor(res):
                if target_frame_time > 0:
                    time.sleep(target_frame_time)
                if getattr(res, 'step_count', 0) % 100 == 0:
                    self._logger.info(f"Step {getattr(res, 'step_count', 0)}")
                return False # Don't stop
            self._executor.run_episode(
                max_steps=1000,
                warmup_steps=0,
                step_callback=progress_monitor,
                reset_at_start=False
            )
            self._logger.info("Dynamic replay finished.")
            return True
        if crash.trajectory is None or crash.actions is None:
            self._logger.warning("No trajectory data found. Setting crash state only.")
            self._executor.reset()
            # self._set_joint_state(crash.seed.state)
            if crash.final_state is not None:
                n = self._robot_config.num_joints
                q = crash.final_state[:len(crash.final_state)//2]
                dq = crash.final_state[len(crash.final_state)//2:]
                self._executor.set_state(q, dq)
            return True
        if crash.actions is not None and len(crash.actions) > 0:
            q0, _dq0 = extract_q_dq_policy()
            if q0 is None:
                self._logger.warning("No start pose found for actions replay; will try direct state init from trajectory/final_state")
            else:
                if not init_reachable_pose(q0):
                    return False
            self._logger.info(f"Static Replay: replaying {len(crash.actions)} actions...")
            for i, action in enumerate(crash.actions):
                start_time = time.perf_counter()
                self._executor.step(external_action=np.asarray(action, dtype=np.float32))
                if target_frame_time > 0:
                    elapsed = time.perf_counter() - start_time
                    sleep_time = target_frame_time - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                if (i + 1) % 50 == 0:
                    self._logger.info(f"Step {i+1}/{len(crash.actions)}")
            self._logger.info("Replay Finished.")
            return True
        # Fallback: trajectory visualization (qpos-only)
        if crash.trajectory is not None and len(crash.trajectory) > 0:
            self._logger.warning("No actions found; visualizing trajectory by setting qpos frame-by-frame (non-dynamic).")
            self._executor.reset()
            info = self._executor.get_model_info()
            nq, nv = int(info.nq), int(info.nv)
            for i, s in enumerate(crash.trajectory):
                sv = np.asarray(s, dtype=np.float32).reshape(-1)
                if sv.shape[0] >= nq + nv:
                    qpos = sv[:nq]
                    qvel = sv[nq:nq+nv]
                elif sv.shape[0] >= nq:
                    qpos = sv[:nq]
                    qvel = np.zeros(nv, dtype=np.float32)
                else:
                    # Unknown format
                    continue
                self._executor.set_state(qpos, qvel)
                # Ensure immediate refresh when supported
                if hasattr(self._executor, '_apply_injection'):
                    try:
                        self._executor._apply_injection()
                    except Exception:
                        pass
                if getattr(self._executor, 'viewer', None) is not None:
                    try:
                        self._executor.viewer.sync()
                    except Exception:
                        pass
                if target_frame_time > 0:
                    time.sleep(target_frame_time)
                if (i + 1) % 200 == 0:
                    self._logger.info(f"Frame {i+1}/{len(crash.trajectory)}")
            self._logger.info("Trajectory visualization finished.")
            return True
        # Fallback: show final_state if available
        if crash.final_state is not None:
            self._logger.warning("No actions/trajectory; injecting final_state only.")
            info = self._executor.get_model_info()
            nq, nv = int(info.nq), int(info.nv)
            sv = np.asarray(crash.final_state, dtype=np.float32).reshape(-1)
            if sv.shape[0] >= nq + nv:
                qpos = sv[:nq]
                qvel = sv[nq:nq+nv]
            elif sv.shape[0] >= nq:
                qpos = sv[:nq]
                qvel = np.zeros(nv, dtype=np.float32)
            else:
                self._logger.error("final_state dim too small")
                return False
            self._executor.reset()
            self._executor.set_state(qpos, qvel)
            try:
                self._executor.step(external_action=np.zeros(n, dtype=np.float32))
            except Exception:
                pass
            return True
        self._logger.error("Replay failed: crash file has no actions/trajectory/final_state")
        return False

def create_fuzzer(
    executor,
    policy_fn: Callable,
    robot_config,
    config: Optional[FuzzerConfig] = None,
    task_constraint = None
) -> PhysFuzz:
    """
    Args:
        robot_config: MCASS RobotConfig
    """
    fuzzer = PhysFuzz(config)
    fuzzer.set_executor(executor)
    fuzzer.set_policy(policy_fn)
    fuzzer.set_robot_config(robot_config)
    if task_constraint:
        fuzzer.set_task_constraint(task_constraint)
    return fuzzer
