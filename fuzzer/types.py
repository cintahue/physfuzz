from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from enum import Enum
from pathlib import Path
import numpy as np
import time
import json

class CrashType(Enum):
    FALL = "fall"
    JOINT_LIMIT = "joint_limit"
    VELOCITY_LIMIT = "velocity_limit"
    SELF_COLLISION = "self_collision"
    TORQUE_LIMIT = "torque_limit"
    TRACKING_ERROR = "tracking_error"
    TIMEOUT = "timeout"
    NAN = "nan"
    CUSTOM = "custom"
    DIVERGENCE = "divergence"

class MutationStrategy(Enum):
    RANDOM = "random"
    GRADIENT = "gradient"
    MCASS = "mcass"
    HYBRID = "hybrid"
    MDPFUZZ = "mdpfuzz"
    DRLFUZZ = "drlfuzz"

class InjectionMode(Enum):
    START = "start"
    INTERVAL = "interval"
    RANDOM = "random"
    STATE_OVERRIDE = "state_override"
    ACTION_BIAS = "action_bias"
    TARGET_TRAP = "target_trap"

@dataclass
class Seed:
    id: int
    joint_positions: np.ndarray      # q
    joint_velocities: np.ndarray     # q_dot
    base_position: Optional[np.ndarray] = None
    base_orientation: Optional[np.ndarray] = None
    parent_id: Optional[int] = None
    mutation_strategy: Optional[MutationStrategy] = None
    generation: int = 0
    danger_score: float = 0.0
    bonus_joint: float = 0.0
    bonus_behavior: float = 0.0
    bonus_crash: float = 0.0
    coverage_hash: Optional[int] = None
    created_at: float = field(default_factory=time.time)
    context: Optional[Dict] = None
    @property
    def state(self) -> np.ndarray:
        return np.concatenate([self.joint_positions, self.joint_velocities])

    @classmethod
    def from_state(
        cls,
        state: np.ndarray,
        num_joints: int,
        seed_id: int = 0,
        **kwargs
    ) -> 'Seed':
        return cls(
            id=seed_id,
            joint_positions=state[:num_joints].copy(),
            joint_velocities=state[num_joints:].copy(),
            **kwargs
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'joint_positions': self.joint_positions.tolist(),
            'joint_velocities': self.joint_velocities.tolist(),
            'base_position': self.base_position.tolist() if self.base_position is not None else None,
            'base_orientation': self.base_orientation.tolist() if self.base_orientation is not None else None,
            'parent_id': self.parent_id,
            'mutation_strategy': self.mutation_strategy.value if self.mutation_strategy else None,
            'generation': self.generation,
            'danger_score': self.danger_score,
            'bonus_joint': self.bonus_joint,
            'bonus_behavior': self.bonus_behavior,
            'bonus_crash': self.bonus_crash,
            'coverage_hash': self.coverage_hash,
            'created_at': self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Seed':
        return cls(
            id=data['id'],
            joint_positions=np.array(data['joint_positions']),
            joint_velocities=np.array(data['joint_velocities']),
            base_position=np.array(data['base_position']) if data.get('base_position') else None,
            base_orientation=np.array(data['base_orientation']) if data.get('base_orientation') else None,
            parent_id=data.get('parent_id'),
            mutation_strategy=MutationStrategy(data['mutation_strategy']) if data.get('mutation_strategy') else None,
            generation=data.get('generation', 0),
            danger_score=data.get('danger_score', 0.0),
            bonus_joint=data.get('bonus_joint', 0.0),
            bonus_behavior=data.get('bonus_behavior', 0.0),
            bonus_crash=data.get('bonus_crash', 0.0),
            coverage_hash=data.get('coverage_hash'),
            created_at=data.get('created_at', time.time()),
        )

@dataclass
class Crash:
    type: CrashType
    message: str
    info: Dict[str, Any] = field(default_factory=dict)
    is_terminal: bool = True
    signature: str = ""

@dataclass
class CrashInfo:
    crash_type: CrashType
    seed: Optional[Seed]
    final_state: Optional[np.ndarray] = None
    step: int = 0
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    is_terminal: bool = True
    signature: str = ""
    mutation_signature: str = ""
    attack_signature: str = ""
    start_state: Optional[np.ndarray] = None
    trajectory: Optional[List[np.ndarray]] = None
    actions: Optional[List[np.ndarray]] = None
    timestamp: float = field(default_factory=time.time)
    physical_valid: Optional[bool] = None
    mutation_strategy: Optional[str] = None
    experiment_condition: Optional[str] = None
    danger_before_mutation: Optional[float] = None
    danger_after_mutation: Optional[float] = None
    init_diag: Optional[Dict[str, Any]] = None
    def to_dict(self) -> Dict[str, Any]:
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert(v) for v in obj]
            return obj
        result = {
            'crash_type': self.crash_type.value,
            'seed': self.seed.to_dict() if self.seed is not None else None,
            'step': int(self.step),
            'message': self.message,
            'details': convert(self.details),
            'is_terminal': self.is_terminal,
            'signature': self.signature,
            'mutation_signature': self.mutation_signature,
            'physical_valid': self.physical_valid,
            'timestamp': float(self.timestamp),
            'mutation_strategy': self.mutation_strategy,
            'experiment_condition': self.experiment_condition,
            'danger_before_mutation': self.danger_before_mutation,
            'danger_after_mutation': self.danger_after_mutation,
        }
        if self.final_state is not None:
            result['final_state'] = convert(self.final_state)
        if self.start_state is not None:
            if isinstance(self.start_state, (list, tuple)):
                result['start_state'] = self.start_state
            else:
                result['start_state'] = convert(self.start_state)
        if self.trajectory is not None:
            result['trajectory'] = [convert(s) for s in self.trajectory]
        if self.actions is not None:
            result['actions'] = [convert(a) for a in self.actions]
        if self.init_diag is not None:
            result['init_diag'] = convert(self.init_diag)
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CrashInfo':
        return cls(
            crash_type=CrashType(data['crash_type']),
            seed=Seed.from_dict(data['seed']) if data.get('seed') else None,
            final_state=np.array(data['final_state']) if data.get('final_state') else None,
            step=data.get('step', 0),
            message=data.get('message', ''),
            details=data.get('details', {}),
            is_terminal=data.get('is_terminal', True),
            signature=data.get('signature', ''),
            mutation_signature=data.get('mutation_signature', ""),
            physical_valid=data.get('physical_valid'),
            start_state=np.array(data['start_state']) if data.get('start_state') else None,
            trajectory=[np.array(s) for s in data['trajectory']] if data.get('trajectory') else None,
            actions=[np.array(a) for a in data['actions']] if data.get('actions') else None,
            timestamp=data.get('timestamp', time.time()),
            mutation_strategy=data.get('mutation_strategy'),
            experiment_condition=data.get('experiment_condition'),
            danger_before_mutation=data.get('danger_before_mutation'),
            danger_after_mutation=data.get('danger_after_mutation'),
            init_diag=data.get('init_diag'),
        )

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> 'CrashInfo':
        with open(path, 'r') as f:
            return cls.from_dict(json.load(f))

@dataclass
class FuzzerConfig:
    max_episodes: int = 10000
    max_steps_per_episode: int = 500
    seed_queue_size: int = 100
    use_map_elites: bool = True
    baseline: bool = False
    sanity_check: bool = False
    static_mode: bool = False
    mutation_step_size: float = 0.02
    mutation_num_steps: int = 10
    mutation_strategies: List[MutationStrategy] = field(
        default_factory=lambda: [MutationStrategy.MCASS, MutationStrategy.HYBRID]
    )
    strategy_weights: Optional[List[float]] = None
    force_strategy: Optional[str] = None
    mutation_energy_schedule: Dict[str, float] = field(
        default_factory=lambda: {'initial': 0.05, 'decay': 1.0, 'min': 0.01, 'max': 0.2}
    )
    enable_smart_focus: bool = False
    enable_adaptive_mutation: bool = False
    injection_mode: InjectionMode = InjectionMode.START
    injection_interval: int = 100
    injection_probability: float = 0.01
    min_base_height: float = 0.2
    max_joint_velocity: float = 20.0
    max_base_velocity: float = 5.0
    exploration_ratio: float = 0.5
    output_dir: str = "fuzz_output"
    save_all_crashes: bool = True
    save_physical_invalid: bool = False
    save_trajectory: bool = False
    record_trajectory: bool = False
    log_interval: int = 100
    crash_dedup_threshold: float = 0.2
    use_contact_constraint: bool = False
    contact_links: List[str] = field(default_factory=lambda: ['left_foot', 'right_foot'])
    disable_epistemic: bool = False
    disable_walking: bool = False
    disable_geometric: bool = False
    disable_task_constraints: bool = False
    use_yaml_seeds: bool = True
    use_teleport_init: bool = True
    teleport_settle_steps: int = 20
    teleport_settle_kp_scale: float = 1.0
    teleport_settle_kd_scale: float = 2.0
    enable_physical_check: bool = True
    enable_behavior_bonus: bool = True
    enable_joint_bonus: bool = True
    enable_crash_bonus: bool = True
    favor_high_danger: bool = True
    map_elites_sparse_sampling: bool = True
    map_elites_sampling_gamma: float = 1.0
    #   |Q|_max           = max(max_episodes // 10, 100)
    #   cell_capacity     = max(|Q|_max // 10, 10)
    #     max_episodes=5000  → |Q|_max=500  → cell_capacity=50
    map_elites_cell_capacity: int = -1
    def __post_init__(self):
        if self.map_elites_cell_capacity < 0:
            q_max = max(self.max_episodes // 10, 100)
            self.map_elites_cell_capacity = max(q_max // 10, 10)
        if self.seed_queue_size == 100:
            self.seed_queue_size = max(self.max_episodes // 10, 100)
    pose_primitive_prob: float = 0.2
    pose_primitive_name: str = None
    initial_seeds_path: Optional[str] = None   # e.g. "seeds.yaml"
    initial_seeds_noise_q: float = 0.02
    initial_seeds_noise_dq: float = 0.0
    initial_seeds_copies: int = 3
    initial_seeds_use_default_fallback: bool = True
    speed: float = 1.0
    cmd_init_override: Optional[List[float]] = None
    disable_manifold_correction: bool = False
    experiment_condition: Optional[str] = None
    coverage_snapshot_interval: int = 50
    # ── Crash-State Re-seeding ──────────────────────────────────────────────
    crash_reseed_enabled: bool = True
    crash_reseed_neighbors: int = 1
    crash_reseed_noise_std: float = 0.05
    seed_noise_enabled: bool = True
    seed_noise_std: float = 0.02
    hybrid_random_ratio: float = 0.01
    big_jump_prob: float = 0.10
    big_jump_step_multiplier: float = 10.0
    big_jump_num_steps: int = 3
    escape_patience_episodes: int = 10
    # ── Coverage-Guided Random Fuzzing ─────────────────────────────────────
    coverage_guided_random: bool = False
    baseline_obs_noise_std: float = 0.01

@dataclass
class FuzzerStats:
    total_episodes: int = 0
    total_steps: int = 0
    total_crashes: int = 0
    crashes_by_type: Dict[str, int] = field(default_factory=dict)
    valid_crashes_by_type: Dict[str, int] = field(default_factory=dict)
    mutations_by_strategy: Dict[str, int] = field(default_factory=dict)
    crashes_by_strategy: Dict[str, int] = field(default_factory=dict)
    total_mutations: int = 0
    successful_mutations: int = 0
    total_attacks: int = 0
    successful_attacks: int = 0
    total_physical_checks: int = 0
    physical_violations: int = 0
    foot_height_diff : float = 0.0
    foot_height_min: float = 0.0
    penetration_depth: float = 0.0
    com_outside_dist: float = 0.0
    physical_valid_crashes: int = 0
    # false_positive_rate = physical_invalid_crashes / total_crashes
    # viability_rate       = physical_valid_crashes  / total_crashes
    physical_invalid_crashes: int = 0
    seeds_created: int = 0
    max_generation: int = 0
    unique_states: int = 0
    start_time: float = field(default_factory=time.time)
    total_mutation_time: float = 0.0
    total_rollout_time: float = 0.0
    total_seed_mgmt_time: float = 0.0
    total_physical_check_time: float = 0.0
    @property
    def avg_foot_height_diff(self) -> float:
        return self.foot_height_diff / self.total_physical_checks if self.total_physical_checks > 0 else 0.0

    @property
    def avg_foot_height_min(self) -> float:
        return self.foot_height_min / self.total_physical_checks if self.total_physical_checks > 0 else 0.0

    @property
    def avg_penetration_depth(self) -> float:
        return self.penetration_depth / self.total_physical_checks if self.total_physical_checks > 0 else 0.0

    @property
    def avg_com_outside_dist(self) -> float:
        return self.com_outside_dist / self.total_physical_checks if self.total_physical_checks > 0 else 0.0

    @property
    def violation_rate(self) -> float:
        return self.physical_violations / self.total_physical_checks if self.total_physical_checks > 0 else 0.0

    @property
    def elapsed_time(self) -> float:
        return time.time() - self.start_time

    @property
    def episodes_per_second(self) -> float:
        if self.elapsed_time > 0:
            return self.total_episodes / self.elapsed_time
        return 0.0

    @property
    def avg_mutation_time(self) -> float:
        if self.total_mutations > 0:
            return (self.total_mutation_time / self.total_mutations) * 1000
        return 0.0

    @property
    def avg_rollout_time(self) -> float:
        if self.total_episodes > 0:
            return (self.total_rollout_time / self.total_episodes) * 1000
        return 0.0

    @property
    def overhead_ratio(self) -> float:
        total = self.total_mutation_time + self.total_rollout_time
        if total > 0:
            return self.total_mutation_time / total
        return 0.0

    @property
    def valid_crashes_per_hour(self) -> float:
        hours = self.elapsed_time / 3600.0
        if hours > 0:
            return self.physical_valid_crashes / hours
        return 0.0

    @property
    def effective_throughput(self) -> float:
        if self.total_episodes > 0:
            return self.physical_valid_crashes / self.total_episodes
        return 0.0

    @property
    def mutations_per_second(self) -> float:
        if self.total_mutation_time > 0:
            return self.total_mutations / self.total_mutation_time
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps,
            'total_crashes': self.total_crashes,
            'crashes_by_type': self.crashes_by_type,
            'valid_crashes_by_type': self.valid_crashes_by_type,
            'mutations_by_strategy': self.mutations_by_strategy,
            'crashes_by_strategy': self.crashes_by_strategy,
            'seeds_created': self.seeds_created,
            'max_generation': self.max_generation,
            'unique_states': self.unique_states,
            'elapsed_time': self.elapsed_time,
            'episodes_per_second': self.episodes_per_second,
            'total_mutations': self.total_mutations,
            'successful_mutations': self.successful_mutations,
            'total_physical_checks': self.total_physical_checks,
            'physical_violations': self.physical_violations,
            'avg_foot_height_diff': self.avg_foot_height_diff,
            'avg_foot_height_min': self.avg_foot_height_min,
            'avg_penetration_depth': self.avg_penetration_depth,
            'avg_com_outside_dist': self.avg_com_outside_dist,
            'physical_valid_crashes': self.physical_valid_crashes,
            'physical_invalid_crashes': self.physical_invalid_crashes,
            'total_mutation_time': self.total_mutation_time,
            'total_rollout_time': self.total_rollout_time,
            'total_seed_mgmt_time': self.total_seed_mgmt_time,
            'total_physical_check_time': self.total_physical_check_time,
            'avg_mutation_time_ms': self.avg_mutation_time,
            'avg_rollout_time_ms': self.avg_rollout_time,
            'overhead_ratio': self.overhead_ratio,
            'valid_crashes_per_hour': self.valid_crashes_per_hour,
            'effective_throughput': self.effective_throughput,
            'mutations_per_second': self.mutations_per_second,
        }

    def summary(self) -> str:
        lines = [
            f"=== Fuzzer Stats ===",
            f"Episodes: {self.total_episodes}",
            f"Steps: {self.total_steps}",
            f"Crashes: {self.total_crashes}",
            f"Time: {self.elapsed_time:.1f}s",
            f"Speed: {self.episodes_per_second:.1f} eps/s",
        ]
        if self.crashes_by_type:
            lines.append("Crashes by type:")
            for t, c in sorted(self.crashes_by_type.items()):
                lines.append(f"  {t}: {c}")
        return "\n".join(lines)

@dataclass
class AttackEvent:
    episode: int
    step: int
    trigger_phase: float
    target_score: float
    duration: int
    outcome: str
    min_height: float
    max_tilt: float
    recovery_time: int
    # attack_vector_id: str = ""
