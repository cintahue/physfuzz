import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from collections import deque

@dataclass
class ObservationTermConfig:
    name: str
    dim: int
    scale: np.ndarray
    clip: Optional[tuple] = None
    history_length: int = 1
    params: Dict[str, Any] = field(default_factory=dict)
    @property
    def total_dim(self) -> int:
        return self.dim * self.history_length

class ObservationTerm(ABC):
    def __init__(self, config: ObservationTermConfig):
        self.config = config
        self.name = config.name
        self._history = deque(maxlen=config.history_length)
        _zero = np.zeros(config.dim, dtype=np.float32)
        for _ in range(config.history_length):
            self._history.append(_zero.copy())
        self._output = np.zeros(config.total_dim, dtype=np.float32)

    @abstractmethod
    def compute(self, state: 'RobotState') -> np.ndarray:
        pass

    def get_observation(self, state: 'RobotState') -> np.ndarray:
        """
        Returns:
            shape: (history_length * dim,)
        """
        current = self.compute(state)
        scaled = current * self.config.scale
        if self.config.clip is not None:
            scaled = np.clip(scaled, self.config.clip[0], self.config.clip[1])
        self._history.append(scaled)
        idx = 0
        for i in range(self.config.history_length):
            self._output[idx:idx+self.config.dim] = self._history[i]
            idx += self.config.dim
        return self._output.copy()

    def reset(self):
        self._history.clear()
        _zero = np.zeros(self.config.dim, dtype=np.float32)
        for _ in range(self.config.history_length):
            self._history.append(_zero.copy())

@dataclass
class RobotState:
    qpos: np.ndarray
    qvel: np.ndarray
    base_pos: Optional[np.ndarray] = None       # (3,) xyz
    base_quat: Optional[np.ndarray] = None      # (4,) wxyz
    base_lin_vel: Optional[np.ndarray] = None   # (3,)
    base_ang_vel: Optional[np.ndarray] = None   # (3,)
    joint_pos: Optional[np.ndarray] = None      # (num_joints,)
    joint_vel: Optional[np.ndarray] = None      # (num_joints,)
    cmd: Optional[np.ndarray] = None
    last_action: Optional[np.ndarray] = None
    sim_time: float = 0.0
    default_joint_pos: Optional[np.ndarray] = None

class StateParser:
    def __init__(
        self,
        num_joints: int,
        base_pos_idx: tuple = (0, 3),
        base_quat_idx: tuple = (3, 7),
        joint_pos_start: int = 7,
        base_vel_idx: tuple = (0, 3),
        base_angvel_idx: tuple = (3, 6),
        joint_vel_start: int = 6,
        joint_ids_map: Optional[List[int]] = None
    ):
        self.num_joints = num_joints
        self.base_pos_idx = base_pos_idx
        self.base_quat_idx = base_quat_idx
        self.joint_pos_start = joint_pos_start
        self.base_vel_idx = base_vel_idx
        self.base_angvel_idx = base_angvel_idx
        self.joint_vel_start = joint_vel_start
        self.joint_ids_map = np.array(joint_ids_map) if joint_ids_map is not None else None

    def parse(self, qpos: np.ndarray, qvel: np.ndarray) -> RobotState:
        state = RobotState(qpos=qpos, qvel=qvel)
        state.base_pos = qpos[self.base_pos_idx[0]:self.base_pos_idx[1]]
        state.base_quat = qpos[self.base_quat_idx[0]:self.base_quat_idx[1]]
        state.base_lin_vel = qvel[self.base_vel_idx[0]:self.base_vel_idx[1]]
        state.base_ang_vel = qvel[self.base_angvel_idx[0]:self.base_angvel_idx[1]]
        raw_joint_pos = qpos[self.joint_pos_start : self.joint_pos_start + self.num_joints]
        raw_joint_vel = qvel[self.joint_vel_start : self.joint_vel_start + self.num_joints]
        if self.joint_ids_map is not None:
            state.joint_pos = raw_joint_pos[self.joint_ids_map]
            state.joint_vel = raw_joint_vel[self.joint_ids_map]
        else:
            state.joint_pos = raw_joint_pos
            state.joint_vel = raw_joint_vel
        return state

class BaseAngVelTerm(ObservationTerm):
    def compute(self, state: RobotState) -> np.ndarray:
        return state.base_ang_vel.astype(np.float32)

class ProjectedGravityTerm(ObservationTerm):
    def compute(self, state: RobotState) -> np.ndarray:
        quat = state.base_quat  # [qw, qx, qy, qz]
        qw, qx, qy, qz = quat
        gravity = np.zeros(3, dtype=np.float32)
        gravity[0] = 2 * (-qz * qx + qw * qy)
        gravity[1] = -2 * (qz * qy + qw * qx)
        gravity[2] = 1 - 2 * (qw * qw + qz * qz)
        return gravity

class VelocityCommandsTerm(ObservationTerm):
    def compute(self, state: RobotState) -> np.ndarray:
        if state.cmd is None:
            return np.zeros(3, dtype=np.float32)
        return state.cmd.astype(np.float32)

class JointPosRelTerm(ObservationTerm):
    def compute(self, state: RobotState) -> np.ndarray:
        if state.default_joint_pos is not None:
            return (state.joint_pos - state.default_joint_pos).astype(np.float32)
        return state.joint_pos.astype(np.float32)

class JointVelRelTerm(ObservationTerm):
    def compute(self, state: RobotState) -> np.ndarray:
        return state.joint_vel.astype(np.float32)

class LastActionTerm(ObservationTerm):
    def compute(self, state: RobotState) -> np.ndarray:
        if state.last_action is None:
            return np.zeros(self.config.dim, dtype=np.float32)
        return state.last_action.astype(np.float32)

class GaitPhaseTerm(ObservationTerm):
    def __init__(self, config: ObservationTermConfig):
        super().__init__(config)
        self.period = config.params.get('period', 0.8)

    def compute(self, state: RobotState) -> np.ndarray:
        phase = (state.sim_time % self.period) / self.period
        return np.array([
            np.sin(2 * np.pi * phase),
            np.cos(2 * np.pi * phase)
        ], dtype=np.float32)

OBSERVATION_TERMS: Dict[str, type] = {
    'base_ang_vel': BaseAngVelTerm,
    'projected_gravity': ProjectedGravityTerm,
    'velocity_commands': VelocityCommandsTerm,
    'keyboard_velocity_commands': VelocityCommandsTerm,
    'joint_pos_rel': JointPosRelTerm,
    'joint_vel_rel': JointVelRelTerm,
    'last_action': LastActionTerm,
    'gait_phase': GaitPhaseTerm,
}

def register_observation_term(name: str, term_class: type):
    OBSERVATION_TERMS[name] = term_class

@dataclass
class DynamicObservationConfig:
    terms: List[ObservationTermConfig]
    @property
    def total_dim(self) -> int:
        return sum(t.total_dim for t in self.terms)

    @classmethod
    def from_dict(cls, obs_dict: Dict, num_joints: int) -> 'DynamicObservationConfig':
        terms = []
        dim_map = {
            'base_ang_vel': 3,
            'projected_gravity': 3,
            'velocity_commands': 3,
            'keyboard_velocity_commands': 3,
            'joint_pos_rel': num_joints,
            'joint_vel_rel': num_joints,
            'last_action': num_joints,
            'gait_phase': 2,
        }
        for name, cfg in obs_dict.items():
            if cfg is None:
                continue
            dim = dim_map.get(name)
            if dim is None:
                scale = cfg.get('scale', [1.0])
                dim = len(scale) if isinstance(scale, list) else 1
            scale = cfg.get('scale', [1.0] * dim)
            if isinstance(scale, (int, float)):
                scale = [scale] * dim
            scale = np.array(scale, dtype=np.float32)
            clip_val = cfg.get('clip')
            clip = tuple(clip_val) if clip_val else None
            history_length = cfg.get('history_length', 1)
            params = cfg.get('params', {}) or {}
            term_config = ObservationTermConfig(
                name=name,
                dim=dim,
                scale=scale,
                clip=clip,
                history_length=history_length,
                params=params
            )
            terms.append(term_config)
        return cls(terms=terms)

class DynamicObservationBuilder:
    def __init__(
        self,
        config: DynamicObservationConfig,
        state_parser: StateParser,
        default_joint_pos: Optional[np.ndarray] = None
    ):
        self.config = config
        self.state_parser = state_parser
        self.default_joint_pos = default_joint_pos
        self.terms: List[ObservationTerm] = []
        for term_config in config.terms:
            term_class = OBSERVATION_TERMS.get(term_config.name)
            if term_class is None:
                raise ValueError(f"Unknown observation term: {term_config.name}")
            self.terms.append(term_class(term_config))
        self._obs = np.zeros(config.total_dim, dtype=np.float32)
        self._last_action: Optional[np.ndarray] = None
        self._cmd: Optional[np.ndarray] = None

    @property
    def obs_dim(self) -> int:
        return self.config.total_dim

    def build(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        sim_time: float = 0.0,
        cmd: Optional[np.ndarray] = None,
        action: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if action is not None:
            self._last_action = action
        if cmd is not None:
            self._cmd = cmd
        state = self.state_parser.parse(qpos, qvel)
        state.sim_time = sim_time
        state.cmd = self._cmd
        state.last_action = self._last_action
        state.default_joint_pos = self.default_joint_pos
        idx = 0
        for term in self.terms:
            obs_part = term.get_observation(state)
            self._obs[idx:idx + term.config.total_dim] = obs_part
            idx += term.config.total_dim
        return self._obs.copy()

    def reset(self):
        for term in self.terms:
            term.reset()
        self._last_action = None
        self._obs.fill(0)

    def set_cmd(self, cmd: np.ndarray):
        self._cmd = cmd

    def update_last_action(self, action: np.ndarray):
        self._last_action = action

    def get_term_info(self) -> Dict[str, Dict]:
        info = {}
        offset = 0
        for term in self.terms:
            info[term.name] = {
                'dim': term.config.dim,
                'history_length': term.config.history_length,
                'total_dim': term.config.total_dim,
                'offset': offset,
                'scale': term.config.scale.tolist()
            }
            offset += term.config.total_dim
        return info

def create_g1_12dof_obs_config() -> DynamicObservationConfig:
    return DynamicObservationConfig(terms=[
        ObservationTermConfig(
            name='base_ang_vel',
            dim=3,
            scale=np.array([0.25, 0.25, 0.25]),
            history_length=1
        ),
        ObservationTermConfig(
            name='projected_gravity',
            dim=3,
            scale=np.array([1.0, 1.0, 1.0]),
            history_length=1
        ),
        ObservationTermConfig(
            name='velocity_commands',
            dim=3,
            scale=np.array([2.0, 2.0, 0.25]),
            history_length=1
        ),
        ObservationTermConfig(
            name='joint_pos_rel',
            dim=12,
            scale=np.ones(12),
            history_length=1
        ),
        ObservationTermConfig(
            name='joint_vel_rel',
            dim=12,
            scale=np.full(12, 0.05),
            history_length=1
        ),
        ObservationTermConfig(
            name='last_action',
            dim=12,
            scale=np.ones(12),
            history_length=1
        ),
        ObservationTermConfig(
            name='gait_phase',
            dim=2,
            scale=np.ones(2),
            history_length=1,
            params={'period': 0.8}
        ),
    ])

def create_g1_29dof_obs_config() -> DynamicObservationConfig:
    return DynamicObservationConfig(terms=[
        ObservationTermConfig(
            name='base_ang_vel',
            dim=3,
            scale=np.array([0.2, 0.2, 0.2]),
            history_length=5
        ),
        ObservationTermConfig(
            name='projected_gravity',
            dim=3,
            scale=np.ones(3),
            history_length=5
        ),
        ObservationTermConfig(
            name='velocity_commands',
            dim=3,
            scale=np.ones(3),
            history_length=5
        ),
        ObservationTermConfig(
            name='joint_pos_rel',
            dim=29,
            scale=np.ones(29),
            history_length=5
        ),
        ObservationTermConfig(
            name='joint_vel_rel',
            dim=29,
            scale=np.full(29, 0.05),
            history_length=5
        ),
        ObservationTermConfig(
            name='last_action',
            dim=29,
            scale=np.ones(29),
            history_length=5
        ),
    ])

def create_g1_mjlab_obs_config() -> DynamicObservationConfig:
    """Layout: [bav(3), pg(3), vc(3), gait_phase(2), jpr(29), jvr(29), la(29)] = 98"""
    return DynamicObservationConfig(terms=[
        ObservationTermConfig(
            name='base_ang_vel',
            dim=3,
            scale=np.ones(3),
            history_length=1
        ),
        ObservationTermConfig(
            name='projected_gravity',
            dim=3,
            scale=np.ones(3),
            history_length=1
        ),
        ObservationTermConfig(
            name='velocity_commands',
            dim=3,
            scale=np.ones(3),
            history_length=1
        ),
        ObservationTermConfig(
            name='gait_phase',
            dim=2,
            scale=np.ones(2),
            history_length=1,
            params={'period': 0.6}
        ),
        ObservationTermConfig(
            name='joint_pos_rel',
            dim=29,
            scale=np.ones(29),
            history_length=1
        ),
        ObservationTermConfig(
            name='joint_vel_rel',
            dim=29,
            scale=np.ones(29),
            history_length=1
        ),
        ObservationTermConfig(
            name='last_action',
            dim=29,
            scale=np.ones(29),
            history_length=1
        ),
    ])

def create_observation_builder(
    obs_type: str = 'auto',
    num_joints: int = 12,
    obs_config_dict: Optional[Dict] = None,
    default_joint_pos: Optional[np.ndarray] = None,
    joint_ids_map: Optional[List[int]] = None
) -> DynamicObservationBuilder:
    if obs_config_dict is not None:
        config = DynamicObservationConfig.from_dict(obs_config_dict, num_joints)
    elif obs_type == 'g1_12dof':
        config = create_g1_12dof_obs_config()
    elif obs_type == 'g1_29dof':
        config = create_g1_29dof_obs_config()
    elif obs_type == 'g1_mjlab':
        config = create_g1_mjlab_obs_config()
    elif obs_type == 'auto':
        if num_joints == 12:
            config = create_g1_12dof_obs_config()
        elif num_joints == 29:
            config = create_g1_29dof_obs_config()
        else:
            raise ValueError(f"Cannot auto-detect obs config for {num_joints} joints")
    else:
        raise ValueError(f"Unknown obs_type: {obs_type}")
    # state_parser = StateParser(num_joints=num_joints)
    state_parser = StateParser(
        num_joints=num_joints,
        joint_ids_map=joint_ids_map
    )
    return DynamicObservationBuilder(
        config=config,
        state_parser=state_parser,
        default_joint_pos=default_joint_pos
    )
