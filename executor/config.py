from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from pathlib import Path
import yaml
import numpy as np

@dataclass
class SimulationConfig:
    duration: float = 60.0
    dt: float = 0.002
    control_decimation: int = 10
    @property
    def control_dt(self) -> float:
        return self.dt * self.control_decimation

@dataclass
class ControlConfig:
    kps: np.ndarray
    kds: np.ndarray
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    action_offset: Optional[np.ndarray] = None
    joint_ids_map: Optional[List[int]] = None
    torque_limits: Optional[np.ndarray] = None

@dataclass
class ExecutorConfig:
    policy_path: str
    xml_path: str
    simulation: SimulationConfig
    control: ControlConfig
    observations: Dict[str, Any]
    num_joints: int
    cmd_init: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.0, 0.0]))
    cmd_ranges: Optional[Dict[str, List[float]]] = None
    raw_config: Dict = field(default_factory=dict)
    format: str = 'auto'  # 'rl_gym', 'rl_lab', 'auto'

class ConfigLoader:
    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = Path(base_dir) if base_dir else None

    def load(self, config_path: str) -> ExecutorConfig:
        config_path = Path(config_path)
        with open(config_path, 'r') as f:
            raw = yaml.safe_load(f)
        base_dir = self.base_dir or config_path.parent
        if 'observations' in raw and isinstance(raw['observations'], dict):
            return self._parse_rl_lab_format(raw, base_dir)
            print("Detected unitree_rl_lab format")
        else:
            return self._parse_rl_gym_format(raw, base_dir)
            print("Detected unitree_rl_gym format")

    def _parse_rl_gym_format(self, raw: dict, base_dir: Path) -> ExecutorConfig:
        policy_path = self._resolve_path(raw.get('policy_path', ''), base_dir)
        xml_path = self._resolve_path(raw.get('xml_path', ''), base_dir)
        simulation = SimulationConfig(
            duration=raw.get('simulation_duration', 60.0),
            dt=raw.get('simulation_dt', 0.002),
            control_decimation=raw.get('control_decimation', 10)
        )
        num_actions = raw.get('num_actions', 12)
        default_angles = np.array(raw.get('default_angles', [0.0] * num_actions), dtype=np.float32)
        action_scale = raw.get('action_scale', 0.25)
        if isinstance(action_scale, (int, float)):
            action_scale = np.full(num_actions, action_scale, dtype=np.float32)
        else:
            action_scale = np.array(action_scale, dtype=np.float32)
        torque_limits = raw.get('torque_limits', None)
        if torque_limits is not None:
            torque_limits = np.array(torque_limits, dtype=np.float32)
        control = ControlConfig(
            kps=np.array(raw.get('kps', [100.0] * num_actions), dtype=np.float32),
            kds=np.array(raw.get('kds', [2.0] * num_actions), dtype=np.float32),
            default_joint_pos=default_angles,
            action_scale=action_scale,
            action_offset=default_angles.copy(),
            torque_limits=torque_limits
        )
        ang_vel_scale = raw.get('ang_vel_scale', 0.25)
        dof_pos_scale = raw.get('dof_pos_scale', 1.0)
        dof_vel_scale = raw.get('dof_vel_scale', 0.05)
        cmd_scale = raw.get('cmd_scale', [2.0, 2.0, 0.25])
        observations = {
            'base_ang_vel': {
                'scale': [ang_vel_scale] * 3,
                'history_length': 1
            },
            'projected_gravity': {
                'scale': [1.0, 1.0, 1.0],
                'history_length': 1
            },
            'velocity_commands': {
                'scale': cmd_scale,
                'history_length': 1
            },
            'joint_pos_rel': {
                'scale': [dof_pos_scale] * num_actions,
                'history_length': 1
            },
            'joint_vel_rel': {
                'scale': [dof_vel_scale] * num_actions,
                'history_length': 1
            },
            'last_action': {
                'scale': [1.0] * num_actions,
                'history_length': 1
            },
            'gait_phase': {
                'scale': [1.0, 1.0],
                'history_length': 1,
                'params': {'period': raw.get('gait_period', 0.8)}
            }
        }
        return ExecutorConfig(
            policy_path=str(policy_path),
            xml_path=str(xml_path),
            simulation=simulation,
            control=control,
            observations=observations,
            num_joints=num_actions,
            cmd_init=np.array(raw.get('cmd_init', [0.5, 0.0, 0.0]), dtype=np.float32),
            raw_config=raw,
            format='rl_gym'
        )

    def _parse_rl_lab_format(self, raw: dict, base_dir: Path) -> ExecutorConfig:
        policy_path = self._resolve_path(raw.get('policy_path', ''), base_dir)
        xml_path = self._resolve_path(raw.get('xml_path', ''), base_dir)
        step_dt = raw.get('step_dt', 0.02)
        simulation = SimulationConfig(
            duration=raw.get('simulation_duration', 60.0),
            dt=raw.get('simulation_dt', 0.002),
            control_decimation=int(step_dt / raw.get('simulation_dt', 0.002))
        )
        stiffness = np.array(raw.get('stiffness', []), dtype=np.float32)
        damping = np.array(raw.get('damping', []), dtype=np.float32)
        default_joint_pos = np.array(raw.get('default_joint_pos', []), dtype=np.float32)
        num_joints = len(default_joint_pos)
        actions_cfg = raw.get('actions', {})
        joint_action_cfg = actions_cfg.get('JointPositionAction', {})
        action_scale = joint_action_cfg.get('scale', [0.25] * num_joints)
        action_offset = joint_action_cfg.get('offset', default_joint_pos.tolist())
        control = ControlConfig(
            kps=stiffness if len(stiffness) > 0 else np.full(num_joints, 100.0),
            kds=damping if len(damping) > 0 else np.full(num_joints, 2.0),
            default_joint_pos=default_joint_pos,
            action_scale=np.array(action_scale, dtype=np.float32),
            action_offset=np.array(action_offset, dtype=np.float32),
            joint_ids_map=raw.get('joint_ids_map')
        )
        observations = raw.get('observations', {})
        cmd_cfg = raw.get('commands', {}).get('base_velocity', {}).get('ranges', {})
        cmd_ranges = {
            'lin_vel_x': cmd_cfg.get('lin_vel_x', [-0.5, 1.0]),
            'lin_vel_y': cmd_cfg.get('lin_vel_y', [-0.3, 0.3]),
            'ang_vel_z': cmd_cfg.get('ang_vel_z', [-0.2, 0.2])
        }
        return ExecutorConfig(
            policy_path=str(policy_path),
            xml_path=str(xml_path),
            simulation=simulation,
            control=control,
            observations=observations,
            num_joints=num_joints,
            cmd_init=np.array([0.5, 0.0, 0.0], dtype=np.float32),
            cmd_ranges=cmd_ranges,
            raw_config=raw,
            format='rl_lab'
        )

    def _resolve_path(self, path_str: str, base_dir: Path) -> Path:
        if not path_str:
            return Path('')
        placeholders = {
            '{LEGGED_GYM_ROOT_DIR}': '',
            '{BASE_DIR}': str(base_dir),
        }
        for placeholder, replacement in placeholders.items():
            if placeholder in path_str:
                path_str = path_str.replace(placeholder, replacement)
        path = Path(path_str)
        if not path.is_absolute():
            path = base_dir / path
        return path

def load_config(config_path: str, base_dir: Optional[str] = None) -> ExecutorConfig:
    loader = ConfigLoader(base_dir)
    return loader.load(config_path)
