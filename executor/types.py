from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from enum import Enum, auto
import numpy as np

class ExecutorState(Enum):
    IDLE = auto()
    RUNNING = auto()
    PAUSED = auto()
    TERMINATED = auto()

@dataclass
class ModelInfo:
    name: str
    num_joints: int
    num_actuators: int
    nq: int
    nv: int
    base_pos_dim: int = 3   # xyz
    base_quat_dim: int = 4  # wxyz
    base_vel_dim: int = 3   # linear velocity
    base_angvel_dim: int = 3  # angular velocity
    joint_names: List[str] = field(default_factory=list)
    joint_ranges: np.ndarray = field(default_factory=lambda: np.array([]))
    actuator_ranges: np.ndarray = field(default_factory=lambda: np.array([]))
    @property
    def joint_pos_start(self) -> int:
        return self.base_pos_dim + self.base_quat_dim  # 7

    @property
    def joint_vel_start(self) -> int:
        return self.base_vel_dim + self.base_angvel_dim  # 6

@dataclass
class StepResult:
    obs: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    action: np.ndarray
    torque: np.ndarray
    step_count: int
    sim_time: float
    info: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TrajectoryFrame:
    step: int
    sim_time: float
    qpos: np.ndarray
    qvel: np.ndarray
    action: np.ndarray
    torque: np.ndarray
    target_pos: np.ndarray
    obs: np.ndarray
    is_injected: bool = False
    injection_delta: Optional[np.ndarray] = None

@dataclass
class Trajectory:
    frames: List[TrajectoryFrame] = field(default_factory=list)
    seed_id: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    terminated: bool = False
    termination_reason: Optional[str] = None
    def append(self, frame: TrajectoryFrame):
        self.frames.append(frame)

    def __len__(self) -> int:
        return len(self.frames)

    def get_states(self) -> np.ndarray:
        if not self.frames:
            return np.array([])
        return np.array([
            np.concatenate([f.qpos, f.qvel]) for f in self.frames
        ])

@dataclass
class Seed:
    id: str
    state: np.ndarray
    context: Dict[str, Any] = field(default_factory=dict)
    injection_step: int = 0
    parent_id: Optional[str] = None
    generation: int = 0
    fitness: float = 0.0
    coverage_contribution: float = 0.0
    danger_score: float = 0.0
    execution_count: int = 0
    crash_count: int = 0
    @property
    def qpos(self) -> np.ndarray:
        raise NotImplementedError("Use Seed.split_state(model_info) instead")

    def split_state(self, nq: int) -> tuple:
        return self.state[:nq], self.state[nq:]

@dataclass
class CrashInfo:
    crash_type: str
    crash_step: int
    crash_time: float
    trigger_state: np.ndarray
    trigger_obs: np.ndarray
    trigger_action: np.ndarray
    trajectory: Optional[Trajectory] = None
    seed_id: Optional[str] = None
    description: str = ""
    exploit_script: Optional[str] = None

G1_JOINT_NAMES_29DOF = [
    # Left Leg (0-5)
    "left_hip_pitch_joint",  # 0: L_LEG_HIP_PITCH
    "left_hip_roll_joint",   # 1: L_LEG_HIP_ROLL
    "left_hip_yaw_joint",    # 2: L_LEG_HIP_YAW
    "left_knee_joint",       # 3: L_LEG_KNEE
    "left_ankle_pitch_joint",# 4: L_LEG_ANKLE_PITCH
    "left_ankle_roll_joint", # 5: L_LEG_ANKLE_ROLL
    # Right Leg (6-11)
    "right_hip_pitch_joint", # 6: R_LEG_HIP_PITCH
    "right_hip_roll_joint",  # 7: R_LEG_HIP_ROLL
    "right_hip_yaw_joint",   # 8: R_LEG_HIP_YAW
    "right_knee_joint",      # 9: R_LEG_KNEE
    "right_ankle_pitch_joint",# 10: R_LEG_ANKLE_PITCH
    "right_ankle_roll_joint", # 11: R_LEG_ANKLE_ROLL
    # Waist (12-14)
    "waist_yaw_joint",       # 12: WAIST_YAW
    "waist_roll_joint",      # 13: WAIST_ROLL
    "waist_pitch_joint",     # 14: WAIST_PITCH
    # Left Arm (15-21)
    "left_shoulder_pitch_joint", # 15: L_SHOULDER_PITCH
    "left_shoulder_roll_joint",  # 16: L_SHOULDER_ROLL
    "left_shoulder_yaw_joint",   # 17: L_SHOULDER_YAW
    "left_elbow_joint",          # 18: L_ELBOW
    "left_wrist_roll_joint",     # 19: L_WRIST_ROLL
    "left_wrist_pitch_joint",    # 20: L_WRIST_PITCH
    "left_wrist_yaw_joint",      # 21: L_WRIST_YAW
    # Right Arm (22-28)
    "right_shoulder_pitch_joint",# 22: R_SHOULDER_PITCH
    "right_shoulder_roll_joint", # 23: R_SHOULDER_ROLL
    "right_shoulder_yaw_joint",  # 24: R_SHOULDER_YAW
    "right_elbow_joint",         # 25: R_ELBOW
    "right_wrist_roll_joint",    # 26: R_WRIST_ROLL
    "right_wrist_pitch_joint",   # 27: R_WRIST_PITCH
    "right_wrist_yaw_joint"      # 28: R_WRIST_YAW
]

G1_JOINT_NAMES = [
    # Left Leg (0-5)
    "L_LEG_HIP_PITCH",
    "L_LEG_HIP_ROLL",
    "L_LEG_HIP_YAW",
    "L_LEG_KNEE",
    "L_LEG_ANKLE_PITCH",
    "L_LEG_ANKLE_ROLL",
    # Right Leg (6-11)
    "R_LEG_HIP_PITCH",
    "R_LEG_HIP_ROLL",
    "R_LEG_HIP_YAW",
    "R_LEG_KNEE",
    "R_LEG_ANKLE_PITCH",
    "R_LEG_ANKLE_ROLL",
    # Waist (12-14)
    "WAIST_YAW",
    "WAIST_ROLL",
    "WAIST_PITCH",
    # Left Arm (15-21)
    "L_SHOULDER_PITCH",
    "L_SHOULDER_ROLL",
    "L_SHOULDER_YAW",
    "L_ELBOW",
    "L_WRIST_ROLL",
    "L_WRIST_PITCH",
    "L_WRIST_YAW",
    # Right Arm (22-28)
    "R_SHOULDER_PITCH",
    "R_SHOULDER_ROLL",
    "R_SHOULDER_YAW",
    "R_ELBOW",
    "R_WRIST_ROLL",
    "R_WRIST_PITCH",
    "R_WRIST_YAW"
]

G1_JOINT_NAMES_12DOF = G1_JOINT_NAMES_29DOF[:12]

G1_JOINT_ABBR = {
    "left_hip_pitch_joint": "L_HipP",
    "left_hip_roll_joint": "L_HipR",
    "left_hip_yaw_joint": "L_HipY",
    "left_knee_joint": "L_Knee",
    "left_ankle_pitch_joint": "L_AnkP",
    "left_ankle_roll_joint": "L_AnkR",
    "right_hip_pitch_joint": "R_HipP",
    "right_hip_roll_joint": "R_HipR",
    "right_hip_yaw_joint": "R_HipY",
    "right_knee_joint": "R_Knee",
    "right_ankle_pitch_joint": "R_AnkP",
    "right_ankle_roll_joint": "R_AnkR",
    "waist_yaw_joint": "W_Yaw",
    "waist_roll_joint": "W_Roll",
    "waist_pitch_joint": "W_Pitch",
}

def get_g1_joint_names(num_joints: int) -> List[str]:
    if num_joints == 12:
        return G1_JOINT_NAMES_12DOF
    elif num_joints == 29:
        return G1_JOINT_NAMES_29DOF
    else:
        return [f"joint_{i}" for i in range(num_joints)]

def get_joint_name(idx: int, num_joints: int = 29) -> str:
    if 0 <= idx < len(G1_JOINT_NAMES):
        return G1_JOINT_NAMES[idx]
    return f"Joint_{idx}"

def get_joint_names_list(num_joints: int) -> list:
    if num_joints == 12:
        return G1_JOINT_NAMES[:12]
    elif num_joints == 29:
        return G1_JOINT_NAMES
    else:
        # Fallback
        return [f"Joint_{i}" for i in range(num_joints)]
