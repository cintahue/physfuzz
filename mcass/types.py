"""Manifold-Constrained Adversarial State Search"""
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any, Union
from enum import Enum
import numpy as np
from abc import ABC, abstractmethod

try:
    import torch
    HAS_TORCH = True
    ArrayType = Union[np.ndarray, torch.Tensor]
except ImportError:
    HAS_TORCH = False
    torch = None
    ArrayType = np.ndarray

class DecompositionMethod(Enum):
    SVD = "svd"
    QR = "qr"
    RCEF = "rcef"

@dataclass
class RobotConfig:
    num_joints: int
    joint_limits_lower: ArrayType
    joint_limits_upper: ArrayType
    velocity_limits: Optional[ArrayType] = None
    torque_limits: Optional[ArrayType] = None
    default_pose: Optional[ArrayType] = None
    joint_names: Optional[List[str]] = None
    def __post_init__(self):
        n = self.num_joints
        self.joint_limits_lower = np.asarray(self.joint_limits_lower, dtype=np.float64)
        self.joint_limits_upper = np.asarray(self.joint_limits_upper, dtype=np.float64)
        if self.velocity_limits is None:
            self.velocity_limits = np.full(n, 10.0, dtype=np.float64)
        else:
            self.velocity_limits = np.asarray(self.velocity_limits, dtype=np.float64)
        if self.default_pose is None:
            self.default_pose = (self.joint_limits_lower + self.joint_limits_upper) / 2
        else:
            self.default_pose = np.asarray(self.default_pose, dtype=np.float64)

    @property
    def dof(self) -> int:
        return self.num_joints

    @property
    def state_dim(self) -> int:
        return 2 * self.num_joints

class KinematicsModel(ABC):
    @abstractmethod
    def compute_foot_position(self, q: ArrayType, foot_name: str = 'left') -> ArrayType:
        pass

    @abstractmethod
    def compute_foot_jacobian(self, q: ArrayType, foot_name: str = 'left') -> ArrayType:
        pass

    def compute_joint_position(
        self, q: ArrayType, side: str, joint_kw: str
    ) -> ArrayType:
        """side    : 'left' / 'right'"""
        return self.compute_foot_position(q, side)

    def compute_com_position(self, q: ArrayType) -> ArrayType:
        pl = np.asarray(self.compute_foot_position(q, 'left'),  dtype=np.float64)
        pr = np.asarray(self.compute_foot_position(q, 'right'), dtype=np.float64)
        return (pl + pr) / 2.0

    def compute_base_orientation(self, q: ArrayType) -> ArrayType:
        return np.zeros(2, dtype=np.float64)

    def compute_base_height(self, q: ArrayType) -> float:
        return 0.75

    def get_contact_distances(self, q: ArrayType) -> ArrayType:
        return np.array([], dtype=np.float64)

    def get_contact_jacobian(self, q: ArrayType) -> Optional[ArrayType]:
        """shape (K, n_joints)。"""
        return None

@dataclass
class ManifoldConfig:
    decomposition_method: DecompositionMethod = DecompositionMethod.SVD
    correction_gain: float = 1.0  # K_c in paper, P-controller gain
    correction_max_iters: int = 10
    correction_tolerance: float = 1e-6
    numerical_eps: float = 1e-8

@dataclass
class ObjectiveConfig:
    joint_limit_weight: float = 1.0
    deviation_weight: float = 0.5
    velocity_weight: float = 0.3
    limit_margin: float = 0.1
    velocity_threshold: float = 0.8
    walk_w_height: float = 10.0
    walk_w_asym: float = 7.5
    walk_w_com: float = 5.0
    uncertainty_weight: float = 0.5
    epistemic_fd_eps: float = 5e-3
    epistemic_n_vjp_samples: int = 3
    limit_soft_margin: float = 0.15
    limit_sigmoid_k: float = 12.0
    limit_cap: float = 1.0
    gate_geo_by_limit: bool = True
    gate_strength: float = 0.7
    enable_pose_primitive: bool = True
    primitive_weight: float = 0.8
    squat_knee_center: float = 1.6
    squat_knee_sigma: float = 0.35
    squat_symmetry_weight: float = 0.2
    scale: float = 1.0
    static_mode: bool = False

@dataclass
class MutationConfig:
    step_size: float = 0.01
    num_steps: int = 1
    use_gradient: bool = False
    random_ratio: float = 0.0
    gradient_clip: Optional[float] = None
    respect_limits: bool = True
    use_manifold_projection: bool = False
    line_search: bool = False
    line_search_beta: float = 0.5
    line_search_max_iters: int = 10

@dataclass
class MutationResult:
    mutated_state: ArrayType
    original_state: ArrayType
    delta: ArrayType
    direction: ArrayType
    magnitude: float
    danger_score: float
    original_danger: float
    constraint_violation: float
    on_manifold: bool
    num_steps: int
    success: bool = True

@dataclass
class ConstraintResult:
    residual: ArrayType  # c(s)
    jacobian: ArrayType  # J_c
    violation: float  # ||c||

@dataclass
class ProjectionResult:
    projected_gradient: ArrayType  # g_T = N_c @ N_c^T @ g
    null_space_basis: ArrayType  # N_c
    tangent_component: ArrayType

@dataclass
class CorrectionResult:
    corrected_state: ArrayType
    num_iterations: int
    final_violation: float
    converged: bool

def create_g1_12dof_config() -> RobotConfig:
    return RobotConfig(
        num_joints=12,
        joint_limits_lower=np.array([
            -2.53, -0.52, -2.76, -0.087, -0.87, -0.26,  # left leg
            -2.53, -2.97, -2.76, -0.087, -0.87, -0.26   # right leg
        ]),
        joint_limits_upper=np.array([
            2.88, 2.97, 2.76, 2.88, 0.52, 0.26,
            2.88, 0.52, 2.76, 2.88, 0.52, 0.26
        ]),
        velocity_limits=np.full(12, 10.0),
        default_pose=np.array([
            -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
            -0.1, 0.0, 0.0, 0.3, -0.2, 0.0
        ]),
        joint_names=[
            'left_hip_pitch', 'left_hip_roll', 'left_hip_yaw',
            'left_knee', 'left_ankle_pitch', 'left_ankle_roll',
            'right_hip_pitch', 'right_hip_roll', 'right_hip_yaw',
            'right_knee', 'right_ankle_pitch', 'right_ankle_roll'
        ]
    )

def create_g1_29dof_config() -> RobotConfig:
    return RobotConfig(
        num_joints=29,
        joint_limits_lower=np.array([
            -2.53, -0.52, -2.76, -0.087, -0.87, -0.26,  # left leg (6)
            -2.53, -2.97, -2.76, -0.087, -0.87, -0.26,  # right leg (6)
            -1.57, -1.57, -0.5,                          # torso (3)
            -3.14, -1.57, -2.61, -2.53, -1.57, -0.87, -0.52,  # left arm (7)
            -3.14, -2.09, -2.61, -2.53, -1.57, -0.87, -0.52   # right arm (7)
        ]),
        joint_limits_upper=np.array([
            2.88, 2.97, 2.76, 2.88, 0.52, 0.26,
            2.88, 0.52, 2.76, 2.88, 0.52, 0.26,
            1.57, 1.57, 0.5,
            3.14, 2.09, 2.61, 0.0, 1.57, 0.87, 0.52,
            3.14, 1.57, 2.61, 0.0, 1.57, 0.87, 0.52
        ]),
        velocity_limits=np.full(29, 10.0),
        default_pose=np.array([
            -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
            -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0,
            0.0, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0
        ])
    )

def split_state(state: ArrayType, num_joints: int) -> Tuple[ArrayType, ArrayType]:
    return state[:num_joints], state[num_joints:]

def merge_state(q: ArrayType, q_dot: ArrayType) -> ArrayType:
    if HAS_TORCH and isinstance(q, torch.Tensor):
        return torch.cat([q, q_dot])
    return np.concatenate([q, q_dot])

def clip_state(
    state: ArrayType,
    robot_config: RobotConfig
) -> ArrayType:
    n = robot_config.num_joints
    q, q_dot = split_state(state, n)
    if HAS_TORCH and isinstance(state, torch.Tensor):
        q_clipped = torch.clamp(
            q,
            torch.tensor(robot_config.joint_limits_lower, device=q.device, dtype=q.dtype),
            torch.tensor(robot_config.joint_limits_upper, device=q.device, dtype=q.dtype)
        )
        v_lim = torch.tensor(robot_config.velocity_limits, device=q_dot.device, dtype=q_dot.dtype)
        q_dot_clipped = torch.clamp(q_dot, -v_lim, v_lim)
        return torch.cat([q_clipped, q_dot_clipped])
    else:
        q_clipped = np.clip(q, robot_config.joint_limits_lower, robot_config.joint_limits_upper)
        q_dot_clipped = np.clip(q_dot, -robot_config.velocity_limits, robot_config.velocity_limits)
        return np.concatenate([q_clipped, q_dot_clipped])
