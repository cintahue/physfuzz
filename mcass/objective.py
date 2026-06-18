import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, List, Callable, Tuple, Any, Dict
from physfuzz.utils import get_logger

from .types import (
    RobotConfig,
    ObjectiveConfig,
    KinematicsModel,
    HAS_TORCH,
    ArrayType,
    split_state
)

if HAS_TORCH:
    import torch
    import torch.nn as nn

logger = get_logger("MCASS.Objective")

def _as_numpy(x: ArrayType) -> np.ndarray:
    if HAS_TORCH and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _safe_get(obj: Any, name: str, default: Any) -> Any:
    return getattr(obj, name, default)

def _clip01(x: ArrayType) -> ArrayType:
    if HAS_TORCH and isinstance(x, torch.Tensor):
        return torch.clamp(x, 0.0, 1.0)
    return np.clip(x, 0.0, 1.0)

class ObjectiveInterface(ABC):
    @abstractmethod
    def compute(self, state: ArrayType) -> float:
        pass

    @abstractmethod
    def gradient(self, state: ArrayType) -> ArrayType:
        pass

    def compute_with_gradient(
        self,
        state: ArrayType
    ) -> Tuple[float, ArrayType]:
        # return self.compute(state), self.gradient(state)
        pass

    def _default_compute_with_gradient(self, state: ArrayType) -> Tuple[float, ArrayType]:
        """Helper for default implementation"""
        return self.compute(state), self.gradient(state)

class GeometricDangerObjective(ObjectiveInterface):
    def __init__(self, robot_config: RobotConfig, config: Optional[ObjectiveConfig] = None):
        self.robot_config = robot_config
        self.config = config or ObjectiveConfig()
        self._n = robot_config.num_joints
        self._joint_weights: Optional[np.ndarray] = None
        self._joint_weights_torch: Optional['torch.Tensor'] = None

    def set_joint_weights(self, weights: np.ndarray):
        if len(weights) != self._n:
            raise ValueError(f"Weights dimension mismatch: {len(weights)} != {self._n}")
        self._joint_weights = weights.astype(np.float32)
        self._joint_weights_torch = None

    def _get_weights_torch(self, device):
        if self._joint_weights is None:
            return 1.0
        if self._joint_weights_torch is None or self._joint_weights_torch.device != device:
            self._joint_weights_torch = torch.from_numpy(self._joint_weights).to(device)
        return self._joint_weights_torch

    def _limit_risk_numpy(self, q: np.ndarray) -> np.ndarray:
        cfg = self.robot_config
        obj_cfg = self.config
        q_min = np.asarray(cfg.joint_limits_lower, dtype=np.float64)
        q_max = np.asarray(cfg.joint_limits_upper, dtype=np.float64)
        q_rng = np.maximum(q_max - q_min, 1e-9)
        d_low = (q - q_min) / q_rng
        d_up = (q_max - q) / q_rng
        d = np.minimum(d_low, d_up)
        m = float(_safe_get(obj_cfg, "limit_soft_margin", 0.15))
        k = float(_safe_get(obj_cfg, "limit_sigmoid_k", 12.0))
        cap = float(_safe_get(obj_cfg, "limit_cap", 1.0))
        risk = 1.0 / (1.0 + np.exp(-k * (m - d)))
        risk = np.clip(risk, 0.0, cap)
        return risk.astype(np.float64)

    def _limit_risk_torch(self, q: "torch.Tensor") -> "torch.Tensor":
        cfg = self.robot_config
        obj_cfg = self.config
        device = q.device
        q_min = torch.tensor(cfg.joint_limits_lower, device=device, dtype=q.dtype)
        q_max = torch.tensor(cfg.joint_limits_upper, device=device, dtype=q.dtype)
        q_rng = torch.clamp(q_max - q_min, min=1e-9)
        d_low = (q - q_min) / q_rng
        d_up = (q_max - q) / q_rng
        d = torch.minimum(d_low, d_up)
        m = torch.tensor(float(_safe_get(obj_cfg, "limit_soft_margin", 0.15)), device=device, dtype=q.dtype)
        k = torch.tensor(float(_safe_get(obj_cfg, "limit_sigmoid_k", 12.0)), device=device, dtype=q.dtype)
        cap = float(_safe_get(obj_cfg, "limit_cap", 1.0))
        risk = torch.sigmoid(k * (m - d))
        risk = torch.clamp(risk, 0.0, cap)
        return risk

    def max_limit_risk(self, state: ArrayType) -> float:
        q, _ = split_state(state, self._n)
        if HAS_TORCH and isinstance(state, torch.Tensor):
            risk = self._limit_risk_torch(q)
            return float(torch.max(risk).detach().cpu().item())
        q_np = _as_numpy(q)
        risk = self._limit_risk_numpy(q_np)
        return float(np.max(risk))

    def _compute_terms_torch(self, state: 'torch.Tensor') -> Tuple['torch.Tensor', Dict[str, 'torch.Tensor']]:
        q, q_dot = split_state(state, self._n)
        cfg = self.robot_config
        obj_cfg = self.config
        device = state.device
        w = self._get_weights_torch(device)
        q_min = torch.tensor(cfg.joint_limits_lower, device=device, dtype=q.dtype)
        q_max = torch.tensor(cfg.joint_limits_upper, device=device, dtype=q.dtype)
        eps = 1e-6
        d_lower = (q - q_min).clamp(min=eps)
        d_upper = (q_max - q).clamp(min=eps)
        min_dist = torch.minimum(d_lower, d_upper)
        use_log_barrier = bool(getattr(obj_cfg, 'use_log_barrier', False))
        if use_log_barrier:
            limit_raw = -torch.log(d_lower) - torch.log(d_upper)
            term_limit = float(getattr(obj_cfg, 'joint_limit_weight', 1.0)) * (limit_raw * w).sum()
        else:
            margin = float(getattr(obj_cfg, 'limit_margin', 0.1))
            beta = float(getattr(obj_cfg, 'limit_beta', 0.02))
            # risk in [0,1], close to 1 when min_dist << margin
            risk = torch.sigmoid((margin - min_dist) / (beta + eps))
            term_limit = float(getattr(obj_cfg, 'joint_limit_weight', 1.0)) * (risk * w).sum()
            barrier_w = float(getattr(obj_cfg, 'barrier_weight', 0.05))
            if barrier_w > 0:
                barrier = -torch.log(min_dist + eps)
                term_limit = term_limit + barrier_w * (barrier * w).sum()
        def_pose = torch.tensor(cfg.default_pose, device=device, dtype=q.dtype)
        dev_per_joint = (q - def_pose) ** 2
        term_dev = float(getattr(obj_cfg, 'deviation_weight', 0.5)) * (dev_per_joint * w).sum()
        if getattr(obj_cfg, 'static_mode', False):
            term_vel = torch.tensor(0.0, device=device, dtype=q.dtype)
        else:
            vel_sq = q_dot ** 2
            vel_energy = torch.sqrt((vel_sq * w).sum() + 1e-8)
            term_vel = float(getattr(obj_cfg, 'velocity_weight', 0.3)) * vel_energy
        total = term_limit + term_dev + term_vel
        terms = {
            "geo_limit": term_limit,
            "geo_dev":   term_dev,
            "geo_vel":   term_vel,
            "geo_rand":  torch.tensor(0.0, device=device),  # removed, API compat
            "geo_total": total,
        }
        return total, terms

    def _compute_terms_numpy(self, state: np.ndarray) -> Tuple[float, Dict[str, float]]:
        q, q_dot = split_state(state, self._n)
        cfg = self.robot_config
        obj_cfg = self.config
        w = self._joint_weights if self._joint_weights is not None else 1.0
        # joint-limit risk
        eps = 1e-6
        d_lower = np.clip(q - cfg.joint_limits_lower, eps, None)
        d_upper = np.clip(cfg.joint_limits_upper - q, eps, None)
        min_dist = np.minimum(d_lower, d_upper)
        use_log_barrier = bool(getattr(obj_cfg, 'use_log_barrier', False))
        if use_log_barrier:
            limit_raw = -np.log(d_lower) - np.log(d_upper)
            term_limit = float(getattr(obj_cfg, 'joint_limit_weight', 1.0)) * np.sum(limit_raw * w)
        else:
            margin = float(getattr(obj_cfg, 'limit_margin', 0.1))
            beta = float(getattr(obj_cfg, 'limit_beta', 0.02))
            risk = 1.0 / (1.0 + np.exp(-(margin - min_dist) / (beta + eps)))
            term_limit = float(getattr(obj_cfg, 'joint_limit_weight', 1.0)) * np.sum(risk * w)
            barrier_w = float(getattr(obj_cfg, 'barrier_weight', 0.05))
            if barrier_w > 0:
                barrier = -np.log(min_dist + eps)
                term_limit = term_limit + barrier_w * np.sum(barrier * w)
        # deviation
        dev_per_joint = (q - cfg.default_pose) ** 2
        term_dev = float(getattr(obj_cfg, 'deviation_weight', 0.5)) * np.sum(dev_per_joint * w)
        # velocity
        if getattr(obj_cfg, 'static_mode', False):
            term_vel = 0.0
        else:
            vel_energy = np.sqrt(np.sum((q_dot ** 2) * w) + 1e-8)
            term_vel = float(getattr(obj_cfg, 'velocity_weight', 0.3)) * vel_energy
        total = term_limit + term_dev + term_vel
        terms = {
            "geo_limit": float(term_limit),
            "geo_dev":   float(term_dev),
            "geo_vel":   float(term_vel),
            "geo_rand":  0.0,   # removed, API compat
            "geo_total": float(total),
        }
        return float(total), terms

    def compute_terms(self, state: ArrayType) -> Tuple[float, Dict[str, float]]:
        if HAS_TORCH and isinstance(state, torch.Tensor):
            with torch.no_grad():
                total, terms = self._compute_terms_torch(state)
            return float(total.item()), {k: float(v.item()) for k, v in terms.items()}
        if HAS_TORCH:
            try:
                state_t = torch.as_tensor(state, dtype=torch.float32)
                with torch.no_grad():
                    total, terms = self._compute_terms_torch(state_t)
                return float(total.item()), {k: float(v.item()) for k, v in terms.items()}
            except Exception:
                pass
        total, terms = self._compute_terms_numpy(state)
        return float(total), {k: float(v) for k, v in terms.items()}

    def compute(self, state: ArrayType) -> float:
        if HAS_TORCH and isinstance(state, torch.Tensor):
            # return self._compute_torch(state).item()
            total, _ = self._compute_terms_torch(state)
            return float(total.item())
        if HAS_TORCH:
            try:
                state_t = torch.as_tensor(state, dtype=torch.float32)
                # return self._compute_torch(state_t).item()
                total, _ = self._compute_terms_torch(state_t)
                return float(total.item())
            except Exception:
                pass
        # return self._compute_numpy(state)
        total, _ = self._compute_terms_numpy(state)
        return float(total)

    def gradient(self, state: ArrayType) -> ArrayType:
        if HAS_TORCH and isinstance(state, torch.Tensor):
            state_grad = state.clone().requires_grad_(True)
            # danger = self._compute_torch(state_grad)
            # danger.backward()
            total, _ = self._compute_terms_torch(state_grad)
            total.backward()
            return state_grad.grad.detach()
        else:
            # NumPy Numerical Gradient
            return self._numerical_gradient(state)

    def compute_with_gradient(self, state: ArrayType) -> Tuple[float, ArrayType]:
        if HAS_TORCH and isinstance(state, torch.Tensor):
            state_grad = state.clone().requires_grad_(True)
            # danger = self._compute_torch(state_grad)
            # danger.backward()
            total, _ = self._compute_terms_torch(state_grad)
            total.backward()
            # return danger.item(), state_grad.grad.detach()
            return float(total.item()), state_grad.grad.detach()
        # return self._default_compute_with_gradient(state)
        val = self.compute(state)
        grad = self.gradient(state)
        return val, grad

    def _numerical_gradient(self, state: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        grad = np.zeros_like(state, dtype=np.float64)
        # base = self.compute(state)
        for i in range(len(state)):
            state_p = state.copy()
            state_m = state.copy()
            state_p[i] += eps
            state_m[i] -= eps
            val_p = self.compute(state_p)
            val_m = self.compute(state_m)
            grad[i] = (val_p - val_m) / (2 * eps)
        return grad

class RandomDirectionObjective(ObjectiveInterface):
    def __init__(self, state_dim: int, seed: Optional[int] = None):
        self.state_dim = state_dim
        self.rng = np.random.default_rng(seed)
        self._cached_direction: Optional[np.ndarray] = None

    def compute(self, state: ArrayType) -> float:
        return 0.0

    def gradient(self, state: ArrayType) -> ArrayType:
        direction = self.rng.standard_normal(self.state_dim)
        direction = direction / np.linalg.norm(direction)
        self._cached_direction = direction
        if HAS_TORCH and isinstance(state, torch.Tensor):
            return torch.tensor(direction, device=state.device, dtype=state.dtype)
        return direction

    def resample(self):
        self._cached_direction = None

class CompositeObjective(ObjectiveInterface):
    def __init__(self, objectives: List[Tuple[ObjectiveInterface, float]]):
        """
        Args:
            objectives: [(obj, weight), ...]
        """
        self.objectives = objectives

    def compute(self, state: ArrayType) -> float:
        total = 0.0
        for obj, weight in self.objectives:
            total += weight * obj.compute(state)
        return total

    def gradient(self, state: ArrayType) -> ArrayType:
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        if is_torch:
            total_grad = torch.zeros_like(state)
        else:
            total_grad = np.zeros_like(state)
        for obj, weight in self.objectives:
            total_grad = total_grad + weight * obj.gradient(state)
        return total_grad

class WalkingDangerObjective(ObjectiveInterface):
    """
    ─────────────────────────────────────────────────────────────────
         danger_h = max(0, h_ref - h_base) / h_ref
         danger_asym = |d_left_z - d_right_z| / (d_mean_z + ε)
         danger_com = ||com_xy - mid_xy||₂ / support_radius
    """
    def __init__(
        self,
        robot_config: RobotConfig,
        kinematics: Optional[KinematicsModel],
        config: Optional[ObjectiveConfig] = None
    ):
        self.robot_config = robot_config
        self.kinematics   = kinematics
        self.config       = config or ObjectiveConfig()
        self._n           = robot_config.num_joints
        self._w_height = float(getattr(self.config, "walk_w_height", 10.0))
        self._w_asym   = float(getattr(self.config, "walk_w_asym",   7.5 ))
        self._w_com    = float(getattr(self.config, "walk_w_com",    5.0 ))
        self._h_ref    = float(getattr(self.config, "walk_base_height_ref", 0.78))
        self._support_r = float(getattr(self.config, "walk_support_radius", 0.15))
        if self.kinematics is None:
            logger.warning("[Walk] Initialized with Kinematics=None! This objective will be inactive.")

    def _foot_pos(self, q: np.ndarray, side: str) -> np.ndarray:
        try:
            return np.asarray(self.kinematics.compute_foot_position(q, side), dtype=np.float64)
        except Exception:
            return np.zeros(3)

    def _base_height(self, q: np.ndarray, p_left: np.ndarray, p_right: np.ndarray) -> float:
        if hasattr(self.kinematics, 'compute_base_height'):
            try:
                return float(self.kinematics.compute_base_height(q))
            except Exception:
                pass
        foot_z_mean = 0.5 * (p_left[2] + p_right[2])
        return float(self._h_ref - foot_z_mean)

    def _com_xy(self, q: np.ndarray, p_left: np.ndarray, p_right: np.ndarray) -> np.ndarray:
        if hasattr(self.kinematics, 'compute_com_position'):
            try:
                com = np.asarray(self.kinematics.compute_com_position(q), dtype=np.float64)
                return com[:2]
            except Exception:
                pass
        return 0.5 * (p_left[:2] + p_right[:2])

    def _danger_np(self, q: np.ndarray) -> float:
        if self.kinematics is None:
            return 0.0
        p_left  = self._foot_pos(q, 'left')
        p_right = self._foot_pos(q, 'right')
        h_base = self._base_height(q, p_left, p_right)
        h_drop = max(0.0, self._h_ref - h_base)
        danger_h = self._w_height * (h_drop / (self._h_ref + 1e-6))
        dz_left  = float(p_left[2])
        dz_right = float(p_right[2])
        dz_mean  = 0.5 * (abs(dz_left) + abs(dz_right)) + 1e-4
        danger_asym = self._w_asym * (abs(dz_left - dz_right) / dz_mean)
        foot_xy_dist = float(np.linalg.norm(p_left[:2] - p_right[:2]))
        min_stride = float(getattr(self.config, "walk_min_stride", 0.10))
        if foot_xy_dist < min_stride:
            danger_asym += self._w_asym * (1.0 - foot_xy_dist / min_stride)
        com_xy = self._com_xy(q, p_left, p_right)
        mid_xy = 0.5 * (p_left[:2] + p_right[:2])
        com_offset = float(np.linalg.norm(com_xy - mid_xy))
        danger_com = self._w_com * (com_offset / (self._support_r + 1e-6))
        total = danger_h + danger_asym + danger_com
        if np.random.rand() < 0.001:
            logger.debug(
                f"[Walk] h={h_base:.3f}(drop={h_drop:.3f}) "
                f"asym={abs(dz_left-dz_right):.3f} "
                f"com_off={com_offset:.3f} "
                f"total={total:.3f}"
            )
        return float(total)

    def compute(self, state: ArrayType) -> float:
        if self.kinematics is None:
            return 0.0
        q, _ = split_state(state, self._n)
        try:
            return self._danger_np(_as_numpy(q))
        except Exception:
            return 0.0

    def gradient(self, state: ArrayType) -> ArrayType:
        if self.kinematics is None:
            return np.zeros_like(_as_numpy(state))
        state_np = _as_numpy(state)
        grad = np.zeros_like(state_np, dtype=np.float64)
        eps_fd = 1e-4
        for i in range(self._n):
            sp = state_np.copy(); sm = state_np.copy()
            sp[i] += eps_fd;     sm[i] -= eps_fd
            try:
                vp = self._danger_np(sp[:self._n])
                vm = self._danger_np(sm[:self._n])
                grad[i] = (vp - vm) / (2.0 * eps_fd)
            except Exception:
                pass
        if HAS_TORCH and isinstance(state, torch.Tensor):
            return torch.tensor(grad, device=state.device, dtype=state.dtype)
        return grad.astype(state_np.dtype)

    def compute_with_gradient(self, state: ArrayType) -> Tuple[float, ArrayType]:
        return self.compute(state), self.gradient(state)

    def _compute_torch(self, state: 'torch.Tensor') -> 'torch.Tensor':
        val = self.compute(state)
        return torch.tensor(val, device=state.device, dtype=state.dtype)

class EpistemicDangerObjective(ObjectiveInterface):
    """
    ─────────────────────────────────────────────────────────────────
        gradient()[i] = ||[π(x + ε·eᵢ) - π(x - ε·eᵢ)] / 2ε||₂
    """
    def __init__(self, policy: Any, fd_eps: float = 5e-3, n_vjp_samples: int = 3):
        self.policy = policy
        self.fd_eps = fd_eps
        self.n_vjp_samples = n_vjp_samples
        self._has_warned = False
        self._scale = 1.0
        if self.policy is None:
            logger.warning("[Epi] Initialized with Policy=None! This objective will be inactive.")
        self._flatten_rnn_parameters()

    def _flatten_rnn_parameters(self):
        if not HAS_TORCH or self.policy is None:
            return
        if isinstance(self.policy, torch.nn.Module):
            for module in self.policy.modules():
                if isinstance(module, (torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN)):
                    try:
                        module.flatten_parameters()
                    except Exception:
                        pass
        elif hasattr(self.policy, 'flatten_parameters'):
            try:
                self.policy.flatten_parameters()
            except Exception:
                pass

    def _get_policy_device(self):
        if hasattr(self.policy, 'device'):
            return self.policy.device
        try:
            return next(self.policy.parameters()).device
        except Exception:
            return 'cpu'

    def _to_input(self, state: 'torch.Tensor') -> 'torch.Tensor':
        device = self._get_policy_device()
        x = state.detach().to(device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return x

    def _policy_forward(self, x_in: 'torch.Tensor') -> Optional['torch.Tensor']:
        try:
            with torch.no_grad():
                out = self.policy(x_in)
            return out.squeeze(0)
        except Exception as e:
            if not self._has_warned:
                logger.warning(f"[Epi] policy forward failed: {e}")
                self._has_warned = True
            return None

    def _fd_vjp_norm_fixed_v(self, x_in: 'torch.Tensor', v: 'torch.Tensor') -> float:
        eps = self.fd_eps
        out_p = self._policy_forward(x_in + eps * v)
        out_m = self._policy_forward(x_in - eps * v)
        if out_p is None or out_m is None:
            return 0.0
        return float(((out_p - out_m) / (2.0 * eps)).norm().item())

    def _per_joint_sensitivity(self, x_in: 'torch.Tensor', n_joints: int) -> np.ndarray:
        state_dim = x_in.shape[-1]
        eps = self.fd_eps
        grad = np.zeros(state_dim, dtype=np.float64)
        for i in range(n_joints):
            e = torch.zeros_like(x_in)  # shape [1, state_dim]
            e[0, i] = eps
            out_p = self._policy_forward(x_in + e)
            out_m = self._policy_forward(x_in - e)
            if out_p is None or out_m is None:
                continue
            jvp = (out_p - out_m) / (2.0 * eps)
            grad[i] = float(jvp.norm().item())
        return grad

    def compute(self, state: ArrayType) -> float:
        if self.policy is None or not HAS_TORCH:
            return 0.0
        x_in = self._to_input(
            state if isinstance(state, torch.Tensor)
            else torch.as_tensor(state, dtype=torch.float32)
        )
        norms = []
        for _ in range(self.n_vjp_samples):
            v = torch.randn_like(x_in)
            v = v / (v.norm() + 1e-8)
            norms.append(self._fd_vjp_norm_fixed_v(x_in, v))
        return float(np.mean(norms) * self._scale) if norms else 0.0

    def gradient(self, state: ArrayType) -> ArrayType:
        self._flatten_rnn_parameters()
        if self.policy is None or not HAS_TORCH:
            return np.zeros_like(_as_numpy(state))
        return_torch = isinstance(state, torch.Tensor)
        x_in = self._to_input(
            state if return_torch
            else torch.as_tensor(state, dtype=torch.float32)
        )
        state_dim = x_in.shape[-1]
        n_joints = state_dim // 2
        grad_np = self._per_joint_sensitivity(x_in, n_joints)
        if return_torch:
            return torch.tensor(grad_np, device=state.device, dtype=state.dtype)
        return grad_np.astype(np.float32)

    def compute_with_gradient(self, state: ArrayType) -> Tuple[float, ArrayType]:
        return self.compute(state), self.gradient(state)

    def _compute_sensitivity(self, x: 'torch.Tensor') -> 'torch.Tensor':
        val = self.compute(x)
        return torch.tensor(val, device=x.device)

    def _fd_vjp_norm(self, x_in: 'torch.Tensor', eps: float = 1e-3) -> float:
        v = torch.randn_like(x_in)
        v = v / (v.norm() + 1e-8)
        return self._fd_vjp_norm_fixed_v(x_in, v)

class CustomObjective(ObjectiveInterface):
    def __init__(
        self,
        compute_fn: Callable[[ArrayType], float],
        gradient_fn: Optional[Callable[[ArrayType], ArrayType]] = None,
        use_numerical_gradient: bool = True,
        eps: float = 1e-5
    ):
        self._compute = compute_fn
        self._gradient = gradient_fn
        self.use_numerical = use_numerical_gradient
        self.eps = eps

    def compute(self, state: ArrayType) -> float:
        return self._compute(state)

    def gradient(self, state: ArrayType) -> ArrayType:
        if self._gradient is not None:
            return self._gradient(state)
        if self.use_numerical:
            return self._numerical_gradient(state)
        raise ValueError("No gradient function provided")

    def _numerical_gradient(self, state: ArrayType) -> ArrayType:
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        if is_torch:
            state_np = state.detach().cpu().numpy()
        else:
            state_np = np.asarray(state)
        grad = np.zeros_like(state_np)
        for i in range(len(state_np)):
            state_plus = state_np.copy()
            state_minus = state_np.copy()
            state_plus[i] += self.eps
            state_minus[i] -= self.eps
            grad[i] = (self._compute(state_plus) - self._compute(state_minus)) / (2 * self.eps)
        if is_torch:
            return torch.tensor(grad, device=state.device, dtype=state.dtype)
        return grad

class PosePrimitiveObjective(ObjectiveInterface):
    def __init__(self, robot_config: RobotConfig, config: Optional[ObjectiveConfig] = None, mode: str = "squat"):
        self.robot_config = robot_config
        self.config = config or ObjectiveConfig()
        self.mode = mode
        self._n = robot_config.num_joints
        self._triplets = self._find_leg_triplets(robot_config)
        self._targets = self._build_targets(robot_config)

    @staticmethod
    def _contains_all(name: str, tokens: List[str]) -> bool:
        s = name.lower()
        return all(t in s for t in tokens)

    def _find_leg_triplets(self, robot_config: RobotConfig) -> Dict[str, Tuple[int, int, int]]:
        names = robot_config.joint_names or []
        n = robot_config.num_joints
        # ---------- 1) name-based matching ----------
        def find_idx(side_tokens: List[str], joint_tokens: List[str], exclude: Optional[List[str]] = None) -> Optional[int]:
            exclude = exclude or []
            for i, nm in enumerate(names[:n]):
                low = nm.lower()
                if any(ex in low for ex in exclude):
                    continue
                if all(t in low for t in side_tokens) and all(t in low for t in joint_tokens):
                    return i
            return None
        if names:
            hip_l = find_idx(["left"], ["hip", "pitch"], exclude=["roll", "yaw"]) or find_idx(["l"], ["hip", "pitch"])
            hip_r = find_idx(["right"], ["hip", "pitch"], exclude=["roll", "yaw"]) or find_idx(["r"], ["hip", "pitch"])
            knee_l = find_idx(["left"], ["knee"]) or find_idx(["l"], ["knee"])
            knee_r = find_idx(["right"], ["knee"]) or find_idx(["r"], ["knee"])
            ank_l = find_idx(["left"], ["ankle", "pitch"], exclude=["roll", "yaw"]) or find_idx(["l"], ["ankle", "pitch"])
            ank_r = find_idx(["right"], ["ankle", "pitch"], exclude=["roll", "yaw"]) or find_idx(["r"], ["ankle", "pitch"])
            if hip_l is not None and knee_l is not None and ank_l is not None and                hip_r is not None and knee_r is not None and ank_r is not None:
                return {"left": (hip_l, knee_l, ank_l), "right": (hip_r, knee_r, ank_r)}
        # ---------- 2) heuristic fallback (G1 12-DoF legs) ----------
        if n == 12:
            # (hip_pitch, knee, ankle_pitch)
            return {"left": (0, 3, 4), "right": (6, 9, 10)}
        logger.warning("[Primitive] Cannot infer leg joint triplets; primitive objective will be inactive.")
        return {}

    def _choose_far_limit(self, idx: int) -> float:
        q0 = float(self.robot_config.default_pose[idx]) if self.robot_config.default_pose is not None else 0.0
        lo = float(self.robot_config.joint_limits_lower[idx])
        hi = float(self.robot_config.joint_limits_upper[idx])
        if abs(q0 - lo) > abs(hi - q0):
            return lo
        return hi

    def _build_targets(self, robot_config: RobotConfig) -> Dict[str, Dict[str, Tuple[float, float]]]:
        """targets[side][joint_name] = (q0, q_target)"""
        targets: Dict[str, Dict[str, Tuple[float, float]]] = {}
        if not self._triplets:
            return targets
        depth_knee = float(getattr(self.config, "squat_depth_knee", 0.75))
        depth_hip  = float(getattr(self.config, "squat_depth_hip",  0.55))
        depth_ank  = float(getattr(self.config, "squat_depth_ankle",0.45))
        for side, (hip_i, knee_i, ank_i) in self._triplets.items():
            q0_vec = robot_config.default_pose if robot_config.default_pose is not None else np.zeros(robot_config.num_joints, dtype=np.float32)
            q0_hip = float(q0_vec[hip_i]); q0_knee = float(q0_vec[knee_i]); q0_ank = float(q0_vec[ank_i])
            hip_far  = self._choose_far_limit(hip_i)
            knee_far = self._choose_far_limit(knee_i)
            ank_far  = self._choose_far_limit(ank_i)
            qT_hip  = q0_hip  + depth_hip  * (hip_far  - q0_hip)
            qT_knee = q0_knee + depth_knee * (knee_far - q0_knee)
            qT_ank  = q0_ank  + depth_ank  * (ank_far  - q0_ank)
            targets[side] = {
                "hip":  (q0_hip,  qT_hip),
                "knee": (q0_knee, qT_knee),
                "ankle":(q0_ank,  qT_ank),
            }
        return targets

    @staticmethod
    def _progress_torch(q: 'torch.Tensor', q0: float, qT: float) -> 'torch.Tensor':
        eps = 1e-6
        dir_sign = 1.0 if (qT - q0) >= 0 else -1.0
        denom = abs(qT - q0) + eps
        prog = ((q - q0) * dir_sign) / denom
        return torch.clamp(prog, 0.0, 1.0)

    @staticmethod
    def _progress_numpy(q: float, q0: float, qT: float) -> float:
        eps = 1e-6
        dir_sign = 1.0 if (qT - q0) >= 0 else -1.0
        denom = abs(qT - q0) + eps
        prog = ((q - q0) * dir_sign) / denom
        return float(np.clip(prog, 0.0, 1.0))
    # Public APIs

    def compute(self, state: ArrayType) -> float:
        if not self._triplets or not self._targets:
            return 0.0
        if self.mode != "squat":
            return 0.0
        if HAS_TORCH and isinstance(state, torch.Tensor):
            total, _ = self._compute_terms_torch(state)
            return float(total.item())
        if HAS_TORCH:
            try:
                state_t = torch.as_tensor(state, dtype=torch.float32)
                total, _ = self._compute_terms_torch(state_t)
                return float(total.item())
            except Exception:
                pass
        total, _ = self._compute_terms_numpy(state)
        return float(total)

    def compute_terms(self, state: ArrayType) -> Tuple[float, Dict[str, float]]:
        if not self._triplets or not self._targets or self.mode != "squat":
            return 0.0, {"prim_total": 0.0}
        if HAS_TORCH and isinstance(state, torch.Tensor):
            with torch.no_grad():
                total, terms = self._compute_terms_torch(state)
            return float(total.item()), {k: float(v.item()) for k, v in terms.items()}
        if HAS_TORCH:
            try:
                state_t = torch.as_tensor(state, dtype=torch.float32)
                with torch.no_grad():
                    total, terms = self._compute_terms_torch(state_t)
                return float(total.item()), {k: float(v.item()) for k, v in terms.items()}
            except Exception:
                pass
        total, terms = self._compute_terms_numpy(state)
        return float(total), {k: float(v) for k, v in terms.items()}

    def gradient(self, state: ArrayType) -> ArrayType:
        if not self._triplets or not self._targets or self.mode != "squat":
            return np.zeros_like(state) if not (HAS_TORCH and isinstance(state, torch.Tensor)) else torch.zeros_like(state)
        if HAS_TORCH and isinstance(state, torch.Tensor):
            state_grad = state.clone().requires_grad_(True)
            total, _ = self._compute_terms_torch(state_grad)
            total.backward()
            return state_grad.grad.detach()
        if HAS_TORCH:
            try:
                state_grad = torch.as_tensor(state, dtype=torch.float32).requires_grad_(True)
                total, _ = self._compute_terms_torch(state_grad)
                total.backward()
                return state_grad.grad.detach().cpu().numpy()
            except Exception:
                pass
        return self._numerical_gradient(state)

    def compute_with_gradient(self, state: ArrayType) -> Tuple[float, ArrayType]:
        return self.compute(state), self.gradient(state)
    # Internal implementations

    def _compute_terms_torch(self, state: 'torch.Tensor') -> Tuple['torch.Tensor', Dict[str, 'torch.Tensor']]:
        q, _ = split_state(state, self._n)
        device = state.device
        dtype = q.dtype
        w_knee = float(getattr(self.config, "squat_w_knee", 1.0))
        w_hip  = float(getattr(self.config, "squat_w_hip",  0.7))
        w_ank  = float(getattr(self.config, "squat_w_ankle",0.4))
        w_cpl  = float(getattr(self.config, "squat_coupling_weight", 0.15))
        cpl_sigma = float(getattr(self.config, "squat_coupling_sigma", 0.25))
        w_asym = float(getattr(self.config, "squat_asym_weight", 0.0))
        leg_scores = {}
        leg_prog = {}
        for side, (hip_i, knee_i, ank_i) in self._triplets.items():
            (q0_hip, qT_hip) = self._targets[side]["hip"]
            (q0_knee, qT_knee) = self._targets[side]["knee"]
            (q0_ank, qT_ank) = self._targets[side]["ankle"]
            p_hip  = self._progress_torch(q[hip_i],  q0_hip,  qT_hip)
            p_knee = self._progress_torch(q[knee_i], q0_knee, qT_knee)
            p_ank  = self._progress_torch(q[ank_i],  q0_ank,  qT_ank)
            base = w_knee * p_knee + w_hip * p_hip + w_ank * p_ank
            alpha = float(getattr(self.config, "squat_alpha", 1.0))
            err = p_knee - alpha * p_hip
            cpl = torch.exp(-0.5 * (err / (cpl_sigma + 1e-6)) ** 2)
            score = base + w_cpl * cpl
            leg_scores[side] = score
            leg_prog[side] = (p_hip, p_knee, p_ank, cpl)
        if "left" in leg_scores and "right" in leg_scores:
            mean_score = 0.5 * (leg_scores["left"] + leg_scores["right"])
            asym_score = torch.abs(leg_scores["left"] - leg_scores["right"])
        else:
            any_side = next(iter(leg_scores.keys()))
            mean_score = leg_scores[any_side]
            asym_score = torch.tensor(0.0, device=device, dtype=dtype)
        total = mean_score + w_asym * asym_score
        # terms for logging
        terms: Dict[str, 'torch.Tensor'] = {
            "prim_total": total,
        }
        if "left" in leg_scores:
            terms["prim_left"] = leg_scores["left"]
            ph, pk, pa, pc = leg_prog["left"]
            terms["prim_left_p_hip"] = ph
            terms["prim_left_p_knee"] = pk
            terms["prim_left_p_ankle"] = pa
            terms["prim_left_cpl"] = pc
        if "right" in leg_scores:
            terms["prim_right"] = leg_scores["right"]
            ph, pk, pa, pc = leg_prog["right"]
            terms["prim_right_p_hip"] = ph
            terms["prim_right_p_knee"] = pk
            terms["prim_right_p_ankle"] = pa
            terms["prim_right_cpl"] = pc
        terms["prim_asym"] = asym_score
        return total, terms

    def _compute_terms_numpy(self, state: np.ndarray) -> Tuple[float, Dict[str, float]]:
        q, _ = split_state(state, self._n)
        w_knee = float(getattr(self.config, "squat_w_knee", 1.0))
        w_hip  = float(getattr(self.config, "squat_w_hip",  0.7))
        w_ank  = float(getattr(self.config, "squat_w_ankle",0.4))
        w_cpl  = float(getattr(self.config, "squat_coupling_weight", 0.15))
        cpl_sigma = float(getattr(self.config, "squat_coupling_sigma", 0.25))
        w_asym = float(getattr(self.config, "squat_asym_weight", 0.0))
        alpha = float(getattr(self.config, "squat_alpha", 1.0))
        leg_scores: Dict[str, float] = {}
        leg_terms: Dict[str, Tuple[float, float, float, float]] = {}
        for side, (hip_i, knee_i, ank_i) in self._triplets.items():
            (q0_hip, qT_hip) = self._targets[side]["hip"]
            (q0_knee, qT_knee) = self._targets[side]["knee"]
            (q0_ank, qT_ank) = self._targets[side]["ankle"]
            p_hip  = self._progress_numpy(float(q[hip_i]),  q0_hip,  qT_hip)
            p_knee = self._progress_numpy(float(q[knee_i]), q0_knee, qT_knee)
            p_ank  = self._progress_numpy(float(q[ank_i]),  q0_ank,  qT_ank)
            base = w_knee * p_knee + w_hip * p_hip + w_ank * p_ank
            err = p_knee - alpha * p_hip
            cpl = math.exp(-0.5 * (err / (cpl_sigma + 1e-6)) ** 2)
            score = base + w_cpl * cpl
            leg_scores[side] = score
            leg_terms[side] = (p_hip, p_knee, p_ank, cpl)
        if "left" in leg_scores and "right" in leg_scores:
            mean_score = 0.5 * (leg_scores["left"] + leg_scores["right"])
            asym_score = abs(leg_scores["left"] - leg_scores["right"])
        else:
            any_side = next(iter(leg_scores.keys()))
            mean_score = leg_scores[any_side]
            asym_score = 0.0
        total = mean_score + w_asym * asym_score
        terms: Dict[str, float] = {"prim_total": float(total), "prim_asym": float(asym_score)}
        if "left" in leg_scores:
            terms["prim_left"] = float(leg_scores["left"])
            ph, pk, pa, pc = leg_terms["left"]
            terms["prim_left_p_hip"] = float(ph)
            terms["prim_left_p_knee"] = float(pk)
            terms["prim_left_p_ankle"] = float(pa)
            terms["prim_left_cpl"] = float(pc)
        if "right" in leg_scores:
            terms["prim_right"] = float(leg_scores["right"])
            ph, pk, pa, pc = leg_terms["right"]
            terms["prim_right_p_hip"] = float(ph)
            terms["prim_right_p_knee"] = float(pk)
            terms["prim_right_p_ankle"] = float(pa)
            terms["prim_right_cpl"] = float(pc)
        return float(total), terms

    def _numerical_gradient(self, state: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        grad = np.zeros_like(state)
        base = self.compute(state)
        for i in range(len(state)):
            perturbed = state.copy()
            perturbed[i] += eps
            grad[i] = (self.compute(perturbed) - base) / eps
        return grad

class AdaptiveDangerObjective(ObjectiveInterface):
    """
        Geo  ≈ 5~50   (12-DOF) / 10~120  (29-DOF)
        12-DOF: scale_geo=1.0, scale_walk=1.0, scale_epi=0.05, scale_prim=1.0
        29-DOF: scale_geo=1.0, scale_walk=1.0, scale_epi=5.0,  scale_prim=1.0
            g_new' = g_new - min(0, cos(g_new, g_ref)) · ĝ_ref
    """
    _SCALE_PRESETS: Dict[int, Dict[str, float]] = {
        12: {"scale_geo": 1.0, "scale_walk": 1.0, "scale_epi": 0.05, "scale_prim": 1.0},
        29: {"scale_geo": 1.0, "scale_walk": 1.0, "scale_epi": 5.0, "scale_prim": 1.0},
    }
    _SCALE_FALLBACK: Dict[str, float] = {
        "scale_geo": 0.10, "scale_walk": 1.0, "scale_epi": 5.0, "scale_prim": 1.0
    }
    def __init__(
        self,
        robot_config: RobotConfig,
        geometric: Optional[bool] = True,
        kinematics: Optional[KinematicsModel] = None,
        policy: Optional[Any] = None,
        primitive: Optional[str] = None,
        config: Optional[ObjectiveConfig] = None
    ):
        self.config = config or ObjectiveConfig()
        self.robot_config = robot_config
        self.geo = GeometricDangerObjective(robot_config, config) if geometric else None
        self.walking = WalkingDangerObjective(robot_config, kinematics, config) if kinematics else None
        if policy:
            fd_eps    = getattr(self.config, 'epistemic_fd_eps', 5e-3)
            n_samples = getattr(self.config, 'epistemic_n_vjp_samples', 3)
            self.epistemic = EpistemicDangerObjective(policy, fd_eps, n_samples)
        else:
            self.epistemic = None
        if self.epistemic and hasattr(self.epistemic, '_flatten_rnn_parameters'):
            self.epistemic._flatten_rnn_parameters()
        self.primitive_name = primitive
        self.primitive = PosePrimitiveObjective(robot_config, self.config, mode=primitive) if primitive else None
        self._dof = int(getattr(self.config, 'robot_dof', robot_config.num_joints))
        preset = self._SCALE_PRESETS.get(self._dof, self._SCALE_FALLBACK)
        self._scale_geo  = float(getattr(self.config, 'scale_geo',  preset['scale_geo']))
        self._scale_walk = float(getattr(self.config, 'scale_walk', preset['scale_walk']))
        self._scale_epi  = float(getattr(self.config, 'scale_epi',  preset['scale_epi']))
        self._scale_prim = float(getattr(self.config, 'scale_prim', preset['scale_prim']))
        logger.debug(
            f"[Adaptive] DOF={self._dof} "
            f"scale=(geo={self._scale_geo}, walk={self._scale_walk}, "
            f"epi={self._scale_epi}, prim={self._scale_prim})"
        )

    def set_joint_weights(self, weights: np.ndarray):
        if self.geo:
            self.geo.set_joint_weights(weights)

    def set_primitive_mode(self, primitive: Optional[str]):
        self.primitive_name = primitive
        self.primitive = PosePrimitiveObjective(self.robot_config, self.config, mode=primitive) if primitive else None

    def _get_weights(self, state: ArrayType) -> Tuple[float, float, float, float]:
        q, q_dot = split_state(state, self.robot_config.num_joints)
        if HAS_TORCH and isinstance(state, torch.Tensor):
            with torch.no_grad():
                vel_val = float(torch.norm(q_dot).item())
        else:
            vel_val = float(np.linalg.norm(q_dot))
        if np.random.rand() < 0.01:
            logger.debug(f"[Adaptive] vel_norm={vel_val:.3f}")
        if vel_val < 0.1:
            w_geo  = float(getattr(self.config, "w_geo_static",  1.0))
            w_walk = float(getattr(self.config, "w_walk_static", 1.0))
            w_epi  = float(getattr(self.config, "w_epi_static",  1.0))
            w_prim = float(getattr(self.config, "w_prim_static", 1.0)) if self.primitive else 0.0
        else:
            w_geo  = float(getattr(self.config, "w_geo_dynamic",  0.2))
            w_walk = float(getattr(self.config, "w_walk_dynamic", 2.0))
            w_epi  = float(getattr(self.config, "w_epi_dynamic",  2.0))
            w_prim = float(getattr(self.config, "w_prim_dynamic", 0.2)) if self.primitive else 0.0
        scale = float(getattr(self.config, "adaptive_scale", 1.0))
        return scale * w_geo, scale * w_walk, scale * w_epi, scale * w_prim

    def _effective_weights(self, state: ArrayType) -> Tuple[float, float, float, float]:
        w_geo, w_walk, w_epi, w_prim = self._get_weights(state)
        return (
            w_geo  * self._scale_geo,
            w_walk * self._scale_walk,
            w_epi  * self._scale_epi,
            w_prim * self._scale_prim,
        )

    @staticmethod
    def _remove_opposing(g_new, g_ref, is_torch: bool):
        if is_torch:
            ref_n = g_ref.norm() + 1e-8
            g_ref_hat = g_ref / ref_n
            dot = (g_new * g_ref_hat).sum()
            return g_new - torch.clamp(dot, max=0.0) * g_ref_hat
        else:
            ref_n = float(np.linalg.norm(g_ref)) + 1e-8
            g_ref_hat = g_ref / ref_n
            dot = float(np.dot(g_new.ravel(), g_ref_hat.ravel()))
            return g_new - min(0.0, dot) * g_ref_hat

    @staticmethod
    def _pcgrad_project(grads, is_torch: bool):
        n = len(grads)
        if n <= 1:
            return [g for g, _ in grads]
        projected = []
        for i, (g_i, _) in enumerate(grads):
            g_proj = g_i
            for j, (g_j, _) in enumerate(grads):
                if i == j:
                    continue
                g_proj = AdaptiveDangerObjective._remove_opposing(g_proj, g_j, is_torch)
            projected.append(g_proj)
        return projected

    def gradient(self, state: ArrayType) -> ArrayType:
        if self.epistemic and hasattr(self.epistemic, "_flatten_rnn_parameters"):
            self.epistemic._flatten_rnn_parameters()
        ew_geo, ew_walk, ew_epi, ew_prim = self._effective_weights(state)
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        g_geo = self.geo.gradient(state) if self.geo else None
        g_walk = self.walking.gradient(state) if self.walking else None
        g_epi = self.epistemic.gradient(state) if self.epistemic else None
        g_prim = self.primitive.gradient(state) if self.primitive else None
        if self.geo is None:
            g_total = None
            if self.walking and ew_walk > 0:
                g_total = ew_walk * g_walk
            if self.epistemic and ew_epi > 0:
                g_total = (g_total + ew_epi * g_epi) if g_total is not None else (ew_epi * g_epi)
            if self.primitive and ew_prim > 0:
                g_total = (g_total + ew_prim * g_prim) if g_total is not None else (ew_prim * g_prim)
            if g_total is None:
                g_total = torch.zeros_like(state) if is_torch else np.zeros_like(state)
            return g_total
        active_grads = []
        if g_geo is not None and ew_geo > 0:
            active_grads.append((g_geo,  ew_geo))
        if g_walk is not None and ew_walk > 0:
            active_grads.append((g_walk, ew_walk))
        if g_epi is not None and ew_epi > 0:
            active_grads.append((g_epi,  ew_epi))
        if g_prim is not None and ew_prim > 0:
            active_grads.append((g_prim, ew_prim))
        g_nonorth = sum(ew * g for g, ew in active_grads)
        projected = self._pcgrad_project(active_grads, is_torch)
        g_orth = sum(ew * gp for gp, (_, ew) in zip(projected, active_grads))
        # g_walk_orth = self._remove_opposing(g_walk, g_geo, is_torch) if (g_walk is not None and ew_walk > 0) else g_walk
        # g_epi_orth  = self._remove_opposing(g_epi,  g_geo, is_torch) if (g_epi  is not None and ew_epi  > 0) else g_epi
        # g_prim_orth = self._remove_opposing(g_prim, g_geo, is_torch) if (g_prim is not None and ew_prim > 0) else g_prim
        # g_orth = ew_geo * g_geo
        # if g_walk_orth is not None and ew_walk > 0:
        #     g_orth = g_orth + ew_walk * g_walk_orth
        # if g_epi_orth is not None and ew_epi > 0:
        #     g_orth = g_orth + ew_epi * g_epi_orth
        # if g_prim_orth is not None and ew_prim > 0:
        #     g_orth = g_orth + ew_prim * g_prim_orth
        if is_torch:
            norm_orth    = torch.norm(g_orth)
            norm_nonorth = torch.norm(g_nonorth)
        else:
            norm_orth    = np.linalg.norm(g_orth)
            norm_nonorth = np.linalg.norm(g_nonorth)
        if norm_nonorth > norm_orth + 1e-6:
            return g_nonorth
        else:
            return g_orth

    def compute(self, state: ArrayType) -> float:
        if self.epistemic and hasattr(self.epistemic, "_flatten_rnn_parameters"):
            self.epistemic._flatten_rnn_parameters()
        ew_geo, ew_walk, ew_epi, ew_prim = self._effective_weights(state)
        if HAS_TORCH:
            context = torch.no_grad()
        else:
            from contextlib import nullcontext
            context = nullcontext()
        with context:
            val_geo  = self.geo.compute(state) if self.geo else 0.0
            val_walk = self.walking.compute(state) if self.walking else 0.0
            val_epi  = self.epistemic.compute(state) if self.epistemic else 0.0
            val_prim = self.primitive.compute(state) if self.primitive else 0.0
            total = (ew_geo  * val_geo  +
                     ew_walk * val_walk +
                     ew_epi  * val_epi  +
                     ew_prim * val_prim)
        if np.random.rand() < 1.5:
            logger.debug(
                f"[Adaptive] total={total:.3f} | "
                f"geo={val_geo:.3f}(ew={ew_geo:.3f}) "
                f"walk={val_walk:.3f}(ew={ew_walk:.3f}) "
                f"epi={val_epi:.3f}(ew={ew_epi:.3f}) "
                f"prim={val_prim:.3f}(ew={ew_prim:.3f})"
            )
        return float(total)

    def compute_components(self, state: ArrayType) -> Dict[str, Any]:
        ew_geo, ew_walk, ew_epi, ew_prim = self._effective_weights(state)
        w_geo,  w_walk,  w_epi,  w_prim  = self._get_weights(state)
        geo_total, geo_terms = self.geo.compute_terms(state) if self.geo else (0.0, {})
        walk_val  = self.walking.compute(state)   if self.walking   else 0.0
        epi_val   = self.epistemic.compute(state) if self.epistemic else 0.0
        prim_total, prim_terms = (
            self.primitive.compute_terms(state) if self.primitive
            else (0.0, {"prim_total": 0.0})
        )
        out: Dict[str, Any] = {
            "w_geo":  w_geo,  "w_walk":  w_walk,  "w_epi":  w_epi,  "w_prim":  w_prim,
            "ew_geo": ew_geo, "ew_walk": ew_walk, "ew_epi": ew_epi, "ew_prim": ew_prim,
            "scale_geo": self._scale_geo, "scale_walk": self._scale_walk,
            "scale_epi": self._scale_epi, "scale_prim": self._scale_prim,
            "geo_total": geo_total, **geo_terms,
            "walk": float(walk_val),
            "epi":  float(epi_val),
            "dof":  self._dof,
            **prim_terms,
        }
        out["total"] = float(
            ew_geo * geo_total + ew_walk * float(walk_val) +
            ew_epi * float(epi_val) + ew_prim * prim_total
        )
        out["primitive_name"] = self.primitive_name
        return out

    def compute_with_gradient(self, state: ArrayType) -> Tuple[float, ArrayType]:
        return self.compute(state), self.gradient(state)

def create_danger_objective(
    robot_config: RobotConfig,
    joint_limit_weight: float = 1.0,
    deviation_weight: float = 0.5,
    velocity_weight: float = 0.3
) -> ObjectiveInterface:
    cfg = ObjectiveConfig()
    setattr(cfg, "joint_limit_weight", joint_limit_weight)
    setattr(cfg, "deviation_weight", deviation_weight)
    setattr(cfg, "velocity_weight", velocity_weight)
    return GeometricDangerObjective(robot_config, cfg)

def compute_danger_score(
    state: ArrayType,
    robot_config: RobotConfig
) -> float:
    obj = GeometricDangerObjective(robot_config)
    return float(obj.compute(state))

def compute_danger_gradient(
    state: ArrayType,
    robot_config: RobotConfig
) -> ArrayType:
    obj = GeometricDangerObjective(robot_config)
    return obj.gradient(state)
