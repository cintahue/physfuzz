import numpy as np
from typing import Callable, Optional, List, Dict, Tuple, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum

from .types import (
    RobotConfig,
    # KinematicsModel,
    HAS_TORCH,
    ArrayType,
    split_state
)
from .constraint import ConstraintInterface, ConstraintResult

if HAS_TORCH:
    import torch

def _as_numpy(x: ArrayType) -> np.ndarray:
    if HAS_TORCH and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

FKFunction = Callable[[ArrayType], Dict[str, ArrayType]]

FKJacobianFunction = Callable[[ArrayType], Dict[str, ArrayType]]

class TaskConstraint(ConstraintInterface):
    def __init__(
        self,
        robot_config: RobotConfig,
        fk_fn: Optional[FKFunction] = None,
        fk_jacobian_fn: Optional[FKJacobianFunction] = None
    ):
        self.robot_config = robot_config
        self._fk_fn = fk_fn
        self._fk_jacobian_fn = fk_jacobian_fn
        self._n = robot_config.num_joints
        self._state_dim = robot_config.state_dim

    def set_fk_functions(
        self,
        fk_fn: FKFunction,
        fk_jacobian_fn: Optional[FKJacobianFunction] = None
    ):
        self._fk_fn = fk_fn
        self._fk_jacobian_fn = fk_jacobian_fn

    def _get_positions(self, q: ArrayType) -> Dict[str, ArrayType]:
        if self._fk_fn is None:
            raise ValueError("FK function not set. Call set_fk_functions() first.")
        return self._fk_fn(q)

    def _get_jacobians(self, q: ArrayType) -> Dict[str, ArrayType]:
        if self._fk_jacobian_fn is None:
            return self._numerical_jacobians(q)
        return self._fk_jacobian_fn(q)

    def _numerical_jacobians(
        self,
        q: ArrayType,
        eps: float = 1e-5
    ) -> Dict[str, ArrayType]:
        is_torch = HAS_TORCH and isinstance(q, torch.Tensor)
        if is_torch:
            q_np = q.detach().cpu().numpy()
        else:
            q_np = np.asarray(q)
        pos_0 = self._fk_fn(q_np)
        jacobians = {}
        for link_name, pos in pos_0.items():
            J = np.zeros((len(pos), len(q_np)))
            for i in range(len(q_np)):
                q_plus = q_np.copy()
                q_plus[i] += eps
                pos_plus = self._fk_fn(q_plus)[link_name]
                J[:, i] = (pos_plus - pos) / eps
            if is_torch:
                jacobians[link_name] = torch.tensor(J, device=q.device, dtype=q.dtype)
            else:
                jacobians[link_name] = J
        return jacobians

    @property
    def state_dim(self) -> int:
        return self._state_dim

class NoPenetrationConstraint(TaskConstraint):
    def __init__(
        self,
        robot_config: RobotConfig,
        foot_links: List[str],
        fk_fn: FKFunction,
        fk_jacobian_fn: FKJacobianFunction,
        ground_height: float = 0.0,
        margin: float = 0.002,
        beta: float = 50.0,
    ):
        super().__init__(robot_config, fk_fn, fk_jacobian_fn)
        self.foot_links = foot_links
        self.ground_height = ground_height
        self.margin = margin
        self.beta = beta
        self._last_penetrations: Dict[str, float] = {}

    @property
    def dim(self) -> int:
        return len(self.foot_links)

    def residual(self, state: ArrayType) -> ArrayType:
        q = state[:self._n]
        try:
            positions = self._get_positions(q)
        except Exception as e:
            import logging
            logging.getLogger("MCASS.NoPen").error(
                f"[NoPen] FK call failed: {e}. "
                f"foot_links={self.foot_links}"
            )
            if HAS_TORCH and isinstance(state, torch.Tensor):
                return torch.zeros(len(self.foot_links), device=state.device, dtype=state.dtype)
            return np.zeros(len(self.foot_links))
        missing = [lk for lk in self.foot_links if lk not in positions]
        if missing:
            import logging
            logging.getLogger("MCASS.NoPen").warning(
                f"[NoPen] foot_links {missing} not found in FK output. "
                f"Available keys: {list(positions.keys())}. "
                f"Constraint will be INACTIVE for these links."
            )
        res_list = []
        for link in self.foot_links:
            if link not in positions:
                if HAS_TORCH and isinstance(state, torch.Tensor):
                    res_list.append(torch.tensor(0.0, device=state.device, dtype=state.dtype))
                else:
                    res_list.append(np.float64(0.0))
                continue
            z = positions[link][2]
            pen = self.ground_height + self.margin - z
            if not (HAS_TORCH and isinstance(z, torch.Tensor)):
                self._last_penetrations[link] = float(pen)
            if HAS_TORCH and isinstance(z, torch.Tensor):
                r = torch.nn.functional.softplus(self.beta * pen) / self.beta
            else:
                pen_np = float(pen)
                if self.beta * pen_np > 80:
                    r = pen_np
                else:
                    r = np.log1p(np.exp(self.beta * pen_np)) / self.beta
            res_list.append(r)
        if not res_list:
            if HAS_TORCH and isinstance(state, torch.Tensor):
                return torch.tensor([], device=state.device)
            return np.array([])
        if HAS_TORCH and isinstance(res_list[0], torch.Tensor):
            return torch.stack(res_list)
        return np.array(res_list, dtype=np.float64)

    def jacobian(self, state: ArrayType) -> ArrayType:
        q = state[:self._n]
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        try:
            positions = self._get_positions(q)
            jacs = self._get_jacobians(q)
        except Exception as e:
            import logging
            logging.getLogger("MCASS.NoPen").error(f"[NoPen] FK/Jac failed: {e}")
            if is_torch:
                return torch.zeros((len(self.foot_links), self._state_dim),
                                   device=state.device, dtype=state.dtype)
            return np.zeros((len(self.foot_links), self._state_dim))
        rows = []
        for link in self.foot_links:
            if is_torch:
                zero_row = torch.zeros((1, self._state_dim), device=state.device, dtype=state.dtype)
            else:
                zero_row = np.zeros((1, self._state_dim))
            if link not in positions or link not in jacs:
                rows.append(zero_row)
                continue
            z   = positions[link][2]
            J_fk = jacs[link]
            if J_fk.shape[0] == 6:
                J_fk = J_fk[:3, :]
            if J_fk.shape[0] < 3:
                rows.append(zero_row)
                continue
            Jz = J_fk[2, :]
            pen = self.ground_height + self.margin - z
            if is_torch:
                sigma = torch.sigmoid(self.beta * pen)
                grad = -sigma * Jz
                row = torch.zeros((1, self._state_dim), device=state.device, dtype=state.dtype)
                row[0, :self._n] = grad
            else:
                pen_f = float(pen)
                sigma = 1.0 / (1.0 + np.exp(-min(self.beta * pen_f, 80.0)))
                grad = -sigma * np.asarray(Jz, dtype=np.float64)
                row = np.zeros((1, self._state_dim))
                row[0, :self._n] = grad
            rows.append(row)
        if not rows:
            if is_torch:
                return torch.zeros((0, self._state_dim), device=state.device)
            return np.zeros((0, self._state_dim))
        if is_torch:
            return torch.cat(rows, dim=0)
        return np.vstack(rows)

    def get_penetration_report(self) -> Dict[str, float]:
        return dict(self._last_penetrations)

class WalkingPhase(Enum):
    DOUBLE_SUPPORT = 0
    LEFT_SUPPORT = 1
    RIGHT_SUPPORT = 2
    FLIGHT = 3

class WalkingConstraint(TaskConstraint):
    """
    c(q) = pos_foot - pos_ref = 0
    - Double: Left=Fixed, Right=Fixed
    - Left: Left=Fixed, Right=Free
    - Right: Left=Free, Right=Fixed
    mode:
    """
    def __init__(
        self,
        robot_config: RobotConfig,
        fk_fn: FKFunction,
        fk_jacobian_fn: FKJacobianFunction,
        left_foot_name: str,
        right_foot_name: str,
        phase: WalkingPhase = WalkingPhase.DOUBLE_SUPPORT,
        mode: str = "xyz",
    ):
        super().__init__(robot_config, fk_fn, fk_jacobian_fn)
        self.left_foot_name = left_foot_name
        self.right_foot_name = right_foot_name
        self.phase = phase
        self.mode = mode  # "xyz" or "z_only"
        self.target_left: Optional[ArrayType] = None
        self.target_right: Optional[ArrayType] = None
        self.initialized = False
        if self.mode not in ("xyz", "z_only"):
            raise ValueError(f"Unknown WalkingConstraint mode={self.mode}")

    @property
    def dim(self) -> int:
        if self.phase == WalkingPhase.FLIGHT:
            return 0
        if self.mode == "xyz":
            if self.phase == WalkingPhase.DOUBLE_SUPPORT:
                return 6
            return 3
        # z_only
        if self.phase == WalkingPhase.DOUBLE_SUPPORT:
            return 2
        return 1

    def _init_targets(self, q: ArrayType):
        poses = self._fk_fn(q)
        p_left = poses[self.left_foot_name]
        p_right = poses[self.right_foot_name]
        if HAS_TORCH and isinstance(p_left, torch.Tensor):
            self.target_left = p_left.detach().clone()
            self.target_right = p_right.detach().clone()
        else:
            self.target_left = np.array(p_left, copy=True)
            self.target_right = np.array(p_right, copy=True)
        self.initialized = True

    def _res_xyz(self, cur, tgt):
        return cur - tgt

    def _res_z(self, cur, tgt):
        if HAS_TORCH and isinstance(cur, torch.Tensor):
            return (cur[2:3] - tgt[2:3])
        return np.array([cur[2] - tgt[2]], dtype=np.float32)

    def residual(self, state: ArrayType) -> ArrayType:
        q = state[:self._n]
        if not self.initialized:
            self._init_targets(q)
        poses = self._fk_fn(q)
        cur_left = poses[self.left_foot_name]
        cur_right = poses[self.right_foot_name]
        if self.phase == WalkingPhase.FLIGHT:
            if HAS_TORCH and isinstance(state, torch.Tensor):
                return torch.tensor([], device=state.device)
            return np.array([])
        if self.mode == "xyz":
            if self.phase == WalkingPhase.DOUBLE_SUPPORT:
                res_l = self._res_xyz(cur_left, self.target_left)
                res_r = self._res_xyz(cur_right, self.target_right)
                if HAS_TORCH and isinstance(res_l, torch.Tensor):
                    return torch.cat([res_l, res_r])
                return np.concatenate([res_l, res_r])
            elif self.phase == WalkingPhase.LEFT_SUPPORT:
                return self._res_xyz(cur_left, self.target_left)
            else:  # RIGHT_SUPPORT
                return self._res_xyz(cur_right, self.target_right)
        # z_only
        if self.phase == WalkingPhase.DOUBLE_SUPPORT:
            res_l = self._res_z(cur_left, self.target_left)
            res_r = self._res_z(cur_right, self.target_right)
            if HAS_TORCH and isinstance(state, torch.Tensor):
                return torch.cat([res_l, res_r])
            return np.concatenate([res_l, res_r])
        elif self.phase == WalkingPhase.LEFT_SUPPORT:
            return self._res_z(cur_left, self.target_left)
        else:  # RIGHT_SUPPORT
            return self._res_z(cur_right, self.target_right)

    def jacobian(self, state: ArrayType) -> ArrayType:
        if self._fk_jacobian_fn is None:
            raise ValueError("WalkingConstraint requires fk_jacobian_fn")
        q = state[:self._n]
        jacs = self._fk_jacobian_fn(q)
        J_l = jacs[self.left_foot_name]
        J_r = jacs[self.right_foot_name]
        if J_l.shape[0] == 6: J_l = J_l[:3, :]
        if J_r.shape[0] == 6: J_r = J_r[:3, :]
        is_torch = HAS_TORCH and isinstance(state, torch.Tensor)
        if self.mode == "z_only":
            if is_torch:
                J_lz = J_l[2:3, :]
                J_rz = J_r[2:3, :]
            else:
                J_lz = J_l[2:3, :]
                J_rz = J_r[2:3, :]
            if self.phase == WalkingPhase.FLIGHT:
                if is_torch:
                    return torch.zeros((0, self.robot_config.state_dim), device=state.device)
                return np.zeros((0, self.robot_config.state_dim))
            if self.phase == WalkingPhase.DOUBLE_SUPPORT:
                J_pos = torch.cat([J_lz, J_rz], dim=0) if is_torch else np.vstack([J_lz, J_rz])
            elif self.phase == WalkingPhase.LEFT_SUPPORT:
                J_pos = J_lz
            else:  # RIGHT_SUPPORT
                J_pos = J_rz
            rows = J_pos.shape[0]
            n = self._n
            if is_torch:
                zeros = torch.zeros((rows, n), device=state.device, dtype=state.dtype)
                return torch.cat([J_pos, zeros], dim=1)
            zeros = np.zeros((rows, n))
            return np.hstack([J_pos, zeros])
        if self.phase == WalkingPhase.FLIGHT:
            if is_torch:
                return torch.zeros((0, self.robot_config.state_dim), device=state.device)
            return np.zeros((0, self.robot_config.state_dim))
        if self.phase == WalkingPhase.DOUBLE_SUPPORT:
            J_pos = torch.cat([J_l, J_r], dim=0) if is_torch else np.vstack([J_l, J_r])
        elif self.phase == WalkingPhase.LEFT_SUPPORT:
            J_pos = J_l
        else:  # RIGHT_SUPPORT
            J_pos = J_r
        rows = J_pos.shape[0]
        n = self._n
        if is_torch:
            zeros = torch.zeros((rows, n), device=state.device, dtype=state.dtype)
            return torch.cat([J_pos, zeros], dim=1)
        zeros = np.zeros((rows, n))
        return np.hstack([J_pos, zeros])

def create_walking_constraint(
    robot_config: RobotConfig,
    fk_fn: FKFunction,
    fk_jacobian_fn: FKJacobianFunction,
    foot_links: Tuple[str, str], # (left, right)
    phase: WalkingPhase = WalkingPhase.DOUBLE_SUPPORT,
    mode: str = "xyz"
) -> WalkingConstraint:
    return WalkingConstraint(
        robot_config,
        fk_fn=fk_fn,
        fk_jacobian_fn=fk_jacobian_fn,
        left_foot_name=foot_links[0],
        right_foot_name=foot_links[1],
        phase=phase,
        mode=mode
    )
