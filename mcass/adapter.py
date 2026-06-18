"""Differentiable observation adapter: maps MCASS state (q, dq) to policy obs."""
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, List
from .types import RobotConfig, ArrayType
from physfuzz.utils import get_logger

class DifferentiableObservationAdapter(nn.Module):
    def __init__(self,
                 robot_config: RobotConfig,
                 template_obs: np.ndarray,
                 feature_indices: Optional[dict] = None):
        self._logger = get_logger("MCASS.Adapter")
        super().__init__()
        self.cfg = robot_config
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.register_buffer(
            'template_obs',
            torch.as_tensor(template_obs, dtype=torch.float32, device=self.device)
        )
        self.register_buffer(
            'default_dof_pos',
            torch.as_tensor(self.cfg.default_pose, dtype=torch.float32, device=self.device)
        )
        dof_pos_scale = 1.0
        dof_vel_scale = 0.05
        n = self.cfg.num_joints
        history_length = 1
        if feature_indices is not None:
            history_length  = int(feature_indices.get('history_length', 1))
            raw_pos_start   = int(feature_indices.get('pos_start', 9))
            raw_vel_start   = int(feature_indices.get('vel_start', 9 + n))
            dof_pos_scale   = float(feature_indices.get('dof_pos_scale', dof_pos_scale))
            dof_vel_scale   = float(feature_indices.get('dof_vel_scale', dof_vel_scale))
        else:
            raw_pos_start = 9
            raw_vel_start = 9 + n
        self.history_length = history_length
        if history_length > 1:
            self.idx_pos_start = raw_pos_start + (history_length - 1) * n
            self.idx_vel_start = raw_vel_start + (history_length - 1) * n
        else:
            self.idx_pos_start = raw_pos_start
            self.idx_vel_start = raw_vel_start
        self.idx_pos_end = self.idx_pos_start + n
        self.idx_vel_end = self.idx_vel_start + n
        self.register_buffer('dof_pos_scale', torch.tensor(dof_pos_scale, device=self.device))
        self.register_buffer('dof_vel_scale', torch.tensor(dof_vel_scale, device=self.device))
        self._logger.info(
            f" Init: Joints={n}, history={history_length}, "
            f"PosSlice={self.idx_pos_start}:{self.idx_pos_end} (newest frame), "
            f"VelSlice={self.idx_vel_start}:{self.idx_vel_end} (newest frame)"
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.dim() == 1:
            state = state.unsqueeze(0)  # (1, 2n)
        n = self.cfg.num_joints
        q  = state[:, :n]   # (B, n)
        dq = state[:, n:]   # (B, n)
        batch_size = state.shape[0]
        obs = self.template_obs.unsqueeze(0).repeat(batch_size, 1).clone()
        obs_q  = (q - self.default_dof_pos) * self.dof_pos_scale
        obs_dq = dq * self.dof_vel_scale
        obs[:, self.idx_pos_start : self.idx_pos_end] = obs_q
        obs[:, self.idx_vel_start : self.idx_vel_end] = obs_dq
        return obs
