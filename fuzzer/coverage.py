"""PhysFuzz / Fuzzer - Coverage"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from typing import Tuple, Dict, Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from physfuzz.executor.observation_v2 import RobotState

from physfuzz.utils import get_logger

logger = get_logger(__name__)

class CoverageConfig:
    def __init__(self):
        self.knee_bins = np.linspace(-3.0, 3.0, 20)
        self.foot_spread_bins = np.linspace(0.0, 1.0, 20)
        self.energy_bins = np.linspace(0.2, 1.0, 20)
        self.arm_bins = np.linspace(-np.pi, np.pi, 12)
        self.base_height_bins    = np.linspace(0.2, 1.0, 20)
        self.base_velocity_bins  = np.linspace(0.0, 3.0, 20)
        self.base_pitch_bins     = np.linspace(0.0, 1.0, 15)
        self.base_roll_bins      = np.linspace(0.0, 1.0, 15)
        eps: float = 1e-6

class CoverageManager:
    def __init__(self, config: Optional[CoverageConfig] = None, executor: Any = None):
        self.config = config or CoverageConfig()
        self.executor = executor
        self.discovered_joint_grids: Set[int] = set()
        self.discovered_behavior_grids: Set[int] = set()
        self.joint_bin_counts: Dict[Tuple[int,int,int,int], int] = {}
        self.behavior_bin_counts: Dict[Tuple[int,int,int,int], int] = {}
        # self.discovered_grids = set()

    @staticmethod
    def _quat_to_euler(quat: np.ndarray) -> Tuple[float, float, float]:
        w, x, y, z = quat
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll  = np.arctan2(sinr_cosp, cosr_cosp)
        sinp  = 2 * (w * y - z * x)
        pitch = np.copysign(np.pi / 2, sinp) if abs(sinp) >= 1 else np.arcsin(sinp)
        return roll, pitch, 0.0

    @staticmethod
    def _bin_scalar(x: float, bins: Tuple[float, float, int]) -> int:
        lo, hi, n = bins
        if n <= 1:
            return 0
        if x <= lo:
            return 0
        if x >= hi:
            return n - 1
        # map to [0, n)
        t = (x - lo) / max(hi - lo, 1e-12)
        idx = int(t * n)
        return min(max(idx, 0), n - 1)

    @staticmethod
    def _grid_id(idx: Tuple[int, ...], dims: Tuple[int, ...]) -> int:
        gid = 0
        mul = 1
        for i, d in zip(reversed(idx), reversed(dims)):
            gid += i * mul
            mul *= d
        return gid

    def get_stats(self) -> Dict[str, Any]:
        return {
            "joint_grids":    len(self.discovered_joint_grids),
            "behavior_grids": len(self.discovered_behavior_grids),
            "total_grids":    len(self.discovered_joint_grids) + len(self.discovered_behavior_grids),
            "joint_cells_visited":    len(self.joint_bin_counts),
            "behavior_cells_visited": len(self.behavior_bin_counts),
        }

    def coverage_summary(self) -> Dict[str, Any]:
        top_joint = sorted(self.joint_bin_counts.items(), key=lambda x: -x[1])[:3]
        top_behav = sorted(self.behavior_bin_counts.items(), key=lambda x: -x[1])[:3]
        return {
            "joint_grids_discovered":    len(self.discovered_joint_grids),
            "behavior_grids_discovered": len(self.discovered_behavior_grids),
            "joint_cells_visited":       len(self.joint_bin_counts),
            "behavior_cells_visited":    len(self.behavior_bin_counts),
            "joint_total_checks":    sum(self.joint_bin_counts.values()),
            "behavior_total_checks": sum(self.behavior_bin_counts.values()),
            "top_joint_bins":  [(str(k), v) for k, v in top_joint],
            "top_behav_bins":  [(str(k), v) for k, v in top_behav],
        }

    def extract_joint_features(self, q: np.ndarray, dq: np.ndarray) -> Tuple[float, float, float, float]:
        knee_idxs = None
        arm_idxs = None
        if self.executor and getattr(self.executor, "model_info", None) and self.executor.model_info.joint_names:
            names = self.executor.model_info.joint_names
            left_knee_idxs  = [i for i, name in enumerate(names[:len(q)]) if "knee" in name.lower() and "left"  in name.lower()]
            right_knee_idxs = [i for i, name in enumerate(names[:len(q)]) if "knee" in name.lower() and "right" in name.lower()]
            knee_idxs = (left_knee_idxs, right_knee_idxs)
            _arm_kws = ("shoulder", "elbow", "wrist")
            arm_idxs = [i for i, name in enumerate(names[:len(q)])
                        if any(kw in name.lower() for kw in _arm_kws)]
        if not knee_idxs and len(q) == 12:
            knee_idxs = ([3], [9])
        if knee_idxs and isinstance(knee_idxs, tuple):
            left_k, right_k = knee_idxs
            lm = float(np.mean(q[left_k]))  if left_k  else 0.0
            rm = float(np.mean(q[right_k])) if right_k else 0.0
            knee_asym = lm - rm
        elif knee_idxs:
            knee_asym = float(np.mean(q[knee_idxs]))
        else:
            knee_asym = float(np.mean(q))
        arm_mean = float(np.mean(q[arm_idxs])) if arm_idxs else 0.0
        spread = 0.0
        if self.executor:
            try:
                pos_l = self.executor.compute_foot_position(q, 'left')
                pos_r = self.executor.compute_foot_position(q, 'right')
                spread = float(np.linalg.norm(pos_l - pos_r))
            except Exception:
                pass
        pelvis_z = 0.0
        if self.executor:
            try:
                pelvis_z = self.executor.compute_base_height(q)
            except Exception:
                pass
        if pelvis_z == 0.0:
            pelvis_z = float(np.linalg.norm(dq))
        return knee_asym, spread, pelvis_z, arm_mean

    def _joint_bins(self, q: np.ndarray, dq: np.ndarray):
        f1, f2, f3, f4 = self.extract_joint_features(q, dq)
        i1 = int(np.digitize(f1, self.config.knee_bins))
        i2 = int(np.digitize(f2, self.config.foot_spread_bins))
        i3 = int(np.digitize(f3, self.config.energy_bins))
        i4 = int(np.digitize(f4, self.config.arm_bins))
        return i1, i2, i3, i4, (float(f1), float(f2), float(f3), float(f4))

    def check_joint_novelty(self, q: np.ndarray, dq: np.ndarray) -> Tuple[bool, int]:
        is_new, grid_id, _, _ = self.check_joint_novelty_detailed(q, dq)
        return is_new, grid_id

    def check_joint_novelty_detailed(
        self, q: np.ndarray, dq: np.ndarray
    ) -> Tuple[bool, int, Tuple[int, int, int, int], Tuple[float, float, float, float]]:
        """
        Returns:
            grid_id:   Hash ID
            idx_tuple: (i_knee, i_spread, i_energy, i_arm)
            feats:     (knee_mean, foot_spread, energy, arm_mean)
        """
        i1, i2, i3, i4, feats = self._joint_bins(q, dq)
        key     = (i1, i2, i3, i4)
        grid_id = hash(("JOINT", i1, i2, i3, i4))
        is_new  = grid_id not in self.discovered_joint_grids
        self.joint_bin_counts[key] = self.joint_bin_counts.get(key, 0) + 1
        return is_new, grid_id, key, feats

    def register_joint_grid(self, grid_id: int):
        self.discovered_joint_grids.add(grid_id)

    def _behavior_bins(
        self, max_height: float, max_vel: float, max_pitch: float, max_roll: float
    ) -> Tuple[int, int, int, int]:
        ih = int(np.digitize(max_height, self.config.base_height_bins))
        iv = int(np.digitize(max_vel,    self.config.base_velocity_bins))
        ip = int(np.digitize(max_pitch,  self.config.base_pitch_bins))
        ir = int(np.digitize(max_roll,   self.config.base_roll_bins))
        return ih, iv, ip, ir

    def check_behavior_novelty(
        self, max_height: float, max_vel: float, max_pitch: float, max_roll: float
    ) -> Tuple[bool, int]:
        is_new, grid_id, _, _ = self.check_behavior_novelty_detailed(
            max_height, max_vel, max_pitch, max_roll
        )
        return is_new, grid_id

    def check_behavior_novelty_detailed(
        self, max_height: float, max_vel: float, max_pitch: float, max_roll: float
    ) -> Tuple[bool, int, Tuple[int, int, int, int], Tuple[float, float, float, float]]:
        """
        Returns:
            grid_id:   Hash ID
            idx_tuple: (i_h, i_v, i_p, i_r)
            feats:     (max_height, max_vel, max_pitch, max_roll)
        """
        ih, iv, ip, ir = self._behavior_bins(max_height, max_vel, max_pitch, max_roll)
        key     = (ih, iv, ip, ir)
        grid_id = hash(("BEHAVIOR", ih, iv, ip, ir))
        is_new  = grid_id not in self.discovered_behavior_grids
        self.behavior_bin_counts[key] = self.behavior_bin_counts.get(key, 0) + 1
        return is_new, grid_id, key, (max_height, max_vel, max_pitch, max_roll)

    def register_behavior_grid(self, grid_id: int):
        self.discovered_behavior_grids.add(grid_id)

    def extract_features(self, state: 'RobotState') -> Tuple[float, float, float, float]:
        height = 0.0
        if state.base_pos is not None:
            height = float(state.base_pos[2])
        velocity = 0.0
        if state.base_lin_vel is not None:
            vx, vy, _ = state.base_lin_vel
            velocity = float(np.sqrt(vx**2 + vy**2))
        roll, pitch = 0.0, 0.0
        if state.base_quat is not None:
            roll, pitch, _ = self._quat_to_euler(state.base_quat)
        return height, velocity, pitch, roll
    # def compute_hash(self, state: np.ndarray) -> int:

    def compute_hash(self, state: 'RobotState') -> int:
        h, v, p, r = self.extract_features(state)
        idx_h = np.digitize(h, self.config.base_height_bins)
        idx_v = np.digitize(v, self.config.base_velocity_bins)
        idx_p = np.digitize(p, self.config.base_pitch_bins)
        idx_r = np.digitize(r, self.config.base_roll_bins)
        return hash((idx_h, idx_v, idx_p, idx_r))

    def check_novelty(self, state: np.ndarray) -> Tuple[bool, int]:
        grid_id = self.compute_hash(state)
        is_new = False
        if grid_id not in self.discovered_grids:
            is_new = True
        return is_new, grid_id

    def register_grid(self, grid_id: int):
        self.discovered_grids.add(grid_id)
    # Diagnostics / Visualization

    def export_joint_bins(self, path: str) -> None:
        import csv
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx_knee", "idx_spread", "idx_pelvis", "idx_arm",
                        "count", "is_discovered"])
            for (i1, i2, i3, i4), cnt in sorted(
                self.joint_bin_counts.items(), key=lambda x: -x[1]
            ):
                grid_id    = hash(("JOINT", i1, i2, i3, i4))
                discovered = int(grid_id in self.discovered_joint_grids)
                w.writerow([i1, i2, i3, i4, int(cnt), discovered])

    def export_behavior_bins(self, path: str) -> None:
        import csv
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx_h", "idx_v", "idx_pitch", "idx_roll", "count",
                        "is_discovered"])
            for (ih, iv, ip, ir), cnt in sorted(
                self.behavior_bin_counts.items(), key=lambda x: -x[1]
            ):
                grid_id    = hash(("BEHAVIOR", ih, iv, ip, ir))
                discovered = int(grid_id in self.discovered_behavior_grids)
                w.writerow([ih, iv, ip, ir, int(cnt), discovered])
