import numpy as np
from typing import Optional, List, Tuple, Callable, Dict, Any
from dataclasses import dataclass

from .types import CrashType, CrashInfo, Seed, FuzzerConfig, Crash

@dataclass
class DetectorConfig:
    min_base_height: float = 0.2
    min_base_height_ratio: float = 0.25
    max_pitch: float = 1.25
    max_roll: float = 1.25
    max_pitch_with_height: float = 1.0
    max_roll_with_height: float = 1.0
    fall_height_joint_threshold: float = 0.35  # m
    joint_limit_margin: float = 0.01
    max_joint_velocity: float = 20.0
    max_base_linear_velocity: float = 5.0
    max_base_angular_velocity: float = 10.0
    check_self_collision: bool = True
    check_torque_limit: bool = True
    torque_limit_ratio: float = 0.90
    check_tracking_error: bool = False
    max_tracking_error: float = 1.0
    check_nan: bool = True
    check_inf: bool = True
    check_divergence: bool = True
    divergence_velocity_threshold: float = 50.0
    divergence_base_velocity_threshold: float = 20.0

class CrashDetector:
    """
    ─────────────────────────────────────────────
    ─────────────────────────────────────────────
    """
    def __init__(
        self,
        config: Optional[DetectorConfig] = None,
        joint_limits_lower: Optional[np.ndarray] = None,
        joint_limits_upper: Optional[np.ndarray] = None,
        velocity_limits: Optional[np.ndarray] = None,
        torque_limits: Optional[np.ndarray] = None
    ):
        self.config = config or DetectorConfig()
        self.joint_limits_lower = joint_limits_lower
        self.joint_limits_upper = joint_limits_upper
        self.velocity_limits = velocity_limits
        self.torque_limits = torque_limits
        self._initial_base_height: Optional[float] = None
        self._custom_detectors: List[Callable] = []
        self.terminal_crash_types = {
            CrashType.FALL,
            # CrashType.SELF_COLLISION,
            CrashType.NAN,
            # CrashType.TIMEOUT,
            CrashType.CUSTOM
        }

    def set_reference(
        self,
        initial_base_height: Optional[float] = None,
        joint_limits_lower: Optional[np.ndarray] = None,
        joint_limits_upper: Optional[np.ndarray] = None,
        velocity_limits: Optional[np.ndarray] = None,
        torque_limits: Optional[np.ndarray] = None
    ):
        if initial_base_height is not None:
            self._initial_base_height = initial_base_height
        if joint_limits_lower is not None:
            self.joint_limits_lower = joint_limits_lower
        if joint_limits_upper is not None:
            self.joint_limits_upper = joint_limits_upper
        if velocity_limits is not None:
            self.velocity_limits = velocity_limits
        if torque_limits is not None:
            self.torque_limits = torque_limits

    def add_custom_detector(
        self,
        detector: Callable[[Dict[str, Any]], Optional[Tuple[CrashType, str]]]
    ):
        """detector: state_dict -> (CrashType, message) or None"""
        self._custom_detectors.append(detector)

    def detect(
        self,
        state: np.ndarray,
        info: Dict[str, Any] = None,
        **kwargs
    ) -> Optional[Crash]:
        base_position = kwargs.get('base_position')
        base_orientation = kwargs.get('base_orientation')
        base_linear_velocity = kwargs.get('base_linear_velocity')
        base_angular_velocity = kwargs.get('base_angular_velocity')
        joint_positions = kwargs.get('joint_positions')
        joint_velocities = kwargs.get('joint_velocities')
        joint_torques = kwargs.get('joint_torques')
        joint_targets = kwargs.get('joint_targets')
        if joint_positions is None and state is not None:
            if self.joint_limits_lower is not None:
                n = len(self.joint_limits_lower)
                if len(state) >= 2*n:
                    joint_positions = state[:n]
                    joint_velocities = state[n:2*n]
                if len(state) >= 7 + n:
                    base_position = state[:3]
                    base_orientation = state[3:7] # quat
        expl_crash = self._check_divergence(
            kwargs.get('joint_velocities'),
            kwargs.get('base_linear_velocity')
        )
        if expl_crash: return expl_crash
        nan_crash = self._check_nan(
            base_position, base_orientation,
            joint_positions, joint_velocities
        )
        if nan_crash: return nan_crash
        fall_crash = self._check_fall(base_position, base_orientation)
        if fall_crash: return fall_crash
        collision_crash = self._check_self_collision(info)
        if collision_crash: return collision_crash
        joint_crash = self._check_joint_limits(joint_positions)
        if joint_crash: return joint_crash
        vel_crash = self._check_velocities(
            joint_velocities, base_linear_velocity, base_angular_velocity
        )
        if vel_crash: return vel_crash
        torque_crash = self._check_torques(joint_torques)
        if torque_crash: return torque_crash
        tracking_crash = self._check_tracking(joint_positions, joint_targets)
        if tracking_crash: return tracking_crash
        return None

    def _create_crash(
        self,
        c_type: CrashType,
        msg: str,
        info: Dict,
        is_terminal: bool = True,
        signature: str = ""
    ) -> Crash:
        return Crash(
            type=c_type,
            message=msg,
            info=info,
            is_terminal=is_terminal,
            signature=signature
        )

    def check(
        self,
        base_position: Optional[np.ndarray] = None,
        base_orientation: Optional[np.ndarray] = None,
        base_linear_velocity: Optional[np.ndarray] = None,
        base_angular_velocity: Optional[np.ndarray] = None,
        joint_positions: Optional[np.ndarray] = None,
        joint_velocities: Optional[np.ndarray] = None,
        **kwargs
    ) -> Optional[Tuple[CrashType, str, Dict]]:
        """
        Returns:
            (CrashType, message, details) if crash detected, None otherwise
        """
        nan_result = self._check_nan(
            base_position, base_orientation,
            joint_positions, joint_velocities
        )
        if nan_result:
            return nan_result
        fall_result = self._check_fall(base_position, base_orientation)
        if fall_result:
            return fall_result
        joint_result = self._check_joint_limits(joint_positions)
        if joint_result:
            return joint_result
        vel_result = self._check_velocities(
            joint_velocities, base_linear_velocity, base_angular_velocity
        )
        if vel_result:
            return vel_result
        state_dict = {
            'base_position': base_position,
            'base_orientation': base_orientation,
            'base_linear_velocity': base_linear_velocity,
            'base_angular_velocity': base_angular_velocity,
            'joint_positions': joint_positions,
            'joint_velocities': joint_velocities,
            **kwargs
        }
        for detector in self._custom_detectors:
            result = detector(state_dict)
            if result:
                crash_type, message = result
                return (crash_type, message, {})
        return None

    def _check_divergence(
        self,
        joint_velocities: Optional[np.ndarray],
        base_linear_velocity: Optional[np.ndarray]
    ) -> Optional[Crash]:
        if not self.config.check_divergence:
            return None
        if joint_velocities is not None:
            max_vel = np.max(np.abs(joint_velocities))
            if max_vel > self.config.divergence_velocity_threshold:
                idx = np.argmax(np.abs(joint_velocities))
                return self._create_crash(
                    CrashType.DIVERGENCE,
                    f"Divergence detected! Joint {idx} velocity {max_vel:.1f} rad/s exceeds threshold",
                    {'joint': idx, 'value': max_vel},
                    # is_terminal=True,
                    is_terminal=False,
                    signature="divergence_joint_velocity"
                )
        if base_linear_velocity is not None:
            base_speed = np.linalg.norm(base_linear_velocity)
            if base_speed > self.config.divergence_base_velocity_threshold:
                return self._create_crash(
                    CrashType.DIVERGENCE,
                    f"Divergence detected! Base ejected at {base_speed:.1f} m/s",
                    {'velocity': base_speed},
                    # is_terminal=True,
                    is_terminal=False,
                    signature="divergence_base_ejection"
                )
        return None
    # def _check_nan(self, *arrays) -> Optional[Tuple[CrashType, str, Dict]]:

    def _check_nan(self, *arrays) -> Optional[Crash]:
        if not self.config.check_nan and not self.config.check_inf:
            return None
        for i, arr in enumerate(arrays):
            if arr is None: continue
            if self.config.check_nan and np.any(np.isnan(arr)):
                return self._create_crash(
                    CrashType.NAN,
                    "NaN detected",
                    {'array_idx': i},
                    is_terminal=True,
                    signature="nan_value"
                )
            if self.config.check_inf and np.any(np.isinf(arr)):
                return self._create_crash(
                    CrashType.NAN,
                    "Inf detected",
                    {'array_idx': i},
                    is_terminal=True,
                    signature="inf_value"
                )
        return None

    def _check_fall(
        self,
        base_position: Optional[np.ndarray],
        base_orientation: Optional[np.ndarray]
    ) -> Optional[Crash]:
        if base_position is None:
            return None
        height = base_position[2]
        if height < self.config.min_base_height:
            return self._create_crash(
                CrashType.FALL,
                f"Base height {height:.3f} < {self.config.min_base_height:.3f}",
                {'height': height},
                is_terminal=True,
                signature="fall_height_absolute"
            )
        if self._initial_base_height is not None:
            min_height = self._initial_base_height * self.config.min_base_height_ratio
            if height < min_height:
                return self._create_crash(
                    CrashType.FALL,
                    f"Base height {height:.3f} < {min_height:.3f} (ratio {self.config.min_base_height_ratio})",
                    {'height': height, 'initial': self._initial_base_height},
                    is_terminal=True,
                    signature="fall_height_relative"
                )
        if base_orientation is not None:
            roll, pitch = self._quat_to_roll_pitch(base_orientation)
            height_low = height < self.config.fall_height_joint_threshold
            if abs(pitch) > self.config.max_pitch:
                return self._create_crash(
                    CrashType.FALL,
                    f"Pitch {np.degrees(pitch):.1f}° exceeds hard limit ({np.degrees(self.config.max_pitch):.0f}°)",
                    {'pitch': pitch, 'height': height},
                    is_terminal=True,
                    signature="fall_pose_pitch"
                )
            if abs(roll) > self.config.max_roll:
                return self._create_crash(
                    CrashType.FALL,
                    f"Roll {np.degrees(roll):.1f}° exceeds hard limit ({np.degrees(self.config.max_roll):.0f}°)",
                    {'roll': roll, 'height': height},
                    is_terminal=True,
                    signature="fall_pose_roll"
                )
            if height_low:
                if abs(pitch) > self.config.max_pitch_with_height:
                    return self._create_crash(
                        CrashType.FALL,
                        f"Pitch {np.degrees(pitch):.1f}° with low height {height:.3f}m",
                        {'pitch': pitch, 'height': height},
                        is_terminal=True,
                        signature="fall_pose_pitch_height"
                    )
                if abs(roll) > self.config.max_roll_with_height:
                    return self._create_crash(
                        CrashType.FALL,
                        f"Roll {np.degrees(roll):.1f}° with low height {height:.3f}m",
                        {'roll': roll, 'height': height},
                        is_terminal=True,
                        signature="fall_pose_roll_height"
                    )
        return None

    def _check_joint_limits(
        self,
        joint_positions: Optional[np.ndarray]
    ) -> Optional[Tuple[CrashType, str, Dict]]:
        if joint_positions is None:
            return None
        if self.joint_limits_lower is None or self.joint_limits_upper is None:
            return None
        margin = self.config.joint_limit_margin
        lower_violation = joint_positions < (self.joint_limits_lower - margin)
        upper_violation = joint_positions > (self.joint_limits_upper + margin)
        if np.any(lower_violation):
            idx = np.where(lower_violation)[0][0]
            return self._create_crash(
                CrashType.JOINT_LIMIT,
                f"Joint {idx} below lower limit {self.joint_limits_lower[idx]:.3f}",
                {'joint': idx, 'value': joint_positions[idx]},
                is_terminal=False,
                signature=f"joint_limit_lower_{idx}"
            )
        if np.any(upper_violation):
            idx = np.where(upper_violation)[0][0]
            return self._create_crash(
                CrashType.JOINT_LIMIT,
                f"Joint {idx} above upper limit {self.joint_limits_upper[idx]:.3f}",
                {'joint': idx, 'value': joint_positions[idx]},
                is_terminal=False,
                signature=f"joint_limit_upper_{idx}"
            )
        return None

    def _check_velocities(
        self,
        joint_velocities: Optional[np.ndarray],
        base_linear_velocity: Optional[np.ndarray],
        base_angular_velocity: Optional[np.ndarray]
    ) -> Optional[Tuple[CrashType, str, Dict]]:
        if joint_velocities is not None:
            if self.velocity_limits is not None:
                violation = np.abs(joint_velocities) > self.velocity_limits
                if np.any(violation):
                    idx = np.where(violation)[0][0]
                    return self._create_crash(
                        CrashType.VELOCITY_LIMIT,
                        f"Joint {idx} vel {joint_velocities[idx]:.1f} > lim {self.velocity_limits[idx]:.1f}",
                        {'joint': idx, 'value': joint_velocities[idx]},
                        is_terminal=False,
                        signature=f"velocity_limit_joint_{idx}"
                    )
            else:
                max_vel = np.max(np.abs(joint_velocities))
                if max_vel > self.config.max_joint_velocity:
                    idx = np.argmax(np.abs(joint_velocities))
                    return self._create_crash(
                        CrashType.VELOCITY_LIMIT,
                        f"Joint {idx} vel {max_vel:.1f} > global lim",
                        {'joint': idx, 'value': max_vel},
                        is_terminal=False,
                        signature=f"velocity_limit_joint_{idx}"
                    )
        if base_linear_velocity is not None:
            speed = np.linalg.norm(base_linear_velocity)
            if speed > self.config.max_base_linear_velocity:
                return self._create_crash(
                    CrashType.VELOCITY_LIMIT,
                    f"Base linear vel {speed:.1f} > lim",
                    {'velocity': speed},
                    is_terminal=False,
                    signature="velocity_limit_base_linear"
                )
        if base_angular_velocity is not None:
            ang_speed = np.linalg.norm(base_angular_velocity)
            if ang_speed > self.config.max_base_angular_velocity:
                return self._create_crash(
                    CrashType.VELOCITY_LIMIT,
                    f"Base angular velocity {ang_speed:.2f} > lim",
                    {'angular_velocity': ang_speed},
                    is_terminal=False,
                    signature="velocity_limit_base_angular"
                )
        return None

    def _check_self_collision(self, info: Optional[Dict]) -> Optional[Crash]:
        if not self.config.check_self_collision or info is None:
            return None
        collisions = info.get('collisions', [])
        if collisions:
            body1, body2 = collisions[0]
            msg = f"Self-collision detected between {body1} and {body2}"
            if not ((body1 == 'world' and body2 == 'left_ankle_roll_link') or (body1 == 'world' and body2 == 'right_ankle_roll_link')):
                return self._create_crash(
                    CrashType.SELF_COLLISION,
                    msg,
                    {'pair': (body1, body2), 'all_collisions': collisions},
                    is_terminal=False,
                    signature=f"self_collision_{body1}_{body2}"
                )
        return None

    def _check_torques(self, joint_torques: Optional[np.ndarray]) -> Optional[Crash]:
        if not self.config.check_torque_limit or joint_torques is None or self.torque_limits is None:
            return None
        limits = self.torque_limits + 1e-6
        usage = np.abs(joint_torques) / limits
        if np.any(usage > self.config.torque_limit_ratio):
            idx = np.argmax(usage)
            val = joint_torques[idx]
            lim = self.torque_limits[idx]
            msg = f"Joint {idx} torque {val:.1f}Nm exceeds limit {lim:.1f}Nm ({usage[idx]*100:.1f}%)"
            return self._create_crash(
                CrashType.TORQUE_LIMIT,
                msg,
                {'joint': idx, 'torque': val, 'limit': lim},
                is_terminal=False,
                signature=f"torque_limit_joint_{idx}"
            )
        return None

    def _check_tracking(self, current_pos: Optional[np.ndarray], target_pos: Optional[np.ndarray]) -> Optional[Crash]:
        if not self.config.check_tracking_error or current_pos is None or target_pos is None:
            return None
        error = np.abs(current_pos - target_pos)
        if np.any(error > self.config.max_tracking_error):
            idx = np.argmax(error)
            msg = f"Joint {idx} tracking error {error[idx]:.3f} rad > {self.config.max_tracking_error}"
            return self._create_crash(
                CrashType.TRACKING_ERROR,
                msg,
                {'joint': idx, 'error': error[idx], 'target': target_pos[idx], 'current': current_pos[idx]},
                is_terminal=False,
                signature=f"tracking_error_joint_{idx}"
            )
        return None

    @staticmethod
    def _quat_to_roll_pitch(quat: np.ndarray) -> Tuple[float, float]:
        if len(quat) != 4:
            return 0.0, 0.0
        w, x, y, z = quat
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)
        else:
            pitch = np.arcsin(sinp)
        return roll, pitch

def create_detector_from_config(
    fuzzer_config: FuzzerConfig,
    robot_config: Optional[Any] = None,
    executor=None,
) -> CrashDetector:
    """───────────────────────────────────"""
    detector_config = DetectorConfig(
        min_base_height=fuzzer_config.min_base_height,
        max_joint_velocity=fuzzer_config.max_joint_velocity,
        max_base_linear_velocity=fuzzer_config.max_base_velocity,
        check_self_collision=True,
        check_torque_limit=True,
        check_tracking_error=False,
        check_divergence=True
    )
    detector = CrashDetector(config=detector_config)
    joint_lower = None
    joint_upper = None
    velocity_lim = None
    torque_lim = None
    if robot_config is not None:
        if hasattr(robot_config, 'joint_limits_lower') and robot_config.joint_limits_lower is not None:
            joint_lower = robot_config.joint_limits_lower
            joint_upper = robot_config.joint_limits_upper
        if hasattr(robot_config, 'velocity_limits') and robot_config.velocity_limits is not None:
            velocity_lim = robot_config.velocity_limits
        if hasattr(robot_config, 'torque_limits') and robot_config.torque_limits is not None:
            torque_lim = robot_config.torque_limits
    if executor is not None and executor.model is not None:
        model = executor.model
        n = executor.config.num_joints
        jmap = getattr(executor.config.control, 'joint_ids_map', None)
        if jmap is not None:
            jmap = np.asarray(jmap, dtype=np.int32)
        if joint_lower is None:
            try:
                free_jnts = 1
                sdk_lower = model.jnt_range[free_jnts:free_jnts+n, 0].copy()
                sdk_upper = model.jnt_range[free_jnts:free_jnts+n, 1].copy()
                if np.allclose(sdk_lower, 0) and np.allclose(sdk_upper, 0):
                    sdk_lower = np.full(n, -10.0)
                    sdk_upper = np.full(n,  10.0)
                if jmap is not None:
                    joint_lower = sdk_lower[jmap]
                    joint_upper = sdk_upper[jmap]
                else:
                    joint_lower = sdk_lower
                    joint_upper = sdk_upper
            except Exception as e:
                logger.warning(f"Failed to read joint limits from model: {e}")
        if torque_lim is None:
            try:
                if hasattr(model, 'actuator_forcerange') and model.actuator_forcerange.size >= 2*n:
                    forcerange = model.actuator_forcerange.reshape(-1, 2)
                    sdk_torque = np.abs(forcerange[:n, 1])
                    if jmap is not None:
                        torque_lim = sdk_torque[jmap]
                    else:
                        torque_lim = sdk_torque
            except Exception as e:
                logger.warning(f"Failed to read torque limits from model: {e}")
    if joint_lower is None:
        joint_lower = np.full(n, -10.0, dtype=np.float32)
        joint_upper = np.full(n,  10.0, dtype=np.float32)
    if velocity_lim is None:
        velocity_lim = np.full(n, detector_config.max_joint_velocity, dtype=np.float32)
    if torque_lim is None:
        torque_lim = np.full(n, 120.0, dtype=np.float32)
    detector.set_reference(
        joint_limits_lower=joint_lower,
        joint_limits_upper=joint_upper,
        velocity_limits=velocity_lim,
        torque_limits=torque_lim,
    )
    return detector
