"""Robot configuration parser.

Reads a flat YAML config and builds the components needed by the fuzzer:
an ExecutorConfig adapter, an observation builder, an MCASS RobotConfig,
and the loaded policy network.

Example:
    from robot_config_parser import build_fuzzer_components, inject_components_into_fuzzer
    components = build_fuzzer_components(args.config, policy_path=args.policy)
    executor.load_from_config(components.executor_config, render=args.render)
    fuzzer.set_executor(executor)
    inject_components_into_fuzzer(fuzzer, components)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

import sys
sys.path.insert(0, str(Path(__file__).parent))

from physfuzz.utils import get_logger
from physfuzz.mcass.types import RobotConfig as MCASSRobotConfig

from physfuzz.executor.observation import (
    DynamicObservationBuilder,
    DynamicObservationConfig,
    StateParser,
    create_g1_12dof_obs_config,
    create_g1_29dof_obs_config,
    create_g1_mjlab_obs_config,
)

_JOINT_LIMITS_DB: Dict[int, Dict[str, np.ndarray]] = {
    12: {
        "lower": np.array([
            -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618,
            -2.50307, -2.9671, -2.7567, -0.087267, -0.87267, -0.2618,
        ], dtype=np.float32),
        "upper": np.array([
             2.8798,  2.9671,  2.7576,  2.8798,  0.5236,  0.2618,
             2.8798,  0.5236,  2.7576,  2.8798,  0.5236,  0.2618,
        ], dtype=np.float32),
    },
    29: {
        "lower": np.array([
            -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618,
            -2.50307, -2.9671, -2.7567, -0.087267, -0.87267, -0.2618,
            -2.618, -0.52, -0.52,
            -3.0892, -1.5882, -2.618, -1.0472, -1.972222054, -1.614429558, -1.614429558,
            -3.0892, -2.2515, -2.618, -1.0472, -1.972222054, -1.614429558, -1.614429558,
        ], dtype=np.float32),
        "upper": np.array([
             2.8798,  2.9671,  2.7576,  2.8798,  0.5236,  0.2618,
             2.8798,  0.5236,  2.7576,  2.8798,  0.5236,  0.2618,
             2.618, 0.52, 0.52,
             2.6704,  2.2515,  2.618,  2.0944,  1.972222054, 1.614429558, 1.614429558,
             2.6704,  1.5882,  2.618,  2.0944,  1.972222054, 1.614429558, 1.614429558,
        ], dtype=np.float32),
    },
}

# SDK_TO_POLICY[policy_i] = mujoco_sdk_i
# POLICY_TO_SDK[policy_i] = sdk_i
_SDK_TO_POLICY_29 = np.array([
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22,
    4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28
], dtype=np.int32)

_POLICY_TO_SDK_29 = np.array([
    0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19,
    21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28
], dtype=np.int32)

_DEFAULT_ANGLES_POLICY_29 = np.array([
    -0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3,
     0.3, -0.2, -0.2, 0.25, -0.25, 0.0, 0.0, 0.0, 0.0, 0.97, 0.97,
     0.15, -0.15, 0.0, 0.0, 0.0, 0.0
], dtype=np.float32)

@dataclass
class RobotProfile:
    num_actions: int
    num_obs: int
    config_path: str
    policy_path: str
    xml_path: str
    simulation_duration: float
    simulation_dt: float
    control_decimation: int
    kps: np.ndarray
    kds: np.ndarray
    ang_vel_scale: float
    dof_vel_scale: float
    action_scale: float
    cmd_init: np.ndarray
    default_joint_pos: np.ndarray
    default_joint_pos_mujoco: np.ndarray
    joint_limits_lower: np.ndarray
    joint_limits_upper: np.ndarray
    velocity_limits: Optional[np.ndarray] = None
    torque_limits: Optional[np.ndarray] = None
    joint_ids_map: Optional[np.ndarray] = None
    history_length: int = 1
    obs_config: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    @property
    def control_dt(self) -> float:
        return self.simulation_dt * self.control_decimation

    @property
    def control_freq(self) -> float:
        return 1.0 / self.control_dt

    def summary(self) -> str:
        lines = [
            "RobotProfile",
            f"  DoF        : {self.num_actions}",
            f"  Obs dim    : {self.num_obs}",
            f"  Ctrl Hz    : {self.control_freq:.0f}",
            f"  Policy     : {Path(self.policy_path).name}",
            f"  XML        : {Path(self.xml_path).name}",
            f"  Mapping    : {'SDK_TO_POLICY (29-DoF)' if self.joint_ids_map is not None else 'None'}",
            f"  History    : {self.history_length}",
        ]
        return "\n".join(lines)

# Builds the SimpleNamespace consumed by MuJoCoExecutor.load_from_config.
# Required fields:
#   config.xml_path
#   config.policy_path
#   config.num_joints                       = num_actions
#   config.cmd_init
#   config.observations                     = obs_config (None -> auto)
#   config.simulation.dt
#   config.simulation.control_dt
#   config.simulation.control_decimation
#   config.simulation.duration
#   config.control.kps
#   config.control.kds
def build_executor_config(profile: RobotProfile) -> SimpleNamespace:
    n = profile.num_actions
    obs_mode = profile.extra.get("obs_mode", "auto")
    logger = get_logger("ConfigParser")
    logger.debug(f"build_executor_config: obs_mode={obs_mode!r}, extra keys={list(profile.extra.keys())}")
    if obs_mode == "mjlab" and "action_scale_vec" in profile.extra:
        action_scale_vec = profile.extra["action_scale_vec"].copy()
    else:
        action_scale_vec = np.full(n, profile.action_scale, dtype=np.float32)
    sim = SimpleNamespace(
        dt=profile.simulation_dt,
        control_dt=profile.control_dt,
        control_decimation=profile.control_decimation,
        duration=profile.simulation_duration,
    )
    ctrl = SimpleNamespace(
        default_joint_pos=profile.default_joint_pos.copy(),
        joint_ids_map=(
            profile.joint_ids_map.tolist()
            if profile.joint_ids_map is not None else None
        ),
        kps=profile.kps.copy(),
        kds=profile.kds.copy(),
        action_scale=action_scale_vec,
        action_offset=None,
        torque_limits=None,
    )
    cfg = SimpleNamespace(
        xml_path=profile.xml_path,
        policy_path=profile.policy_path,
        num_joints=n,
        cmd_init=profile.cmd_init.copy(),
        observations=profile.obs_config,
        obs_mode=obs_mode,
        simulation=sim,
        control=ctrl,
    )
    return cfg

def parse_robot_config(config_path: str, base_dir: Optional[str] = None) -> RobotProfile:
    """
    Parameters
    ----------
    config_path : str
    base_dir : str, optional
    """
    logger = get_logger("ConfigParser")
    config_path = str(Path(config_path).resolve())
    if base_dir is None:
        base_dir = str(Path(config_path).parent)
    logger.info(f"Parsing config: {config_path}")
    with open(config_path, "r") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)
    def _resolve(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(base_dir, p)
    policy_path = _resolve(raw["policy_path"])
    xml_path    = _resolve(raw["xml_path"])
    num_actions = int(raw["num_actions"])
    num_obs     = int(raw["num_obs"])
    sim_duration       = float(raw.get("simulation_duration", 60.0))
    sim_dt             = float(raw.get("simulation_dt", 0.002))
    control_decimation = int(raw.get("control_decimation", 10))
    kps = np.array(raw["kps"], dtype=np.float32)
    kds = np.array(raw["kds"], dtype=np.float32)
    if len(kps) != num_actions:
        raise ValueError(f"kps length ({len(kps)}) != num_actions ({num_actions})")
    if len(kds) != num_actions:
        raise ValueError(f"kds length ({len(kds)}) != num_actions ({num_actions})")
    ang_vel_scale = float(raw.get("ang_vel_scale", 0.25))
    dof_vel_scale = float(raw.get("dof_vel_scale", 0.05))
    action_scale  = float(raw.get("action_scale", 0.25))
    cmd_init      = np.array(raw.get("cmd_init", [1.0, 0.0, 0.0]), dtype=np.float32)
    history_length = int(raw.get("history_length", 1))
    joint_ids_map: Optional[np.ndarray] = None
    obs_mode = raw.get("obs_mode", "auto")
    if obs_mode == "mjlab":
        # unitree_rl_mjlab: identity map, SDK order = policy order
        if "default_joint_pos" not in raw:
            raise KeyError(f"'default_joint_pos' required for mjlab config: {config_path}")
        default_joint_pos        = np.array(raw["default_joint_pos"], dtype=np.float32)
        default_joint_pos_mujoco = default_joint_pos.copy()
        joint_ids_map            = None   # identity
        # action_scale is per-joint vector
        action_scale_vec = np.array(raw["action_scale_vec"], dtype=np.float32)
        action_scale     = float(action_scale_vec.mean())  # scalar fallback for compat
        logger.info("mjlab: identity joint map, per-joint action_scale_vec.")
    elif num_actions == 29:
        joint_ids_map             = _SDK_TO_POLICY_29.copy()
        if "default_joint_pos" in raw:
            yaml_defaults_sdk    = np.array(raw["default_joint_pos"], dtype=np.float32)
            if len(yaml_defaults_sdk) != 29:
                raise ValueError(
                    f"default_joint_pos length {len(yaml_defaults_sdk)} != 29"
                )
            default_joint_pos        = yaml_defaults_sdk[_SDK_TO_POLICY_29]
            default_joint_pos_mujoco = yaml_defaults_sdk
            logger.info("29-DoF: default_joint_pos read from YAML (SDK order) → converted to policy order.")
        else:
            default_joint_pos        = _DEFAULT_ANGLES_POLICY_29.copy()
            default_joint_pos_mujoco = _DEFAULT_ANGLES_POLICY_29[_POLICY_TO_SDK_29].copy()
            logger.info("29-DoF: no default_joint_pos in YAML, using built-in fallback (policy order).")
        # --- kps / kds ---
        # policy[i] = sdk[SDK_TO_POLICY[i]]
        kps = kps[_SDK_TO_POLICY_29]
        kds = kds[_SDK_TO_POLICY_29]
        logger.info("29-DoF: kps/kds reordered SDK→policy via SDK_TO_POLICY.")
    elif num_actions == 12:
        if "default_angles" not in raw:
            raise KeyError(f"'default_angles' required for 12-DoF config: {config_path}")
        default_joint_pos        = np.array(raw["default_angles"], dtype=np.float32)
        default_joint_pos_mujoco = default_joint_pos.copy()
        logger.info("12-DoF: no joint mapping, default_angles from config.")
    else:
        if "default_angles" not in raw:
            raise KeyError(f"'default_angles' required for {num_actions}-DoF: {config_path}")
        default_joint_pos        = np.array(raw["default_angles"], dtype=np.float32)
        default_joint_pos_mujoco = default_joint_pos.copy()
        if "sdk_to_policy" in raw:
            joint_ids_map = np.array(raw["sdk_to_policy"], dtype=np.int32)
            logger.info(f"Custom joint mapping (sdk_to_policy) for {num_actions}-DoF.")
        else:
            logger.warning(
                f"No joint mapping for {num_actions}-DoF; add 'sdk_to_policy' if needed."
            )
    if num_actions in _JOINT_LIMITS_DB:
        limits = _JOINT_LIMITS_DB[num_actions]
        joint_limits_lower_sdk = limits["lower"].copy()
        joint_limits_upper_sdk = limits["upper"].copy()
        if num_actions == 29 and obs_mode != "mjlab":
            joint_limits_lower = joint_limits_lower_sdk[_SDK_TO_POLICY_29]
            joint_limits_upper = joint_limits_upper_sdk[_SDK_TO_POLICY_29]
            logger.info("29-DoF: joint_limits reordered SDK→policy via SDK_TO_POLICY.")
        else:
            joint_limits_lower = joint_limits_lower_sdk
            joint_limits_upper = joint_limits_upper_sdk
    else:
        logger.warning(f"No limit data for {num_actions}-DoF; using ±10 rad fallback.")
        joint_limits_lower = -10.0 * np.ones(num_actions, dtype=np.float32)
        joint_limits_upper =  10.0 * np.ones(num_actions, dtype=np.float32)
    if "velocity_limits" in raw:
        vel_lim_sdk = np.array(raw["velocity_limits"], dtype=np.float32)
        if len(vel_lim_sdk) != num_actions:
            raise ValueError(f"velocity_limits length {len(vel_lim_sdk)} != {num_actions}")
        if num_actions == 29:
            vel_lim = vel_lim_sdk[_SDK_TO_POLICY_29]
            logger.info("29-DoF: velocity_limits reordered SDK→policy via SDK_TO_POLICY.")
        else:
            vel_lim = vel_lim_sdk
    else:
        vel_lim = 20.0 * np.ones(num_actions, dtype=np.float32)
        logger.info(f"Using default velocity limits: {vel_lim[0]} rad/s for all joints")
    if "torque_limits" in raw:
        tor_lim_sdk = np.array(raw["torque_limits"], dtype=np.float32)
        if len(tor_lim_sdk) != num_actions:
            raise ValueError(f"torque_limits length {len(tor_lim_sdk)} != {num_actions}")
        if num_actions == 29:
            tor_lim = tor_lim_sdk[_SDK_TO_POLICY_29]
            logger.info("29-DoF: torque_limits reordered SDK→policy via SDK_TO_POLICY.")
        else:
            tor_lim = tor_lim_sdk
    else:
        tor_lim = 120.0 * np.ones(num_actions, dtype=np.float32)
        logger.info(f"Using default torque limits: {tor_lim[0]} Nm for all joints")
    if obs_mode == "mjlab":
        obs_config = None
    elif num_actions in (12, 29):
        obs_config = None
        if "observation" in raw:
            logger.info(
                f"29/12-DoF: ignoring YAML 'observation:' section; "
                "using validated preset instead (matches deploy_mujoco_29.py)."
            )
    else:
        obs_config = raw.get("observation", None)
    known_keys = {
        "policy_path", "xml_path", "simulation_duration", "simulation_dt",
        "control_decimation", "kps", "kds", "ang_vel_scale", "dof_vel_scale",
        "action_scale", "cmd_init", "num_actions", "num_obs", "history_length",
        "default_angles", "sdk_to_policy", "observation", "dof_pos_scale", "cmd_scale",
        "obs_mode", "action_scale_vec", "default_joint_pos", "gait_period",
    }
    extra = {k: v for k, v in raw.items() if k not in known_keys}
    extra["obs_mode"] = obs_mode
    if obs_mode == "mjlab":
        extra["action_scale_vec"] = action_scale_vec
        extra["gait_period"] = float(raw.get("gait_period", 0.6))
    profile = RobotProfile(
        num_actions=num_actions,
        num_obs=num_obs,
        config_path=config_path,
        policy_path=policy_path,
        xml_path=xml_path,
        simulation_duration=sim_duration,
        simulation_dt=sim_dt,
        control_decimation=control_decimation,
        kps=kps,
        kds=kds,
        ang_vel_scale=ang_vel_scale,
        dof_vel_scale=dof_vel_scale,
        action_scale=action_scale,
        cmd_init=cmd_init,
        default_joint_pos=default_joint_pos,
        default_joint_pos_mujoco=default_joint_pos_mujoco,
        joint_limits_lower=joint_limits_lower,
        joint_limits_upper=joint_limits_upper,
        velocity_limits=vel_lim,
        torque_limits=tor_lim,
        joint_ids_map=joint_ids_map,
        history_length=history_length,
        obs_config=obs_config,
        extra=extra,
    )
    # logger.info(f"\n{profile.summary()}")
    return profile

def build_obs_builder(profile: RobotProfile) -> DynamicObservationBuilder:
    logger = get_logger("ConfigParser")
    joint_ids_map_list: Optional[List[int]] = (
        profile.joint_ids_map.tolist()
        if profile.joint_ids_map is not None else None
    )
    if profile.obs_config is not None:
        logger.info("obs_builder: from YAML 'observation:' section.")
        obs_dyn_config = DynamicObservationConfig.from_dict(
            profile.obs_config, profile.num_actions
        )
    elif profile.extra.get("obs_mode") == "mjlab":
        logger.info("obs_builder: G1-mjlab preset (98-dim, no history, gait_phase).")
        obs_dyn_config = create_g1_mjlab_obs_config()
    elif profile.num_actions == 12:
        logger.info("obs_builder: G1-12DoF preset.")
        obs_dyn_config = create_g1_12dof_obs_config()
    elif profile.num_actions == 29:
        logger.info("obs_builder: G1-29DoF preset (history=5).")
        obs_dyn_config = create_g1_29dof_obs_config()
    else:
        raise ValueError(
            f"Cannot auto-build obs config for {profile.num_actions}-DoF. "
            "Add an 'observation:' section to your YAML config."
        )
    computed_dim = obs_dyn_config.total_dim
    if computed_dim != profile.num_obs:
        logger.warning(
            f"Obs dim mismatch: computed={computed_dim}, config.num_obs={profile.num_obs}. "
            f"Using computed ({computed_dim})."
        )
    state_parser = StateParser(
        num_joints=profile.num_actions,
        joint_ids_map=joint_ids_map_list,
    )
    return DynamicObservationBuilder(
        config=obs_dyn_config,
        state_parser=state_parser,
        default_joint_pos=profile.default_joint_pos,
    )

def build_mcass_robot_config(profile: RobotProfile) -> MCASSRobotConfig:
    n = profile.num_actions
    return MCASSRobotConfig(
        num_joints=n,
        joint_limits_lower=profile.joint_limits_lower,
        joint_limits_upper=profile.joint_limits_upper,
        velocity_limits=profile.velocity_limits,
        torque_limits=profile.torque_limits,
        default_pose=profile.default_joint_pos,
    )

def load_policy(policy_path: str, device: str = "cpu"):
    logger = get_logger("ConfigParser")
    logger.info(f"Loading policy: {policy_path}")
    try:
        policy = torch.jit.load(policy_path, map_location=device)
        policy.eval()
        logger.info("Policy loaded as TorchScript/JIT.")
        return policy
    except Exception as e_jit:
        logger.warning(f"JIT load failed ({e_jit}). Trying torch.load ...")
    try:
        ckpt = torch.load(policy_path, map_location=device)
        if isinstance(ckpt, dict):
            raise NotImplementedError(
                "Policy is a state_dict. Export with torch.jit.script() / trace()."
            )
        ckpt.eval()
        return ckpt
    except NotImplementedError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to load policy from {policy_path}: {e}") from e

class PolicyWrapper:
    def __init__(self, policy_net, device: str = "cpu"):
        self.policy = policy_net.to(device)
        self.device = device

    def __call__(self, obs_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_np).float().to(self.device)
            if obs_t.ndim == 1:
                obs_t = obs_t.unsqueeze(0)
            return self.policy(obs_t).cpu().numpy().flatten()

@dataclass
class FuzzerComponents:
    profile:         RobotProfile
    executor_config: SimpleNamespace
    obs_builder:     DynamicObservationBuilder
    mcass_config:    MCASSRobotConfig
    raw_policy:      Any
    policy_wrapper:  PolicyWrapper
    device:          str

def build_fuzzer_components(
    config_path: str,
    base_dir:    Optional[str] = None,
    policy_path: Optional[str] = None,
    device:      str = "auto",
) -> FuzzerComponents:
    """
    Parameters
    ----------
    config_path : str
    base_dir : str, optional
    policy_path : str, optional
    device : str
        'cpu' | 'cuda' | 'auto'
    """
    logger = get_logger("ConfigParser")
    profile = parse_robot_config(config_path, base_dir=base_dir)
    if policy_path is not None:
        profile.policy_path = policy_path
        logger.info(f"Policy path overridden: {policy_path}")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    executor_config = build_executor_config(profile)
    obs_builder     = build_obs_builder(profile)
    mcass_config    = build_mcass_robot_config(profile)
    raw_policy      = load_policy(profile.policy_path, device=device)
    policy_wrapper  = PolicyWrapper(raw_policy, device=device)
    logger.info(
        f"FuzzerComponents ready — "
        f"obs_dim={obs_builder.obs_dim}, "
        f"joints={profile.num_actions}, "
        f"device={device}"
    )
    return FuzzerComponents(
        profile=profile,
        executor_config=executor_config,
        obs_builder=obs_builder,
        mcass_config=mcass_config,
        raw_policy=raw_policy,
        policy_wrapper=policy_wrapper,
        device=device,
    )

def inject_components_into_fuzzer(fuzzer, components: FuzzerComponents) -> None:
    fuzzer.set_policy(components.policy_wrapper)
    fuzzer.set_raw_policy(components.raw_policy)
    fuzzer.set_robot_config(components.mcass_config)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="PhysFuzz Config Parser - Self Test")
    ap.add_argument("config", type=str, help="Path to flat-YAML config file")
    ap.add_argument("--policy", type=str, default=None)
    ap.add_argument("--no-policy", action="store_true")
    args = ap.parse_args()
    from physfuzz.utils import setup_logger
    setup_logger(".", debug=True)
    profile = parse_robot_config(args.config)
    print("\n" + "=" * 60)
    print(profile.summary())
    exec_cfg = build_executor_config(profile)
    print(f"\nExecutorConfig adapter:")
    print(f"  xml_path           = {exec_cfg.xml_path}")
    print(f"  num_joints         = {exec_cfg.num_joints}")
    print(f"  sim.dt             = {exec_cfg.simulation.dt}")
    print(f"  sim.control_dt     = {exec_cfg.simulation.control_dt:.4f}")
    print(f"  ctrl.action_scale  = {exec_cfg.control.action_scale[0]}")
    jm = exec_cfg.control.joint_ids_map
    print(f"  ctrl.joint_ids_map = {jm[:6] if jm else None} ...")
    obs = build_obs_builder(profile)
    print(f"\nObs builder (dim={obs.obs_dim}):")
    for name, info in obs.get_term_info().items():
        print(f"  {name:25s} {info['dim']}×{info['history_length']}={info['total_dim']}"
              f"  @{info['offset']}")
    mcass = build_mcass_robot_config(profile)
    print(f"\nMCASS: joints={mcass.num_joints}  vel_lim={mcass.velocity_limits[0]}"
          f"  tau_lim={mcass.torque_limits[0]}")
    if not args.no_policy:
        try:
            rp = load_policy(args.policy or profile.policy_path)
            print(f"\nPolicy: {type(rp).__name__}  OK")
        except Exception as e:
            print(f"\nPolicy load skipped: {e}")
