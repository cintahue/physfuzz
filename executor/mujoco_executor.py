import time
import numpy as np
import mujoco
import mujoco.viewer
from typing import Optional, Tuple, Dict, Any, List, Callable
from pathlib import Path
import threading
from dataclasses import dataclass
from collections import deque

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None

from .types import (
    ModelInfo, StepResult, TrajectoryFrame, Trajectory,
    ExecutorState, G1_JOINT_NAMES_12DOF, G1_JOINT_NAMES_29DOF, get_g1_joint_names
)
from .config import ExecutorConfig, load_config
from .observation import (
    DynamicObservationBuilder, DynamicObservationConfig,
    StateParser, create_observation_builder
)
from physfuzz.utils import get_logger

logger = get_logger("Mujoco_Executor")

def pd_control(
    target_q: np.ndarray,
    q: np.ndarray,
    kp: np.ndarray,
    target_dq: np.ndarray,
    dq: np.ndarray,
    kd: np.ndarray,
    torque_limits: Optional[np.ndarray] = None
) -> np.ndarray:
    tau = (target_q - q) * kp + (target_dq - dq) * kd
    if torque_limits is not None:
        return np.clip(tau, -torque_limits, torque_limits)
    return tau

@dataclass
class ConsistencyMetrics:
    nan: bool
    base_ok: bool
    foot_ok: bool
    penetration_ok: bool
    contact_exploded: bool
    stable_now: bool
    base_z: float
    base_vz: float
    base_w_norm: float
    foot_heights: Tuple[float, float]
    min_penetration: float
    max_tau: float
    flags: str

def _load_torchscript_to_cpu(policy_path: str):
    import torch
    policy = torch.jit.load(policy_path, map_location='cpu')
    cuda_params = []
    try:
        for name, p in policy.named_parameters():
            if p.device.type != 'cpu':
                cuda_params.append(f"parameter '{name}' on {p.device}")
    except Exception:
        pass
    try:
        for name, b in policy.named_buffers():
            if b.device.type != 'cpu':
                cuda_params.append(f"buffer '{name}' on {b.device}")
    except Exception:
        pass
    if cuda_params:
        import torch
        obs_dim = None
        try:
            for dim in [47, 48, 65, 235, 47*5]:
                try:
                    with torch.no_grad():
                        policy(torch.zeros(1, dim))
                    obs_dim = dim
                    break
                except RuntimeError as e:
                    if 'device' in str(e).lower() or 'cuda' in str(e).lower():
                        raise
        except RuntimeError as e:
            if 'cuda' in str(e).lower() or 'device' in str(e).lower():
                raise RuntimeError(
                    f"\n\n{'='*70}\n"
                    f"Policy contains CUDA tensors that cannot be migrated at runtime.\n"
                    f"Root cause: LSTM _flat_weights are cuDNN internal structures,\n"
                    f"  not accessible via Python-level .cpu() or map_location.\n"
                    f"\nFIX: Run the conversion script ONCE on a machine with GPU:\n"
                    f"  python convert_policy_to_cpu.py \\\n"
                    f"       --input  {policy_path} \\\n"
                    f"       --output {policy_path.replace('.pt', '_cpu.pt')}\n"
                    f"\nThen update your config to point to the _cpu.pt file.\n"
                    f"{'='*70}"
                ) from e
    return policy

class MuJoCoExecutor:
    _instance: Optional['MuJoCoExecutor'] = None
    _lock = threading.Lock()
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, '_initialized') and self._initialized:
            return
        # MuJoCo
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        # Policy
        self.policy = None
        self.config: Optional[ExecutorConfig] = None
        self.obs_builder: Optional[DynamicObservationBuilder] = None
        self.model_info: Optional[ModelInfo] = None
        self._state = ExecutorState.IDLE
        self._step_counter = 0
        self._sim_time = 0.0
        self._target_dof_pos: Optional[np.ndarray] = None
        self._last_action: Optional[np.ndarray] = None
        self._cmd: Optional[np.ndarray] = None
        self._current_trajectory: Optional[Trajectory] = None
        self._recording = False
        self._last_target_pos = None
        self._injection_pending = False
        self._injection_qpos: Optional[np.ndarray] = None
        self._injection_qvel: Optional[np.ndarray] = None
        # key: q.tobytes(), value: base_z float
        self._align_base_cache: dict = {}
        self._align_base_cache_maxsize: int = 256
        self.viewer = None
        self._render_enabled = False
        self._viewer_thread: Optional[threading.Thread] = None
        self._viewer_lock = threading.Lock()
        #   [(arm_body_id, arm_r, torso_body_id, torso_r, clearance), ...]
        self._arm_torso_pairs: list = []
        self._leg_self_pairs: list = []
        self._obs_tensor_cache: Optional['torch.Tensor'] = None  # shape (1, obs_dim)
        self._obs_noise_std: float = 0.0
        self._ground_geom_ids: Optional[set] = None
        self._qpos_out: Optional[np.ndarray] = None  # shape (nq,) float64
        self._qvel_out: Optional[np.ndarray] = None  # shape (nv,) float64
        self._initialized = True

    @classmethod
    def get_instance(cls) -> 'MuJoCoExecutor':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls):
        with cls._lock:
            if cls._instance is not None:
                cls._instance._cleanup()
            cls._instance = None

    def load_config(self, config_path: str, base_dir: Optional[str] = None):
        self.config = load_config(config_path, base_dir)
        self._init_from_config()

    def load_from_config(self, config: ExecutorConfig, render: bool = False):
        self.config = config
        self._render_enabled = render
        self._init_from_config()

    def _init_from_config(self):
        config = self.config
        if not Path(config.xml_path).exists():
            raise FileNotFoundError(f"MuJoCo XML not found: {config.xml_path}")
        self.model = mujoco.MjModel.from_xml_path(config.xml_path)
        self.data = mujoco.MjData(self.model)
        if self._render_enabled:
            logger.info("[Executor] Launching MuJoCo Viewer (step-aligned sync mode)...")
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer_thread = None
        self.model.opt.timestep = config.simulation.dt
        self.model_info = self._extract_model_info()
        self._load_policy(config.policy_path)
        logger.debug(f"obs config dict: {config.observations}\ndefault joint pos: {config.control.default_joint_pos}\njoint ids map: {config.control.joint_ids_map}")
        obs_mode = getattr(config, 'obs_mode', 'auto')
        obs_type = obs_mode if obs_mode in ('g1_mjlab', 'g1_12dof', 'g1_29dof') else (
            'g1_mjlab' if obs_mode == 'mjlab' else 'auto'
        )
        logger.debug(f"obs_mode={obs_mode!r}  →  obs_type={obs_type!r}")
        self.obs_builder = create_observation_builder(
            obs_type=obs_type,
            num_joints=config.num_joints,
            obs_config_dict=config.observations,
            default_joint_pos=config.control.default_joint_pos,
            joint_ids_map=config.control.joint_ids_map
        )
        logger.info(f"Observation space: {self.obs_builder.obs_dim} dims")
        term_info = self.obs_builder.get_term_info()
        for name, info in term_info.items():
            logger.info(f"  {name}: dim={info['dim']} × history={info['history_length']} = {info['total_dim']}")
        self._target_dof_pos = config.control.default_joint_pos.copy()
        self._last_action = np.zeros(config.num_joints, dtype=np.float32)
        self._cmd = config.cmd_init.copy()
        nq = self.model.nq
        nv = self.model.nv
        self._qpos_out = np.empty(nq, dtype=np.float64)
        self._qvel_out = np.empty(nv, dtype=np.float64)
        _ground_kw = {"floor", "ground", "terrain", "plane", "static", "world"}
        self._ground_geom_ids = set()
        for gi in range(self.model.ngeom):
            body_id   = self.model.geom_bodyid[gi]
            body_name = self.model.body(body_id).name.lower()
            if any(kw in body_name for kw in _ground_kw):
                self._ground_geom_ids.add(gi)
        logger.debug(f"[OPT] ground_geom_ids built: {len(self._ground_geom_ids)} geoms")
        self._build_arm_torso_pairs()
        self._build_leg_self_collision_pairs()
        self._state = ExecutorState.IDLE

    def _load_policy(self, policy_path: str):
        if not HAS_TORCH:
            logger.warning("Warning: PyTorch not available, running without policy")
            self.policy = None
            return
        if not Path(policy_path).exists():
            logger.warning(f"Warning: Policy not found at {policy_path}")
            self.policy = None
            return
        if policy_path.endswith('.pt'):
            self.policy = _load_torchscript_to_cpu(policy_path)
            self.policy.eval()
            logger.info("[OPT-E3] Policy loaded on CPU via _load_torchscript_to_cpu")
        elif policy_path.endswith('.onnx'):
            # TODO: ONNX support
            logger.warning("Warning: ONNX policy not yet supported")
            self.policy = None
        else:
            logger.warning(f"Warning: Unknown policy format: {policy_path}")
            self.policy = None

    def _reset_policy_hidden_states(self) -> None:
        if not HAS_TORCH or self.policy is None:
            return
        _lstm_attrs = ['hidden_state', 'cell_state', 'h', 'c', 'hidden', 'cell']
        reset_count = 0
        for attr in _lstm_attrs:
            try:
                val = getattr(self.policy, attr)
                if isinstance(val, torch.Tensor):
                    setattr(self.policy, attr, torch.zeros_like(val, device='cpu'))
                    reset_count += 1
            except AttributeError:
                pass
            except Exception as e:
                logger.debug(f"[PolicyReset] Failed to reset '{attr}': {e}")
        try:
            for subname, submod in self.policy.named_children():
                for attr in _lstm_attrs:
                    try:
                        val = getattr(submod, attr)
                        if isinstance(val, torch.Tensor):
                            setattr(submod, attr, torch.zeros_like(val, device='cpu'))
                            reset_count += 1
                    except AttributeError:
                        pass
                    except Exception as e:
                        logger.debug(f"[PolicyReset] Failed to reset '{subname}.{attr}': {e}")
        except Exception:
            pass
        if reset_count > 0:
            logger.debug(f"[PolicyReset] Reset {reset_count} LSTM attribute(s) to zeros on CPU.")

    def _get_policy_device(self) -> 'torch.device':
        if not HAS_TORCH or self.policy is None:
            return torch.device('cpu')
        try:
            return next(self.policy.parameters()).device
        except StopIteration:
            pass
        try:
            return next(self.policy.buffers()).device
        except StopIteration:
            pass
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _extract_model_info(self) -> ModelInfo:
        m = self.model
        try:
            model_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, 0) or "unknown"
        except:
            model_name = "unknown"
        joint_names = []
        for i in range(m.njnt):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name and 'floating' not in name.lower() and 'free' not in name.lower():
                joint_names.append(name)
        return ModelInfo(
            name=model_name,
            num_joints=len(joint_names),
            num_actuators=m.nu,
            nq=m.nq,
            nv=m.nv,
            joint_names=joint_names,
            joint_ranges=m.jnt_range.copy(),
            actuator_ranges=m.actuator_ctrlrange.copy() if m.actuator_ctrlrange.size > 0 else np.array([])
        )

    def get_parsed_state(self) -> 'RobotState':
        if self.obs_builder is None:
            raise RuntimeError("Executor not initialized")
        return self.obs_builder.state_parser.parse(self.data.qpos, self.data.qvel)

    def parse_state_vector(self, state_vector: np.ndarray) -> 'RobotState':
        if self.model is None:
            raise RuntimeError("Model not loaded")
        nq = self.model.nq
        # nv = self.model.nv
        if len(state_vector) >= nq:
            qpos = state_vector[:nq]
            qvel = state_vector[nq:]
            if len(qvel) == 0:
                qvel = np.zeros(self.model.nv)
            return self.obs_builder.state_parser.parse(qpos, qvel)
        else:
            raise ValueError(f"State vector length {len(state_vector)} < nq {nq}")

    def reset(self, cmd: Optional[np.ndarray] = None) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Executor not initialized")
        config = self.config
        mujoco.mj_resetData(self.model, self.data)
        if config.control.joint_ids_map is not None:
            for i, joint_id in enumerate(config.control.joint_ids_map):
                if joint_id < config.num_joints:
                    self.data.qpos[7 + joint_id] = config.control.default_joint_pos[i]
        else:
            self.data.qpos[7:7 + config.num_joints] = config.control.default_joint_pos
        mujoco.mj_forward(self.model, self.data)
        self._target_dof_pos = config.control.default_joint_pos.copy()
        self._last_action = np.zeros(config.num_joints, dtype=np.float32)
        self._cmd = cmd if cmd is not None else config.cmd_init.copy()
        self._step_counter = 0
        self._sim_time = 0.0
        self.obs_builder.reset()
        self.obs_builder.set_cmd(self._cmd)
        self._injection_pending = False
        self._injection_qpos = None
        self._injection_qvel = None
        if self._recording:
            self._current_trajectory = Trajectory()
        self._state = ExecutorState.RUNNING
        self._reset_policy_hidden_states()
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        return self.obs_builder.build(
            qpos=self.data.qpos,
            qvel=self.data.qvel,
            sim_time=self._sim_time,
            cmd=self._cmd,
            action=self._last_action
        )

    def get_observation(self) -> np.ndarray:
        return self.get_obs()

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.data.qpos.copy(), self.data.qvel.copy()

    def get_state_into(self, qpos_buf: np.ndarray, qvel_buf: np.ndarray) -> None:
        np.copyto(qpos_buf, self.data.qpos)
        np.copyto(qvel_buf, self.data.qvel)
    # state_vector: [q, dq] (2 * num_joints)

    def get_state_vector(self) -> np.ndarray:
        qpos, qvel = self.get_state()
        state_vector = np.concatenate([qpos[7 : 7+self.config.num_joints], qvel[6 : 6+self.config.num_joints]])
        return state_vector

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray):
        self._injection_pending = True
        self._injection_qpos = qpos.copy()
        self._injection_qvel = qvel.copy()

    def set_joint_state(self, joint_pos: np.ndarray, joint_vel: np.ndarray):
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        # Map policy-order -> MuJoCo order if joint_ids_map is provided
        if self.config is not None and self.config.control.joint_ids_map is not None:
            jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
            jp_mj = np.zeros_like(joint_pos, dtype=np.float32)
            jv_mj = np.zeros_like(joint_vel, dtype=np.float32)
            jp_mj[jmap] = np.asarray(joint_pos, dtype=np.float32)
            jv_mj[jmap] = np.asarray(joint_vel, dtype=np.float32)
            joint_pos_to_set = jp_mj
            joint_vel_to_set = jv_mj
        else:
            joint_pos_to_set = np.asarray(joint_pos, dtype=np.float32)
            joint_vel_to_set = np.asarray(joint_vel, dtype=np.float32)
        qpos[7:7 + len(joint_pos_to_set)] = joint_pos_to_set
        qvel[6:6 + len(joint_vel_to_set)] = joint_vel_to_set
        logger.debug(f"qpos: {qpos}\nqvel: {qvel}")
        self.set_state(qpos, qvel)

    def set_joint_state_aligned(self, joint_pos: np.ndarray, joint_vel: np.ndarray, *, reset_orientation: bool = True):
        if self.model is None or self.data is None:
            raise RuntimeError("Executor not initialized")
        n = self.config.num_joints
        joint_pos = np.asarray(joint_pos, dtype=np.float32).reshape(n)
        joint_vel = np.asarray(joint_vel, dtype=np.float32).reshape(n)
        # Map policy-order -> MuJoCo order if joint_ids_map is provided
        if self.config.control.joint_ids_map is not None:
            jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
            jp_mj = np.zeros_like(joint_pos, dtype=np.float32)
            jv_mj = np.zeros_like(joint_vel, dtype=np.float32)
            jp_mj[jmap] = joint_pos
            jv_mj[jmap] = joint_vel
            joint_pos_mj = jp_mj
            joint_vel_mj = jv_mj
        else:
            joint_pos_mj = joint_pos
            joint_vel_mj = joint_vel
        base_z = float(self._align_base_to_ground(joint_pos_mj))
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        # base
        qpos[0:3] = [0.0, 0.0, base_z]
        if reset_orientation:
            qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        # joints
        qpos[7:7+n] = joint_pos_mj
        qvel[:] = 0.0
        qvel[6:6+n] = joint_vel_mj
        logger.debug(f"qpos: {qpos}\nqvel: {qvel}")
        self.set_state(qpos, qvel)

    def evaluate_pose_contact_metrics(
        self,
        joint_q: np.ndarray,
        joint_dq: Optional[np.ndarray] = None,
        *,
        align_base: bool = True,
        reset_orientation: bool = True,
        thresh_penetration_m:       float = 0.005,
        thresh_foot_float_m:        float = 0.010,
        thresh_foot_asym_m:         float = 0.050,
        thresh_tilt_deg:            float = 30.0,
        allow_joint_violations:     int   = 0,
        thresh_com_margin_m:        float = 0.10,
    ) -> dict:
        import mujoco
        if self.model is None or self.data is None:
            raise RuntimeError("Executor not initialized")
        n = self.config.num_joints
        joint_q  = np.asarray(joint_q,  dtype=np.float64).reshape(n)
        if joint_dq is None:
            joint_dq = np.zeros(n, dtype=np.float64)
        else:
            joint_dq = np.asarray(joint_dq, dtype=np.float64).reshape(n)
        if self.config.control.joint_ids_map is not None:
            jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
            joint_q_mj = np.zeros_like(joint_q, dtype=np.float64)
            joint_dq_mj = np.zeros_like(joint_dq, dtype=np.float64)
            joint_q_mj[jmap] = joint_q
            joint_dq_mj[jmap] = joint_dq
        else:
            joint_q_mj = joint_q
            joint_dq_mj = joint_dq
        qpos0 = self.data.qpos.copy()
        qvel0 = self.data.qvel.copy()
        try:
            qpos = qpos0.copy()
            qvel = qvel0.copy()
            #   (num, min_dist, penetration_depth, worst_info, all_infos)
            def _gather_contacts_current():
                nc = int(self.data.ncon)
                infos = []
                worst = None
                worst_d = float("inf")
                for ci in range(nc):
                    c = self.data.contact[ci]
                    d = float(c.dist)
                    g1 = int(c.geom1); g2 = int(c.geom2)
                    b1 = int(self.model.geom_bodyid[g1])
                    b2 = int(self.model.geom_bodyid[g2])
                    info = {
                        "body1": (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b1) or f"body{b1}"),
                        "body2": (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b2) or f"body{b2}"),
                        "geom1": (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"geom{g1}"),
                        "geom2": (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"geom{g2}"),
                        "dist": d,
                    }
                    infos.append(info)
                    if d < worst_d:
                        worst_d = d
                        worst = info
                p = max(0.0, -worst_d) if np.isfinite(worst_d) else 0.0
                return nc, worst_d, p, worst, infos
            if align_base:
                base_z = float(self._align_base_to_ground(joint_q_mj))
                qpos[0:3] = [0.0, 0.0, base_z]
                if reset_orientation:
                    qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            qpos[7:7+n] = joint_q_mj
            qvel[:] = 0.0
            qvel[6:6+n] = joint_dq_mj
            self.data.qpos[:] = qpos
            self.data.qvel[:] = qvel
            mujoco.mj_forward(self.model, self.data)
            (num_c, min_d, pen,
             min_worst, all_contacts) = _gather_contacts_current()

            def _geom_bottom_z(gi: int) -> float:
                gz  = float(self.data.geom_xpos[gi][2])
                gty = int(self.model.geom_type[gi])
                gs  = self.model.geom_size[gi]
                R   = self.data.geom_xmat[gi].reshape(3, 3)
                if gty == mujoco.mjtGeom.mjGEOM_SPHERE:
                    return gz - float(gs[0])
                elif gty == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    lz = R[:, 2]
                    return min(gz + lz[2]*float(gs[1]),
                               gz - lz[2]*float(gs[1])) - float(gs[0])
                elif gty == mujoco.mjtGeom.mjGEOM_BOX:
                    return gz - (abs(R[2,0])*float(gs[0])
                                + abs(R[2,1])*float(gs[1])
                                + abs(R[2,2])*float(gs[2]))
                elif gty == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    lz = R[:, 2]
                    return min(gz + lz[2]*float(gs[1]),
                               gz - lz[2]*float(gs[1])) - float(gs[0])
                elif gty == mujoco.mjtGeom.mjGEOM_MESH:
                    rb = float(self.model.geom_rbound[gi])
                    return gz - max(rb, 0.005)
                else:
                    rb = float(self.model.geom_rbound[gi])
                    return gz - (rb if rb > 0 else 0.01)
            foot_kws  = {"foot", "ankle", "toe", "sole", "shin",
                         "lower_leg", "tibia", "fibula", "calf"}
            left_kws  = ("left",  "_l_", "_l.")
            right_kws = ("right", "_r_", "_r.")
            min_z_left  = float("inf")
            min_z_right = float("inf")
            for gi in range(self.model.ngeom):
                bid    = self.model.geom_bodyid[gi]
                bname  = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
                if not any(kw in bname for kw in foot_kws):
                    continue
                if int(self.model.geom_contype[gi]) == 0:
                    continue
                bz       = _geom_bottom_z(gi)
                is_left  = any(kw in bname for kw in left_kws)
                is_right = any(kw in bname for kw in right_kws)
                if is_left and not is_right:
                    min_z_left  = min(min_z_left,  bz)
                elif is_right and not is_left:
                    min_z_right = min(min_z_right, bz)
                else:
                    min_z_left  = min(min_z_left,  bz)
                    min_z_right = min(min_z_right, bz)
            foot_h_left  = min_z_left  if np.isfinite(min_z_left)  else float("nan")
            foot_h_right = min_z_right if np.isfinite(min_z_right) else float("nan")
            valid_hts = [h for h in (foot_h_left, foot_h_right) if np.isfinite(h)]
            foot_h_min  = float(min(valid_hts)) if valid_hts else float("nan")
            foot_h_diff = (float(abs(foot_h_left - foot_h_right))
                           if (np.isfinite(foot_h_left) and np.isfinite(foot_h_right))
                           else float("nan"))
            jnt_range  = self.model.jnt_range   # shape (njnt, 2)
            jl_details = []                     # [(joint_idx, q_val, lo, hi)]
            for ji in range(self.model.njnt):
                jtype = int(self.model.jnt_type[ji])
                if jtype not in (1, 2):
                    continue
                adr = int(self.model.jnt_qposadr[ji])
                if adr < 7 or adr >= 7 + n:
                    continue
                lo, hi = float(jnt_range[ji, 0]), float(jnt_range[ji, 1])
                if lo >= hi - 1e-6:
                    continue
                q_val = float(qpos[adr])
                if q_val < lo - 1e-4 or q_val > hi + 1e-4:
                    jl_details.append((adr - 7, q_val, lo, hi))
            jl_viols = len(jl_details)
            jl_ratio = float(jl_viols) / max(n, 1)
            qw = float(qpos[3]); qx = float(qpos[4])
            qy = float(qpos[5]); qz = float(qpos[6])
            cos_tilt  = float(np.clip(1.0 - 2.0*qx*qx - 2.0*qy*qy, -1.0, 1.0))
            tilt_deg  = float(np.degrees(np.arccos(cos_tilt)))
            base_height = float(qpos[2])
            # print(f"qw={qw:.3f}, qx={qx:.3f}, qy={qy:.3f}, qz={qz:.3f} => tilt={tilt_deg:.1f}° | qpos={qpos[:7]} base_z={base_height:.3f}")
            _upper_leg_kws = {"knee", "hip"}
            _ankle_kw      = "ankle_roll"
            _ankle_lowest_thresh_m = 0.02
            ankle_bottom = {"left": float("inf"), "right": float("inf")}
            upper_bottom = {"left": float("inf"), "right": float("inf")}
            for gi in range(self.model.ngeom):
                bid   = self.model.geom_bodyid[gi]
                bname = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
                is_left  = "left"  in bname
                is_right = "right" in bname
                if not (is_left or is_right):
                    continue
                side = "left" if is_left else "right"
                bz   = _geom_bottom_z(gi)
                if _ankle_kw in bname:
                    ankle_bottom[side] = min(ankle_bottom[side], bz)
                elif any(kw in bname for kw in _upper_leg_kws):
                    upper_bottom[side] = min(upper_bottom[side], bz)
            ankle_lowest_violations = []
            for side in ("left", "right"):
                ab = ankle_bottom[side]
                ub = upper_bottom[side]
                if np.isfinite(ab) and np.isfinite(ub):
                    if ub < ab - _ankle_lowest_thresh_m:
                        ankle_lowest_violations.append(
                            f"{side}(upper_min={ub*100:.1f}cm < ankle={ab*100:.1f}cm"
                            f" by {(ab-ub)*100:.1f}cm)"
                        )
            total_mass = float(self.model.body_subtreemass[0])
            if total_mass > 1e-6:
                com_xy = (float(self.data.subtree_com[0, 0]),
                          float(self.data.subtree_com[0, 1]))
            else:
                com_xy = (float(qpos[0]), float(qpos[1]))
            support_pts = []
            for gi in range(self.model.ngeom):
                bid   = self.model.geom_bodyid[gi]
                bname = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
                if not any(kw in bname for kw in foot_kws):
                    continue
                if int(self.model.geom_contype[gi]) == 0:
                    continue
                gx = float(self.data.geom_xpos[gi, 0])
                gy = float(self.data.geom_xpos[gi, 1])
                support_pts.append((gx, gy))
            com_outside_dist = 0.0
            support_polygon_xy: list = []
            if len(support_pts) >= 3:
                try:
                    from scipy.spatial import ConvexHull
                    pts_arr = np.array(support_pts, dtype=np.float64)
                    hull = ConvexHull(pts_arr)
                    support_polygon_xy = pts_arr[hull.vertices].tolist()
                    # SDF = min over edges of (signed_dist_to_edge)
                    # signed_dist_to_edge = cross / edge_len
                    cx, cy = com_xy
                    verts = support_polygon_xy
                    n_v = len(verts)
                    min_signed_dist = float("inf")
                    for vi in range(n_v):
                        ax, ay = verts[vi]
                        bx, by = verts[(vi + 1) % n_v]
                        cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                        edge_len = max(float(np.hypot(bx - ax, by - ay)), 1e-6)
                        signed_dist = cross / edge_len
                        min_signed_dist = min(min_signed_dist, signed_dist)
                    com_outside_dist = float(-min_signed_dist)
                except Exception:
                    com_outside_dist = 0.0
            elif len(support_pts) == 2:
                support_polygon_xy = support_pts
                cx, cy = com_xy
                ax, ay = support_pts[0]
                bx, by = support_pts[1]
                seg_len = float(np.hypot(bx - ax, by - ay))
                if seg_len > 1e-6:
                    cross = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / seg_len
                    com_outside_dist = float(cross)
                else:
                    com_outside_dist = float(np.hypot(cx - ax, cy - ay))
            elif len(support_pts) == 1:
                support_polygon_xy = support_pts
                cx, cy = com_xy
                com_outside_dist = float(np.hypot(cx - support_pts[0][0],
                                                   cy - support_pts[0][1]))
            violation_flags = []
            # if self.config.num_joints == 29:
            #     thresh_penetration_m = 0.010
            if pen > thresh_penetration_m:
                pair_desc = (f" [{min_worst['body1']}↔{min_worst['body2']}]"
                             if min_worst is not None else "")
                violation_flags.append(
                    f"PENETRATION({pen*1000:.1f}mm > {thresh_penetration_m*1000:.0f}mm){pair_desc}")
            if np.isfinite(foot_h_min) and foot_h_min > thresh_foot_float_m:
                violation_flags.append(
                    f"FOOT_FLOAT(min={foot_h_min*100:.1f}cm > {thresh_foot_float_m*100:.0f}cm)")
            if np.isfinite(foot_h_diff) and foot_h_diff > thresh_foot_asym_m:
                violation_flags.append(
                    f"FOOT_ASYM(diff={foot_h_diff*100:.1f}cm > {thresh_foot_asym_m*100:.0f}cm)")
            if jl_viols > allow_joint_violations:
                previews = ",".join(
                    f"j{idx}={qv:.2f}∈[{lo:.2f},{hi:.2f}]"
                    for idx, qv, lo, hi in jl_details[:3]
                )
                violation_flags.append(f"JOINT_LIMIT({jl_viols} joints: {previews})")
            if tilt_deg > thresh_tilt_deg:
                violation_flags.append(
                    f"TILT({tilt_deg:.1f}° > {thresh_tilt_deg:.0f}°)")
            if ankle_lowest_violations:
                violation_flags.append(
                    f"ANKLE_NOT_LOWEST({'; '.join(ankle_lowest_violations)})")
            if com_outside_dist > thresh_com_margin_m:
                violation_flags.append(
                    f"COM_OUTSIDE({com_outside_dist*100:.1f}cm > {thresh_com_margin_m*100:.0f}cm)")
            phys_valid = len(violation_flags) == 0
            return {
                "num_contacts":                 num_c,
                "min_contact_dist":             min_d if np.isfinite(min_d) else 1e9,
                "penetration_depth":            pen,
                "min_contact_pair":             min_worst,
                "contact_pairs":                all_contacts,
                "foot_height_left":             foot_h_left,
                "foot_height_right":            foot_h_right,
                "foot_height_min":              foot_h_min,
                "foot_height_diff":             foot_h_diff,
                "joint_limit_violations":       jl_viols,
                "joint_limit_violation_ratio":  jl_ratio,
                "joint_violation_details":      jl_details,
                "base_height":                  base_height,
                "tilt_angle_deg":               tilt_deg,
                "com_xy":                       com_xy,
                "support_polygon_xy":           support_polygon_xy,
                "com_outside_dist":             com_outside_dist,
                "phys_valid":                   phys_valid,
                "violation_flags":              violation_flags,
                "ankle_lowest_violations":      ankle_lowest_violations,
            }
        finally:
            self.data.qpos[:] = qpos0
            self.data.qvel[:] = qvel0
            mujoco.mj_forward(self.model, self.data)

    def get_contact_distances(self, q: np.ndarray) -> np.ndarray:
        if self.model is None or self.data is None:
            return np.array([], dtype=np.float64)
        n = self.config.num_joints
        q = np.asarray(q, dtype=np.float64).reshape(n)
        if self.config.control.joint_ids_map is not None:
            jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
            q_mj = np.zeros_like(q, dtype=np.float64)
            q_mj[jmap] = q
        else:
            q_mj = q
        qpos0 = self.data.qpos.copy()
        qvel0 = self.data.qvel.copy()
        try:
            base_z = float(self._align_base_to_ground(q_mj))
            self.data.qpos[0:3]   = [0.0, 0.0, base_z]
            self.data.qpos[3:7]   = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[7:7+n] = q_mj
            self.data.qvel[:]     = 0.0
            mujoco.mj_forward(self.model, self.data)
            ncon = int(self.data.ncon)
            if ncon > 0:
                mj_dists = np.array(
                    [self.data.contact[i].dist for i in range(ncon)],
                    dtype=np.float64
                )
            else:
                mj_dists = np.array([], dtype=np.float64)
            analytic_dists = self._arm_torso_analytic_distances()
            leg_dists = self._leg_self_analytic_distances()
            parts = [mj_dists]
            if analytic_dists.size > 0:
                parts.append(analytic_dists)
            if leg_dists.size > 0:
                parts.append(leg_dists)
            dists = np.concatenate(parts) if len(parts) > 1 else parts[0]
            if dists.size == 0:
                return np.array([], dtype=np.float64)
            return dists
        except Exception:
            return np.array([], dtype=np.float64)
        finally:
            self.data.qpos[:] = qpos0
            self.data.qvel[:] = qvel0
            mujoco.mj_forward(self.model, self.data)

    def get_contact_jacobian(self, q: np.ndarray) -> Optional[np.ndarray]:
        if self.model is None or self.data is None:
            return None
        n = self.config.num_joints
        nv = self.model.nv
        q = np.asarray(q, dtype=np.float64).reshape(n)
        if self.config.control.joint_ids_map is not None:
            jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
            q_mj = np.zeros_like(q, dtype=np.float64)
            q_mj[jmap] = q
        else:
            q_mj = q
        qpos0 = self.data.qpos.copy()
        qvel0 = self.data.qvel.copy()
        try:
            base_z = float(self._align_base_to_ground(q_mj))
            self.data.qpos[0:3]   = [0.0, 0.0, base_z]
            self.data.qpos[3:7]   = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[7:7+n] = q_mj
            self.data.qvel[:]     = 0.0
            mujoco.mj_forward(self.model, self.data)
            ncon = int(self.data.ncon)
            if ncon == 0:
                return np.zeros((0, n), dtype=np.float64)
            jacp_A = np.zeros((3, nv), dtype=np.float64)
            jacr_A = np.zeros((3, nv), dtype=np.float64)
            jacp_B = np.zeros((3, nv), dtype=np.float64)
            jacr_B = np.zeros((3, nv), dtype=np.float64)
            col_start = 6
            col_end   = 6 + n
            J_all = np.zeros((ncon, n), dtype=np.float64)
            for k in range(ncon):
                contact = self.data.contact[k]
                n_hat = np.array(contact.frame[:3], dtype=np.float64)
                geom1_id = int(contact.geom1)
                geom2_id = int(contact.geom2)
                body1_id = int(self.model.geom_bodyid[geom1_id])
                body2_id = int(self.model.geom_bodyid[geom2_id])
                jacp_A[:] = 0.0
                if body1_id > 0:
                    mujoco.mj_jacBody(self.model, self.data, jacp_A, jacr_A, body1_id)
                jacp_B[:] = 0.0
                if body2_id > 0:
                    mujoco.mj_jacBody(self.model, self.data, jacp_B, jacr_B, body2_id)
                dJ = jacp_B[:, col_start:col_end] - jacp_A[:, col_start:col_end]
                J_all[k, :] = n_hat @ dJ  # (3,) @ (3, n) = (n,)
            #   ∂d_k/∂q = (p_a - p_t) / ||...|| · (J_a - J_t)[:, joint_cols]
            if self._arm_torso_pairs:
                J_analytic = np.zeros((len(self._arm_torso_pairs), n), dtype=np.float64)
                geom_xpos = self.data.geom_xpos
                jacp_a = np.zeros((3, nv), dtype=np.float64)
                jacr_a = np.zeros((3, nv), dtype=np.float64)
                jacp_t = np.zeros((3, nv), dtype=np.float64)
                jacr_t = np.zeros((3, nv), dtype=np.float64)
                for ki, (agi, ar, tgi, tr) in enumerate(self._arm_torso_pairs):
                    pa = geom_xpos[agi]
                    pt = geom_xpos[tgi]
                    diff = pa - pt
                    dist = float(np.linalg.norm(diff))
                    if dist < 1e-8:
                        continue
                    n_hat = diff / dist
                    body_a = int(self.model.geom_bodyid[agi])
                    body_t = int(self.model.geom_bodyid[tgi])
                    jacp_a[:] = 0.0
                    if body_a > 0:
                        mujoco.mj_jacBody(self.model, self.data, jacp_a, jacr_a, body_a)
                    jacp_t[:] = 0.0
                    if body_t > 0:
                        mujoco.mj_jacBody(self.model, self.data, jacp_t, jacr_t, body_t)
                    # ∂d_k/∂q = n̂ · (J_arm - J_torso)[joint_cols]
                    dJ = jacp_a[:, col_start:col_end] - jacp_t[:, col_start:col_end]
                    J_analytic[ki, :] = n_hat @ dJ
                J_all = np.vstack([J_all, J_analytic])
            if self._leg_self_pairs:
                J_leg = np.zeros((len(self._leg_self_pairs), n), dtype=np.float64)
                geom_xpos = self.data.geom_xpos
                jacp_la = np.zeros((3, nv), dtype=np.float64)
                jacr_la = np.zeros((3, nv), dtype=np.float64)
                jacp_lb = np.zeros((3, nv), dtype=np.float64)
                jacr_lb = np.zeros((3, nv), dtype=np.float64)
                for ki, (agi, ar, tgi, tr) in enumerate(self._leg_self_pairs):
                    pa = geom_xpos[agi]
                    pb = geom_xpos[tgi]
                    diff = pa - pb
                    dist = float(np.linalg.norm(diff))
                    if dist < 1e-8:
                        continue
                    n_hat = diff / dist
                    body_a = int(self.model.geom_bodyid[agi])
                    body_b = int(self.model.geom_bodyid[tgi])
                    jacp_la[:] = 0.0
                    if body_a > 0:
                        mujoco.mj_jacBody(self.model, self.data, jacp_la, jacr_la, body_a)
                    jacp_lb[:] = 0.0
                    if body_b > 0:
                        mujoco.mj_jacBody(self.model, self.data, jacp_lb, jacr_lb, body_b)
                    dJ = jacp_la[:, col_start:col_end] - jacp_lb[:, col_start:col_end]
                    J_leg[ki, :] = n_hat @ dJ
                J_all = np.vstack([J_all, J_leg])
            return J_all
        except Exception as e:
            return None
        finally:
            self.data.qpos[:] = qpos0
            self.data.qvel[:] = qvel0
            mujoco.mj_forward(self.model, self.data)

    def move_to_joint_pose(
        self,
        target_joint_q: np.ndarray,
        duration: float = 2.0,
        kp_scale_start: float = 0.3,
        kp_scale_end: float = 1.0,
        kd_scale: float = 1.0,
        torque_limits: Optional[np.ndarray] = None,
        log_every: int = 20,
        allow_contact: bool = True,
    ) -> Dict[str, Any]:
        if self.config is None:
            raise RuntimeError("Executor not initialized")
        cfg = self.config
        n = cfg.num_joints
        target_joint_q = np.asarray(target_joint_q, dtype=np.float32).reshape(n)
        # torque limit
        if torque_limits is None:
            torque_limits = getattr(cfg.control, "torque_limits", None)
        if torque_limits is None:
            torque_limits = np.full(n, 80.0, dtype=np.float32)
        def read_q_policy_order():
            if cfg.control.joint_ids_map is not None:
                q = self.data.qpos[7:7+n][cfg.control.joint_ids_map]
            else:
                q = self.data.qpos[7:7+n].copy()
            return np.asarray(q, dtype=np.float32)
        q0 = read_q_policy_order()
        num_steps = max(1, int(duration / cfg.simulation.control_dt))
        err_hist = []
        def topk_err(q_now):
            e = target_joint_q - q_now
            idx = np.argsort(np.abs(e))[-3:][::-1]
            return [{"idx": int(i), "q": float(q_now[i]), "q_tgt": float(target_joint_q[i]), "err": float(e[i])} for i in idx]
        for t in range(num_steps):
            alpha = (t + 1) / num_steps
            q_cmd = q0 * (1 - alpha) + target_joint_q * alpha
            safe_scale = np.where(cfg.control.action_scale == 0, 1.0, cfg.control.action_scale)
            external_action = (q_cmd - cfg.control.default_joint_pos) / safe_scale
            kp_scale = kp_scale_start * (1 - alpha) + kp_scale_end * alpha
            res = self.step(
                external_action=external_action,
                kp_scale=kp_scale,
                kd_scale=kd_scale
            )
            q_now = read_q_policy_order()
            q_err = target_joint_q - q_now
            q_err_norm = float(np.linalg.norm(q_err))
            err_hist.append(q_err_norm)
            ncon = int(self.data.ncon)
            min_contact_dist = 999.0
            if allow_contact and ncon > 0:
                for i in range(ncon):
                    min_contact_dist = min(min_contact_dist, float(self.data.contact[i].dist))
            tau = np.asarray(res.torque, dtype=np.float32)
            sat = (np.abs(tau) > 0.98 * torque_limits)
            sat_ratio = float(np.mean(sat))
            if (t % log_every) == 0 or t == (num_steps - 1):
                if np.random.rand() < 0.01:
                    logger.info(
                        f"[MOVE_POSE] t={t:04d}/{num_steps} alpha={alpha:.3f} "
                        f"q_err_norm={q_err_norm:.4f} "
                        f"ncon={ncon} min_contact_dist={min_contact_dist:.6f} "
                        f"max_tau={float(np.max(np.abs(tau))):.2f} sat_ratio={sat_ratio:.2f} "
                        f"topk={topk_err(q_now)}"
                    )
        final_q = read_q_policy_order()
        final_err = float(np.linalg.norm(target_joint_q - final_q))
        info = {
            "final_err": final_err,
            "final_topk": topk_err(final_q),
            "err_drop": float(err_hist[0] - err_hist[-1]) if len(err_hist) > 1 else 0.0,
            "steps": num_steps,
        }
        logger.info(f"[MOVE_POSE_DONE] final_err={final_err:.4f} topk={info['final_topk']}")
        return info

    def _apply_injection(self) -> Optional[np.ndarray]:
        if not self._injection_pending:
            return None
        old_state = np.concatenate([self.data.qpos, self.data.qvel])
        new_state = np.concatenate([self._injection_qpos, self._injection_qvel])
        delta = new_state - old_state
        diff_norm = np.linalg.norm(delta)
        if diff_norm > 1e-6:
            logger.info(f"\n[Executor] State Injection Applied! L2 Norm: {diff_norm:.4f}")
        self.data.qpos[:] = self._injection_qpos
        self.data.qvel[:] = self._injection_qvel
        mujoco.mj_forward(self.model, self.data)
        self._injection_pending = False
        self._injection_qpos = None
        self._injection_qvel = None
        return delta

    def _viewer_sync_thread(self):
        pass

    def _effective_radius(self, gi: int) -> float:
        gty = int(self.model.geom_type[gi])
        gs  = self.model.geom_size[gi]
        if gty == mujoco.mjtGeom.mjGEOM_SPHERE:
            return float(gs[0])
        elif gty in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            return float(gs[0])
        elif gty == mujoco.mjtGeom.mjGEOM_BOX:
            return float(np.linalg.norm(gs[:3]))
        else:
            return float(self.model.geom_rbound[gi]) * 0.35

    def _build_arm_torso_pairs(self):
        """(arm_bid, arm_r, torso_bid, torso_r, clearance)"""
        self._arm_torso_pairs = []
        if self.model is None:
            return
        _arm_keywords = (
            "shoulder_pitch_link",
            "shoulder_roll_link",
            "shoulder_yaw_link",
            "elbow_link",
            "wrist_roll_link",
            "wrist_pitch_link",
            "wrist_yaw_link",
        )
        _torso_keywords = (
            "torso_link",
            "pelvis",
            "waist_yaw_link",
            "waist_roll_link",
        )
        def _get_body_id(name: str) -> int:
            try:
                return self.model.body(name).id
            except Exception:
                return -1
        arm_geoms: list = []   # (geom_id, rbound)
        torso_geoms: list = [] # (geom_id, rbound)
        for gi in range(self.model.ngeom):
            bid = int(self.model.geom_bodyid[gi])
            bname = self.model.body(bid).name.lower()
            if float(self.model.geom_rbound[gi]) < 1e-6:
                continue
            eff_r = self._effective_radius(gi)
            matched_arm = any(kw in bname for kw in _arm_keywords)
            matched_torso = any(bname == kw for kw in _torso_keywords)
            if matched_arm:
                arm_geoms.append((gi, eff_r))
            if matched_torso:
                torso_geoms.append((gi, eff_r))
        if not arm_geoms or not torso_geoms:
            logger.debug("[Method-A] No arm/torso geoms found; analytic distances disabled.")
            return
        # dist_k = ||geom_xpos[a] - geom_xpos[t]|| - (eff_r_a + eff_r_t)
        for (agi, ar) in arm_geoms:
            for (tgi, tr) in torso_geoms:
                self._arm_torso_pairs.append((agi, ar, tgi, tr))
        logger.info(
            f"[Method-A] Built {len(self._arm_torso_pairs)} arm-torso analytic pairs "
            f"({len(arm_geoms)} arm geoms × {len(torso_geoms)} torso geoms)."
        )

    def _arm_torso_analytic_distances(self) -> np.ndarray:
        if not self._arm_torso_pairs:
            return np.array([], dtype=np.float64)
        dists = np.empty(len(self._arm_torso_pairs), dtype=np.float64)
        geom_xpos = self.data.geom_xpos
        _OVERLAP_THRESHOLD = 0.7
        for i, (agi, ar, tgi, tr) in enumerate(self._arm_torso_pairs):
            center_dist = float(np.linalg.norm(geom_xpos[agi] - geom_xpos[tgi]))
            rsum = ar + tr
            if center_dist >= rsum * _OVERLAP_THRESHOLD:
                dists[i] = 1e3
            else:
                dists[i] = center_dist - rsum
        return dists

    def _build_leg_self_collision_pairs(self):
        self._leg_self_pairs = []
        if self.model is None:
            return
        _cross_leg_pairs = [
            (["left_knee_link"],  ["right_knee_link"]),
            (["left_hip_yaw_link"],  ["right_knee_link"]),
            (["right_hip_yaw_link"], ["left_knee_link"]),
            (["pelvis"],  ["left_hip_roll_link"]),
            (["pelvis"],  ["right_hip_roll_link"]),
            (["left_hip_yaw_link"],  ["right_hip_yaw_link"]),
            (["left_ankle_pitch_link", "left_ankle_roll_link"],
             ["right_hip_yaw_link", "right_knee_link"]),
            (["right_ankle_pitch_link", "right_ankle_roll_link"],
             ["left_hip_yaw_link", "left_knee_link"]),
        ]
        def _geoms_for_bodies(body_names_lower):
            result = []
            for gi in range(self.model.ngeom):
                if int(self.model.geom_contype[gi]) == 0:
                    continue
                bid = int(self.model.geom_bodyid[gi])
                bname = self.model.body(bid).name.lower()
                if bname not in body_names_lower:
                    continue
                if float(self.model.geom_rbound[gi]) < 1e-6:
                    continue
                eff_r = self._effective_radius(gi)
                if eff_r < 1e-6:
                    continue
                result.append((gi, eff_r))
            return result
        total = 0
        for (left_kws, right_kws) in _cross_leg_pairs:
            left_geoms  = _geoms_for_bodies(set(left_kws))
            right_geoms = _geoms_for_bodies(set(right_kws))
            if not left_geoms or not right_geoms:
                continue
            for (agi, ar) in left_geoms:
                for (tgi, tr) in right_geoms:
                    self._leg_self_pairs.append((agi, ar, tgi, tr))
                    total += 1
        logger.info(
            f"[Method-B] Built {total} leg self-collision analytic pairs."
        )

    def _leg_self_analytic_distances(self) -> np.ndarray:
        if not self._leg_self_pairs:
            return np.array([], dtype=np.float64)
        dists = np.empty(len(self._leg_self_pairs), dtype=np.float64)
        geom_xpos = self.data.geom_xpos
        _OVERLAP_THRESHOLD = 0.7
        for i, (agi, ar, tgi, tr) in enumerate(self._leg_self_pairs):
            center_dist = float(np.linalg.norm(geom_xpos[agi] - geom_xpos[tgi]))
            rsum = ar + tr
            if center_dist >= rsum * _OVERLAP_THRESHOLD:
                dists[i] = 1e3
            else:
                dists[i] = center_dist - rsum
        return dists

    def _align_base_to_ground(self, q_joint):
        """
        -------
        * Capsule: bottom_z = center_z - radius - half_len
        """
        q_key = np.asarray(q_joint, dtype=np.float32).tobytes()
        if q_key in self._align_base_cache:
            return self._align_base_cache[q_key]
        backup_qpos = self.data.qpos.copy()
        backup_qvel = self.data.qvel.copy()
        n = self.config.num_joints
        temp_qpos = backup_qpos.copy()
        temp_qpos[0:3] = 0.0
        temp_qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        temp_qpos[7:7+n] = q_joint
        self.data.qpos[:] = temp_qpos
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        min_bottom_z = 1e6
        found = False
        _leg_body_kws = (
            "hip_pitch", "hip_roll", "hip_yaw",
            "knee",
            "ankle_pitch", "ankle_roll",
            "foot", "toe", "sole",
        )
        ground_keywords = ("floor", "ground", "terrain", "world", "plane")
        for i in range(self.model.ngeom):
            if int(self.model.geom_contype[i]) == 0:
                continue
            body_id   = self.model.geom_bodyid[i]
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if not body_name:
                continue
            if body_id == 0:
                continue
            if any(kw in body_name.lower() for kw in ground_keywords):
                continue
            if not any(kw in body_name.lower() for kw in _leg_body_kws):
                continue
            geom_z = float(self.data.geom_xpos[i][2])
            g_type = int(self.model.geom_type[i])
            g_size = self.model.geom_size[i]
            R      = self.data.geom_xmat[i].reshape(3, 3)
            if g_type == mujoco.mjtGeom.mjGEOM_SPHERE:
                bottom_z = geom_z - float(g_size[0])
            elif g_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
                radius   = float(g_size[0])
                half_len = float(g_size[1])
                lz       = R[:, 2]
                bottom_z = min(geom_z + lz[2]*half_len, geom_z - lz[2]*half_len) - radius
            elif g_type == mujoco.mjtGeom.mjGEOM_BOX:
                hx, hy, hz = float(g_size[0]), float(g_size[1]), float(g_size[2])
                bottom_z = geom_z - (abs(R[2,0])*hx + abs(R[2,1])*hy + abs(R[2,2])*hz)
            elif g_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                radius = float(g_size[0])
                half_h = float(g_size[1])
                lz     = R[:, 2]
                bottom_z = min(geom_z + lz[2]*half_h, geom_z - lz[2]*half_h) - radius
            elif g_type == mujoco.mjtGeom.mjGEOM_MESH:
                rbound   = float(self.model.geom_rbound[i])
                bottom_z = geom_z - max(rbound, 0.005)
            else:
                rbound   = float(self.model.geom_rbound[i]) if self.model.geom_rbound[i] > 0 else 0.01
                bottom_z = geom_z - rbound
            if bottom_z < min_bottom_z:
                min_bottom_z = bottom_z
                found = True
        self.data.qpos[:] = backup_qpos
        self.data.qvel[:] = backup_qvel
        mujoco.mj_forward(self.model, self.data)
        result = float(-min_bottom_z + 0.002) if found else 0.35
        if len(self._align_base_cache) >= self._align_base_cache_maxsize:
            keys = list(self._align_base_cache.keys())
            for k in keys[:len(keys)//2]:
                del self._align_base_cache[k]
        self._align_base_cache[q_key] = result
        return result

    def step(
        self,
        external_action: Optional[np.ndarray] = None,
        action_bias: Optional[np.ndarray] = None,
        target_trap: Optional[np.ndarray] = None,
        guidance_gain: float = 1.0,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        torque_limits: Optional[np.array] = None
    ) -> StepResult:
        if self._state != ExecutorState.RUNNING:
            raise RuntimeError(f"Executor not running: {self._state}")
        config = self.config
        # if action_bias is None:
        injection_delta = self._apply_injection()
        is_injected = injection_delta is not None
        self._last_target_pos = self._target_dof_pos
        obs = self.get_obs()
        if self._obs_noise_std > 0.0:
            obs = obs + np.random.normal(0.0, self._obs_noise_std, obs.shape).astype(obs.dtype)
        # if np.random.random() < 0.001:
        #     logger.debug(f"observation: {obs}\nobs shape: {obs.shape}")
        if external_action is not None:
            action = external_action.copy()
        elif self.policy is not None and HAS_TORCH:
            obs_f32 = obs.astype(np.float32) if obs.dtype != np.float32 else obs
            if (self._obs_tensor_cache is None
                    or self._obs_tensor_cache.shape[1] != obs_f32.shape[0]):
                self._obs_tensor_cache = torch.empty(
                    (1, obs_f32.shape[0]), dtype=torch.float32, device='cpu')
                logger.debug(f"[OPT-E4] obs_tensor_cache allocated: {self._obs_tensor_cache.shape}")
            self._obs_tensor_cache[0].copy_(torch.from_numpy(obs_f32))
            with torch.no_grad():
                _out = self.policy(self._obs_tensor_cache)
                action = _out.numpy().squeeze()
        else:
            action = np.zeros(config.num_joints, dtype=np.float32)
        # target = action * scale + offset
        if config.control.action_offset is not None:
            self._target_dof_pos = action * config.control.action_scale + config.control.action_offset
        else:
            self._target_dof_pos = action * config.control.action_scale + config.control.default_joint_pos
        applied_bias_in_action_space = None
        if action_bias is not None:
            # self._target_dof_pos = base_target + action_bias
            if np.random.rand() < 0.001:
                logger.debug(f"target_dof_pos: {self._target_dof_pos} | action_bias: {action_bias}")
            # print(f"policy_target_dof_pos: {self._target_dof_pos} \n action_bias: {action_bias}")
            self._target_dof_pos += action_bias
            # print(f"tar_dof_pos_with_action_bias: {self._target_dof_pos}")
        # else:
        #     self._target_dof_pos = base_target
            if config.control.action_scale[0] != 0:
                applied_bias_in_action_space = action_bias / config.control.action_scale
        elif target_trap is not None:
            # Diff = Trap_Pos - Policy_Target_Pos
            trap_q = target_trap[:config.num_joints]
            diff_rad = trap_q - self._target_dof_pos
            guidance_rad = diff_rad * guidance_gain
            if np.random.rand() < 0.001:
                logger.info(f"\ntarget_dof_pos: {self._target_dof_pos}\n\nguidance_rad: {guidance_rad}\n")
            # guidance_rad = np.clip(guidance_rad, -max_rad_dev, max_rad_dev)
            self._target_dof_pos += guidance_rad
            # Bias_Action = Guidance_Rad / Scale
            safe_scale = np.where(config.control.action_scale == 0, 1.0, config.control.action_scale)
            applied_bias_in_action_space = guidance_rad / safe_scale
        total_torque = np.zeros(config.num_joints, dtype=np.float32)
        torque_limits = getattr(config, 'torque_limits', None)
        if torque_limits is None:
             torque_limits = np.full(config.num_joints, 80.0)
        with self._viewer_lock:
            for _ in range(config.simulation.control_decimation):
                if config.control.joint_ids_map is not None:
                    current_joint_pos = self.data.qpos[7:7+config.num_joints][config.control.joint_ids_map]
                    current_joint_vel = self.data.qvel[6:6+config.num_joints][config.control.joint_ids_map]
                else:
                    current_joint_pos = self.data.qpos[7:7+config.num_joints]
                    current_joint_vel = self.data.qvel[6:6+config.num_joints]
                tau = pd_control(
                    self._target_dof_pos,
                    current_joint_pos,
                    config.control.kps * kp_scale, # Scale Kp
                    np.zeros_like(config.control.kds),
                    current_joint_vel,
                    config.control.kds * kd_scale, # Scale Kd
                    torque_limits=torque_limits
                )
                if config.control.joint_ids_map is not None:
                    for i, joint_id in enumerate(config.control.joint_ids_map):
                        self.data.ctrl[joint_id] = tau[i]
                else:
                    self.data.ctrl[:config.num_joints] = tau
                total_torque += tau
                mujoco.mj_step(self.model, self.data)
            if self._render_enabled and self.viewer is not None and self.viewer.is_running():
                self.viewer.sync()
        self._last_action = action.copy()
        self._step_counter += 1
        self._sim_time = self._step_counter * config.simulation.control_dt
        self.obs_builder.update_last_action(action)
        avg_torque = total_torque / config.simulation.control_decimation
        qpos, qvel = self.get_state()
        collisions = []
        _gids = self._ground_geom_ids
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1 = contact.geom1
            geom2 = contact.geom2
            if geom1 in _gids or geom2 in _gids:
                continue
            body1 = self.model.body(self.model.geom_bodyid[geom1]).name
            body2 = self.model.body(self.model.geom_bodyid[geom2]).name
            collisions.append((body1, body2))
        info = {
            'is_injected': is_injected,
            'action_bias_applied': (action_bias is not None) or (target_trap is not None),
            'applied_bias': applied_bias_in_action_space,
            "collisions": collisions,
            "joint_torques": self.data.ctrl[:config.num_joints].copy() if self.data.ctrl is not None else [],
            "joint_targets": self._target_dof_pos.copy() if self._target_dof_pos is not None else []
        }
        result = StepResult(
            obs=obs,
            qpos=qpos,
            qvel=qvel,
            action=action,
            torque=avg_torque,
            step_count=self._step_counter,
            sim_time=self._sim_time,
            # info={'is_injected': is_injected}
            info=info
        )
        if self._recording and self._current_trajectory is not None:
            frame = TrajectoryFrame(
                step=self._step_counter,
                sim_time=self._sim_time,
                qpos=qpos,
                qvel=qvel,
                action=action,
                torque=avg_torque,
                target_pos=self._target_dof_pos.copy(),
                obs=obs,
                is_injected=is_injected,
                injection_delta=injection_delta
            )
            self._current_trajectory.append(frame)
        return result

    def _compute_consistency_metrics(
        self,
        enforce_double_support: bool = True,
        eps_base_vz: float = 0.15,
        eps_base_angvel: float = 1.5,
        eps_foot_height: float = 0.02, # 2cm
        eps_penetration: float = -0.005, # 5mm
        eps_qd_norm: float = 0.5
    ) -> ConsistencyMetrics:
        qpos, qvel = self.get_state()
        is_nan = np.isnan(qpos).any() or np.isnan(qvel).any()
        base_vz = qvel[2]
        base_w_norm = np.linalg.norm(qvel[3:6])
        base_z = qpos[2]
        base_ok = (abs(base_vz) < eps_base_vz) and (base_w_norm < eps_base_angvel)
        try:
            pos_l = self.compute_foot_position(qpos[7:], 'left')
            pos_r = self.compute_foot_position(qpos[7:], 'right')
            h_l, h_r = pos_l[2], pos_r[2]
        except:
            h_l, h_r = 0.0, 0.0 # Fallback
        foot_ok = (h_l < eps_foot_height) and (h_r < eps_foot_height)
        min_dist = 1.0
        for i in range(self.data.ncon):
            d = self.data.contact[i].dist
            if d < min_dist:
                min_dist = d
        penetration_ok = min_dist > eps_penetration
        ctrl = self.data.ctrl[:self.config.num_joints]
        max_tau = np.max(np.abs(ctrl)) if len(ctrl) > 0 else 0.0
        contact_exploded = is_nan or (abs(base_vz) > 5.0) or (max_tau > 500.0)
        stable_now = (not is_nan) and base_ok and foot_ok and penetration_ok and \
                     (np.linalg.norm(qvel[6:]) < eps_qd_norm)
        # Flags
        flags = []
        if is_nan: flags.append("NAN")
        if not base_ok: flags.append("BASE_UNSTABLE")
        if not foot_ok: flags.append("FOOT_HIGH")
        if not penetration_ok: flags.append("PENETRATION")
        if contact_exploded: flags.append("EXPLODED")
        return ConsistencyMetrics(
            nan=is_nan, base_ok=base_ok, foot_ok=foot_ok,
            penetration_ok=penetration_ok, contact_exploded=contact_exploded,
            stable_now=stable_now, base_z=base_z, base_vz=base_vz,
            base_w_norm=base_w_norm, foot_heights=(h_l, h_r),
            min_penetration=min_dist, max_tau=max_tau,
            flags="|".join(flags) if flags else "OK"
        )

    def _probe_teleport_impulse(
        self,
        n: int,
        *,
        qvel_threshold: float = 0.1,           # rad/s (norm over n joints)
        vz_delta_threshold: float = 0.02,
        contact_force_threshold: float = 50.0, # N
        penetration_threshold_mm: float = 1.0, # mm
    ) -> dict:
        """
        ────
        ────
          base_vz ≈ g·dt_sim,  qvel_joint ≈ 0,  max_cf ≈ 0,  penetration ≈ 0
        ────
        """
        import mujoco
        model, data = self.model, self.data
        q0 = data.qpos.copy()
        v0 = data.qvel.copy()
        a0 = data.qacc.copy()
        c0 = data.ctrl.copy()
        t0 = float(data.time)
        max_pen_before_mm = 0.0
        for i in range(int(data.ncon)):
            dist = float(data.contact[i].dist)
            if dist < 0.0:
                max_pen_before_mm = max(max_pen_before_mm, -dist * 1000.0)
        ncon_before = int(data.ncon)
        # ── 2) single zero-torque step ───────────────────────────────────
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        dt_sim = float(model.opt.timestep)
        g_z = float(model.opt.gravity[2])
        base_vz_expected = g_z * dt_sim
        qvel_joint_norm_after = float(np.linalg.norm(data.qvel[6:6 + n]))
        qvel_base_norm_after = float(np.linalg.norm(data.qvel[0:6]))
        base_vz_after = float(data.qvel[2])
        base_vz_delta = base_vz_after - base_vz_expected
        max_cf = 0.0
        for i in range(int(data.ncon)):
            ft = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, ft)
            max_cf = max(max_cf, float(np.linalg.norm(ft[:3])))
        ncon_after_probe = int(data.ncon)
        triggers = []
        if qvel_joint_norm_after > qvel_threshold:
            triggers.append("qvel_joint")
        if abs(base_vz_delta) > vz_delta_threshold:
            triggers.append("base_vz_delta")
        if max_cf > contact_force_threshold:
            triggers.append("contact_force")
        if max_pen_before_mm > penetration_threshold_mm:
            triggers.append("penetration")
        is_anomalous = len(triggers) > 0
        # ── 4) restore snapshot + refresh derived quantities ─────────────
        data.qpos[:] = q0
        data.qvel[:] = v0
        data.qacc[:] = a0
        data.ctrl[:] = c0
        data.time = t0
        mujoco.mj_forward(model, data)
        return {
            "dt_sim": dt_sim,
            "gravity_z": g_z,
            "base_vz_expected": base_vz_expected,
            "base_vz_after": base_vz_after,
            "base_vz_delta": base_vz_delta,
            "qvel_joint_norm_after": qvel_joint_norm_after,
            "qvel_base_norm_after": qvel_base_norm_after,
            "max_contact_f_after": max_cf,
            "ncon_before": ncon_before,
            "ncon_after_probe": ncon_after_probe,
            "max_penetration_before_mm": max_pen_before_mm,
            "is_anomalous": is_anomalous,
            "triggers": triggers,
            "thresholds": {
                "qvel_joint": qvel_threshold,
                "base_vz_delta": vz_delta_threshold,
                "contact_force_N": contact_force_threshold,
                "penetration_mm": penetration_threshold_mm,
            },
        }

    def teleport_init_to_pose(
        self,
        q_target,
        *,
        settle_steps: int = 5,
        settle_kp_scale: float = 1.0,
        settle_kd_scale: float = 2.0,
        torque_limits=None,
        probe_impulse: bool = True,
    ):
        """
        ──────────────────────────────────
        ────
        ────
        (ok: bool, diag: dict)
        """
        import mujoco
        if self.model is None or self.data is None:
            raise RuntimeError("Executor not initialized")
        if self._state != ExecutorState.RUNNING:
            raise RuntimeError(f"Executor not running: {self._state}")
        cfg = self.config
        n   = cfg.num_joints
        q_target = np.asarray(q_target, dtype=np.float32).reshape(n)
        diag: dict = {"phase": "TELEPORT_INIT", "q_target": q_target.tolist()}
        if torque_limits is None:
            _tl = getattr(cfg.control, 'torque_limits', None)
            torque_limits = np.full(n, 80.0, dtype=np.float32) if _tl is None else np.asarray(_tl, dtype=np.float32)
        jmap = getattr(cfg.control, 'joint_ids_map', None)
        if jmap is not None:
            POLICY_TO_SDK = np.argsort(np.asarray(jmap, dtype=np.int32)).astype(np.int32)
            q_target_mj = q_target[POLICY_TO_SDK]
        else:
            q_target_mj = q_target.copy()
        try:
            base_z = float(self._align_base_to_ground(q_target_mj))
        except Exception as e:
            diag["error"] = f"align_base_to_ground failed: {e}"
            return False, diag
        qpos = self.data.qpos.copy()
        qvel = np.zeros_like(self.data.qvel)
        qpos[0] = 0.0
        qpos[1] = 0.0
        qpos[2] = base_z
        qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        qpos[7:7+n] = q_target_mj
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            diag["error"] = "nan/inf after teleport"
            return False, diag
        diag.update({
            "phase": "TELEPORT_DONE",
            "base_z": base_z,
            "ncon_after_teleport": int(self.data.ncon),
        })
        #       base_vz ≈ g·dt_sim, qvel_joint ≈ 0, max_cf ≈ 0, penetration ≈ 0
        if probe_impulse:
            try:
                diag["impulse_probe"] = self._probe_teleport_impulse(n)
                if diag["impulse_probe"]["is_anomalous"]:
                    ip = diag["impulse_probe"]
                    logger.warning(
                        "[TELEPORT_IMPULSE] non-physical impulse detected | "
                        f"triggers={ip['triggers']}  "
                        f"qvel_j={ip['qvel_joint_norm_after']:.4f}  "
                        f"base_vz={ip['base_vz_after']:+.4f} "
                        f"(expected {ip['base_vz_expected']:+.4f}, "
                        f"delta={ip['base_vz_delta']:+.4f})  "
                        f"max_cf={ip['max_contact_f_after']:.1f}N  "
                        f"pen={ip['max_penetration_before_mm']:.2f}mm"
                    )
            except Exception as e:
                diag["impulse_probe"] = {"error": str(e)}
                logger.warning(f"[TELEPORT_IMPULSE] probe failed: {e}")
        cfg = self.config
        _default = np.asarray(cfg.control.default_joint_pos, dtype=np.float32)
        _scale   = np.asarray(cfg.control.action_scale,      dtype=np.float32)
        _safe_scale = np.where(np.abs(_scale) < 1e-9, 1.0, _scale)
        if cfg.control.action_offset is not None:
            # target = a * scale + offset → a = (q_target - offset) / scale
            _offset = np.asarray(cfg.control.action_offset, dtype=np.float32)
            _a_target = ((q_target - _offset) / _safe_scale).astype(np.float32)
        else:
            # target = a * scale + default → a = (q_target - default) / scale
            _a_target = ((q_target - _default) / _safe_scale).astype(np.float32)
        for si in range(settle_steps):
            self.step(
                external_action=_a_target,
                kp_scale=settle_kp_scale,
                kd_scale=settle_kd_scale,
                torque_limits=torque_limits,
            )
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                diag.update({"error": "nan/inf during settle", "settle_step": si})
                return False, diag
        _uses_episode_29 = (
            self.config is not None and
            self.config.num_joints == 29 and
            self.config.control.joint_ids_map is not None
        )
        try:
            self._last_action = np.zeros(n, dtype=np.float32)
        except Exception:
            pass
        if not _uses_episode_29:
            try:
                _hist_len = int(self.obs_builder.config.terms[0].config.history_length)
            except Exception:
                _hist_len = 1
            for _ in range(max(_hist_len, 1)):
                self.step(external_action=_a_target,
                          kp_scale=1.0, kd_scale=1.0, torque_limits=torque_limits)
                try:
                    self._last_action = np.zeros(n, dtype=np.float32)
                    self.obs_builder.update_last_action(self._last_action)
                except Exception:
                    pass
        q_actual_mj = self.data.qpos[7:7+n].copy()
        q_err = float(np.linalg.norm(q_target_mj - q_actual_mj))
        logger.info(
            f"[TELEPORT_DIAG] DONE | "
            f"base_z={float(self.data.qpos[2]):.4f}  "
            f"base_vz={float(self.data.qvel[2]):.4f}  "
            f"q_err_mj={q_err:.4f}  "
            f"ncon={int(self.data.ncon)}  "
            f"settle_steps={settle_steps}  "
            f"path={'episode_29' if _uses_episode_29 else 'obs_builder'}"
        )
        diag.update({
            "phase": "DONE",
            "base_z_final": float(self.data.qpos[2]),
            "base_vz_final": float(self.data.qvel[2]),
            "q_err_mj": q_err,
            "ncon_final": int(self.data.ncon),
        })
        # ── Step 7: Takeover Snapshot ────────────────────────────────────
        takeover: dict = {
            "settle_config": {
                "settle_steps": int(settle_steps),
                "settle_kp_scale": float(settle_kp_scale),
                "settle_kd_scale": float(settle_kd_scale),
            },
            "state": {
                "sim_time":     float(self.data.time),
                "qpos":         self.data.qpos.copy().tolist(),   # len = nq
                "qvel":         self.data.qvel.copy().tolist(),   # len = nv
                "base_pos":     self.data.qpos[0:3].copy().tolist(),
                "base_quat_wxyz": self.data.qpos[3:7].copy().tolist(),
                "base_lin_vel": self.data.qvel[0:3].copy().tolist(),
                "base_ang_vel": self.data.qvel[3:6].copy().tolist(),
                "joint_q_mj":   self.data.qpos[7:7 + n].copy().tolist(),
                "joint_dq_mj":  self.data.qvel[6:6 + n].copy().tolist(),
                "ncon":         int(self.data.ncon),
            },
            "mutation_target_mj": q_target_mj.tolist(),
            "q_err_mj": q_err,
            "obs_first": None,
            "last_action": None,
            "cmd": None,
            "obs_path": "episode_29" if _uses_episode_29 else "obs_builder",
        }
        try:
            if getattr(self, "_last_action", None) is not None:
                takeover["last_action"] = np.asarray(
                    self._last_action, dtype=np.float32).tolist()
        except Exception:
            pass
        try:
            if getattr(self, "_cmd", None) is not None:
                takeover["cmd"] = np.asarray(
                    self._cmd, dtype=np.float32).tolist()
        except Exception:
            pass
        try:
            if _uses_episode_29:
                ctrl_cfg = self.config.control
                SDK_TO_POLICY = np.asarray(ctrl_cfg.joint_ids_map, dtype=np.int32)
                default_policy = np.asarray(ctrl_cfg.default_joint_pos, dtype=np.float32)
                ang_vel_scale, dof_vel_scale = 0.2, 0.05
                try:
                    for term in self.obs_builder.config.terms:
                        cls_name = type(term).__name__.lower()
                        cfg_obj = getattr(term, 'config', None)
                        if cfg_obj is None:
                            continue
                        scale_val = float(getattr(cfg_obj, 'scale', 0.0))
                        if 'angvel' in cls_name or 'ang_vel' in cls_name:
                            ang_vel_scale = scale_val
                        elif 'jointvel' in cls_name or 'joint_vel' in cls_name:
                            dof_vel_scale = scale_val
                except Exception:
                    pass
                H = 5
                try:
                    H = int(self.obs_builder.config.terms[0].config.history_length)
                except Exception:
                    pass
                qw, qx, qy, qz = (float(x) for x in self.data.qpos[3:7])
                grav = np.array([
                    2.0 * (-qz * qx + qw * qy),
                    -2.0 * (qz * qy + qw * qx),
                    -1.0 + 2.0 * (qx * qx + qy * qy),
                ], dtype=np.float32)
                ang_vel = self.data.qvel[3:6].copy().astype(np.float32) * ang_vel_scale
                jp_rel  = self.data.qpos[7:7 + n].copy().astype(np.float32)[SDK_TO_POLICY] - default_policy
                jv_rel  = self.data.qvel[6:6 + n].copy().astype(np.float32)[SDK_TO_POLICY] * dof_vel_scale
                cmd_vec = (np.asarray(self._cmd, dtype=np.float32)
                           if getattr(self, "_cmd", None) is not None
                           else np.zeros(3, dtype=np.float32))
                last_act = np.zeros(n, dtype=np.float32)
                obs_first = np.concatenate([
                    np.tile(ang_vel, H),
                    np.tile(grav,    H),
                    np.tile(cmd_vec, H),
                    np.tile(jp_rel,  H),
                    np.tile(jv_rel,  H),
                    np.tile(last_act, H),
                ]).astype(np.float32)
                takeover["obs_first"] = obs_first.tolist()
                takeover["obs_first_shape"] = [int(obs_first.shape[0])]
                takeover["obs_first_meta"] = {
                    "history_length": H,
                    "ang_vel_scale": float(ang_vel_scale),
                    "dof_vel_scale": float(dof_vel_scale),
                    "layout": ["ang_vel*H", "grav*H", "cmd*H",
                               "jp_rel*H", "jv_rel*H", "last_act*H"],
                }
            elif getattr(self, "obs_builder", None) is not None:
                obs = self.obs_builder.build(
                    qpos=self.data.qpos,
                    qvel=self.data.qvel,
                    sim_time=getattr(self, "_sim_time", self.data.time),
                    cmd=self._cmd,
                    action=self._last_action,
                )
                takeover["obs_first"] = np.asarray(obs, dtype=np.float32).tolist()
                takeover["obs_first_shape"] = list(np.shape(obs))
        except Exception as e:
            takeover["obs_first_error"] = f"{type(e).__name__}: {e}"
        diag["takeover"] = takeover
        return True, diag

    def run_episode_29(
        self,
        max_steps: Optional[int] = None,
        warmup_steps: int = 0,
        mutation_callback: Optional[Callable[[np.ndarray], Any]] = None,
        step_callback: Optional[Callable[[StepResult], bool]] = None,
        reset_at_start: bool = True,
        cmd: Optional[np.ndarray] = None,
    ) -> Trajectory:
        if self.model is None or self.data is None:
            raise RuntimeError("Executor not initialized")
        if not HAS_TORCH or self.policy is None:
            raise RuntimeError("Policy not loaded (run_episode_29 requires a loaded policy)")
        config    = self.config
        n         = config.num_joints          # 29
        sim_cfg   = config.simulation
        ctrl_cfg  = config.control
        if max_steps is None:
            max_steps = int(sim_cfg.duration / sim_cfg.control_dt)
        SDK_TO_POLICY = np.asarray(ctrl_cfg.joint_ids_map, dtype=np.int32)  # (29,)
        POLICY_TO_SDK = np.argsort(SDK_TO_POLICY).astype(np.int32)
        kps_sdk = ctrl_cfg.kps[POLICY_TO_SDK].astype(np.float32)
        kds_sdk = ctrl_cfg.kds[POLICY_TO_SDK].astype(np.float32)
        print(f"DEBUG: kps_sdk (SDK order) = {kps_sdk}")
        _torque_lim = getattr(ctrl_cfg, 'torque_limits', None)
        if _torque_lim is None:
            _torque_lim = np.full(n, 80.0, dtype=np.float32)
        else:
            _torque_lim = np.asarray(_torque_lim, dtype=np.float32)[POLICY_TO_SDK]
        action_scale  = np.asarray(ctrl_cfg.action_scale,  dtype=np.float32)
        default_policy = np.asarray(ctrl_cfg.default_joint_pos, dtype=np.float32)
        if ctrl_cfg.action_offset is not None:
            offset_policy = np.asarray(ctrl_cfg.action_offset, dtype=np.float32)
        else:
            offset_policy = default_policy.copy()
        ang_vel_scale = 0.2
        dof_vel_scale = 0.05
        try:
            for term in self.obs_builder.config.terms:
                cls_name = type(term).__name__.lower()
                cfg_obj  = getattr(term, 'config', None)
                if cfg_obj is None:
                    continue
                scale_val = float(getattr(cfg_obj, 'scale', 0.0))
                if 'angvel' in cls_name or 'ang_vel' in cls_name:
                    ang_vel_scale = scale_val
                elif 'jointvel' in cls_name or 'joint_vel' in cls_name:
                    dof_vel_scale = scale_val
        except Exception:
            pass
        H = 5
        try:
            H = int(self.obs_builder.config.terms[0].config.history_length)
        except Exception:
            pass
        if cmd is not None:
            cmd_vec = np.asarray(cmd, dtype=np.float32)
            self._cmd = cmd_vec.copy()
        else:
            cmd_vec = np.asarray(self._cmd, dtype=np.float32)
        if reset_at_start:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[7:7+n] = default_policy[POLICY_TO_SDK]
            self.data.qpos[2] = self._align_base_to_ground(default_policy[POLICY_TO_SDK])
            mujoco.mj_forward(self.model, self.data)
            self._step_counter = 0
            self._sim_time     = 0.0
        obs_ang_vel  = deque(maxlen=3  * H)
        obs_grav     = deque(maxlen=3  * H)
        obs_cmd      = deque(maxlen=3  * H)
        obs_jp_rel   = deque(maxlen=n  * H)
        obs_jv_rel   = deque(maxlen=n  * H)
        obs_last_act = deque(maxlen=n  * H)
        if reset_at_start:
            for _ in range(3 * H):
                obs_ang_vel.append(0.0)
                obs_grav.append(0.0)
                obs_cmd.append(0.0)
            for _ in range(n * H):
                obs_jp_rel.append(0.0)
                obs_jv_rel.append(0.0)
                obs_last_act.append(0.0)
        else:
            def _gravity_vec_local(quat_wxyz):
                qw, qx, qy, qz = quat_wxyz
                return np.array([
                    2.0 * (-qz * qx + qw * qy),
                    -2.0 * (qz * qy + qw * qx),
                    -1.0 + 2.0 * (qx * qx + qy * qy),
                ], dtype=np.float32)
            _cur_ang_vel = self.data.qvel[3:6].copy() * ang_vel_scale
            _cur_grav    = _gravity_vec_local(self.data.qpos[3:7].copy())
            _cur_jp_rel  = self.data.qpos[7:7+n].copy()[SDK_TO_POLICY] - default_policy
            _cur_jv_rel  = self.data.qvel[6:6+n].copy()[SDK_TO_POLICY] * dof_vel_scale
            _cur_act     = np.zeros(n, dtype=np.float32)
            for _ in range(H):
                for v in _cur_ang_vel: obs_ang_vel.append(float(v))
                for v in _cur_grav:    obs_grav.append(float(v))
                for v in cmd_vec:      obs_cmd.append(float(v))
                for v in _cur_jp_rel:  obs_jp_rel.append(float(v))
                for v in _cur_jv_rel:  obs_jv_rel.append(float(v))
                for v in _cur_act:     obs_last_act.append(float(v))
            logger.info(
                f"[EP29_DIAG] HOT_START filled | "
                f"base_z={float(self.data.qpos[2]):.4f}  "
                f"grav={np.round(_cur_grav, 3).tolist()}  "
                f"jp_rel_norm={float(np.linalg.norm(_cur_jp_rel)):.4f}  "
                f"jv_norm={float(np.linalg.norm(_cur_jv_rel)):.4f}"
            )
        def _gravity_vec(quat_wxyz: np.ndarray) -> np.ndarray:
            qw, qx, qy, qz = quat_wxyz
            return np.array([
                2.0 * (-qz * qx + qw * qy),
                -2.0 * (qz * qy + qw * qx),
                -1.0 + 2.0 * (qx * qx + qy * qy),
            ], dtype=np.float32)
        action           = np.zeros(n, dtype=np.float32)
        target_sdk       = default_policy[POLICY_TO_SDK].copy()
        _policy_device   = self._get_policy_device()
        self._state          = ExecutorState.RUNNING
        self._last_action    = np.zeros(n, dtype=np.float32)
        self._injection_pending = False
        self.start_recording()
        for policy_step in range(max_steps):
            if self._state != ExecutorState.RUNNING:
                break
            action_bias   = None
            target_trap   = None
            is_injected   = False
            injection_delta = None
            applied_bias_action_space = None
            injection_delta = self._apply_injection()
            is_injected     = injection_delta is not None
            for v in action:
                obs_last_act.append(float(v))
            base_ang_vel = self.data.qvel[3:6].copy() * ang_vel_scale
            for v in base_ang_vel:
                obs_ang_vel.append(float(v))
            grav = _gravity_vec(self.data.qpos[3:7].copy())
            for v in grav:
                obs_grav.append(float(v))
            for v in cmd_vec:
                obs_cmd.append(float(v))
            jp_rel = self.data.qpos[7:7+n].copy()[SDK_TO_POLICY] - default_policy
            for v in jp_rel:
                obs_jp_rel.append(float(v))
            jv_rel = self.data.qvel[6:6+n].copy()[SDK_TO_POLICY] * dof_vel_scale
            for v in jv_rel:
                obs_jv_rel.append(float(v))
            obs_array = np.array(
                list(obs_ang_vel) +
                list(obs_grav)    +
                list(obs_cmd)     +
                list(obs_jp_rel)  +
                list(obs_jv_rel)  +
                list(obs_last_act),
                dtype=np.float32,
            )  # shape: (3H + 3H + 3H + nH + nH + nH,) = 480
            obs_tensor = torch.from_numpy(obs_array).unsqueeze(0).to(_policy_device)
            with torch.no_grad():
                action = self.policy(obs_tensor).cpu().numpy().squeeze()
            if policy_step < 3:
                _q_now = self.data.qpos[7:7+n].copy()[SDK_TO_POLICY]
                logger.info(
                    f"[EP29_DIAG] step={policy_step} | "
                    f"base_z={float(self.data.qpos[2]):.4f}  "
                    f"base_vz={float(self.data.qvel[2]):.4f}  "
                    f"grav=[{self.data.qpos[3:7]}→{list(obs_grav)[-3:]}]  "
                    f"jp_rel_norm={float(np.linalg.norm(_q_now - default_policy)):.4f}  "
                    f"action_norm={float(np.linalg.norm(action)):.4f}  "
                    f"action[:4]={np.round(action[:4], 3).tolist()}"
                )
            #            target_sdk    = target_policy[POLICY_TO_SDK]
            target_policy = action * action_scale + offset_policy
            if action_bias is not None:
                target_policy = target_policy + action_bias
                safe_scale = np.where(action_scale == 0, 1.0, action_scale)
                applied_bias_action_space = action_bias / safe_scale
            elif target_trap is not None:
                diff = target_trap - target_policy
                target_policy = target_policy + diff
                safe_scale = np.where(action_scale == 0, 1.0, action_scale)
                applied_bias_action_space = diff / safe_scale
            target_sdk = target_policy[POLICY_TO_SDK].copy()
            total_tau = np.zeros(n, dtype=np.float32)
            with self._viewer_lock:
                for _ in range(sim_cfg.control_decimation):
                    q_sdk  = self.data.qpos[7:7+n]
                    dq_sdk = self.data.qvel[6:6+n]
                    tau = (target_sdk - q_sdk) * kps_sdk + (- dq_sdk) * kds_sdk
                    tau = np.clip(tau, -_torque_lim, _torque_lim)
                    self.data.ctrl[:n] = tau
                    total_tau += tau
                    mujoco.mj_step(self.model, self.data)
                if self._render_enabled and self.viewer is not None and self.viewer.is_running():
                    self.viewer.sync()
            self._last_action    = action.copy()
            self._target_dof_pos = target_policy.copy()
            self._step_counter  += 1
            self._sim_time       = self._step_counter * sim_cfg.control_dt
            avg_tau = total_tau / sim_cfg.control_decimation
            collisions = []
            ignore_kw  = {"floor", "ground", "terrain", "plane", "static", "world"}
            for ci in range(self.data.ncon):
                c   = self.data.contact[ci]
                b1  = self.model.body(self.model.geom_bodyid[c.geom1]).name
                b2  = self.model.body(self.model.geom_bodyid[c.geom2]).name
                if not any(kw in b1.lower() or kw in b2.lower() for kw in ignore_kw):
                    collisions.append((b1, b2))
            qpos, qvel = self.get_state()
            info = {
                'is_injected':           is_injected,
                'action_bias_applied':   (action_bias is not None) or (target_trap is not None),
                'applied_bias':          applied_bias_action_space,
                'collisions':            collisions,
                'joint_torques':         self.data.ctrl[:n].copy(),
                'joint_targets':         target_policy.copy(),
            }
            result = StepResult(
                obs       = obs_array,
                qpos      = qpos,
                qvel      = qvel,
                action    = action,
                torque    = avg_tau,
                step_count= self._step_counter,
                sim_time  = self._sim_time,
                info      = info,
            )
            if self._step_counter == 1:
                print(f"DEBUG: step result \n{result}")
            if self._recording and self._current_trajectory is not None:
                frame = TrajectoryFrame(
                    step      = self._step_counter,
                    sim_time  = self._sim_time,
                    qpos      = qpos,
                    qvel      = qvel,
                    action    = action,
                    torque    = avg_tau,
                    target_pos= target_policy.copy(),
                    obs       = obs_array,
                    is_injected     = is_injected,
                    injection_delta = injection_delta,
                )
                self._current_trajectory.append(frame)
            if step_callback is not None:
                if step_callback(result):
                    self._current_trajectory.terminated = True
                    self._current_trajectory.termination_reason = "external_stop"
                    break
        return self.stop_recording()

    def run_episode(
        self,
        max_steps: Optional[int] = None,
        warmup_steps: int = 20,
        mutation_callback: Optional[Callable[[np.ndarray], Optional[np.ndarray]]] = None,
        step_callback: Optional[Callable[[StepResult], bool]] = None,
        reset_at_start: bool = True
    ) -> Trajectory:
        if (self.config is not None and
                self.config.num_joints == 29 and
                self.config.control.joint_ids_map is not None):
            return self.run_episode_29(
                max_steps       = max_steps,
                warmup_steps    = warmup_steps,
                mutation_callback = mutation_callback,
                step_callback   = step_callback,
                reset_at_start  = reset_at_start,
            )
        config = self.config
        if max_steps is None:
            max_steps = int(config.simulation.duration / config.simulation.control_dt)
        self.start_recording()
        if reset_at_start:
            self.reset()
        for _ in range(warmup_steps):
            self.step()
        for step_idx in range(max_steps):
            action_bias = None
            target_trap = None
            
            if action_bias is not None or target_trap is not None:
                if np.random.rand() < 0.001:
                    print(f"action_bias: {action_bias} \ntarget_trap: {target_trap}")
            result = self.step(action_bias=action_bias, target_trap=target_trap)
            should_terminate = False
            if step_callback is not None:
                should_terminate = step_callback(result)
            if should_terminate:
                self._current_trajectory.terminated = True
                self._current_trajectory.termination_reason = "external_stop"
                break
        return self.stop_recording()

    def start_recording(self):
        self._recording = True
        self._current_trajectory = Trajectory()

    def stop_recording(self) -> Trajectory:
        self._recording = False
        trajectory = self._current_trajectory
        self._current_trajectory = None
        return trajectory

    def set_cmd(self, cmd: np.ndarray):
        self._cmd = cmd.copy()
        self.obs_builder.set_cmd(cmd)

    def get_model_info(self) -> ModelInfo:
        return self.model_info

    @property
    def obs_dim(self) -> int:
        return self.obs_builder.obs_dim if self.obs_builder else 0

    @property
    def action_dim(self) -> int:
        return self.config.num_joints if self.config else 0

    @property
    def current_step(self) -> int:
        return self._step_counter

    @property
    def sim_time(self) -> float:
        return self._sim_time

    @property
    def state(self) -> ExecutorState:
        return self._state

    def pause(self):
        self._state = ExecutorState.PAUSED

    def resume(self):
        self._state = ExecutorState.RUNNING

    def terminate(self):
        self._state = ExecutorState.TERMINATED

    def _cleanup(self):
        self.model = None
        self.data = None
        self.policy = None
        self._initialized = False

    def compute_foot_position(self, q: np.ndarray, foot_name: str,
                               normalized: bool = False) -> np.ndarray:
        if self.model is None: return np.zeros(3)
        num_joints = self.config.num_joints
        q = np.asarray(q, dtype=np.float64)
        if len(q) != num_joints:
            return np.zeros(3)
        backup_qpos = self.data.qpos.copy()
        backup_qvel = self.data.qvel.copy()
        try:
            if normalized:
                if self.config.control.joint_ids_map is not None:
                    _jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
                    q_mj = np.zeros(num_joints, dtype=np.float64)
                    q_mj[_jmap] = q
                else:
                    q_mj = q
                base_z = float(self._align_base_to_ground(q_mj))
                self.data.qpos[0:3]            = [0.0, 0.0, base_z]
                self.data.qpos[3:7]            = [1.0, 0.0, 0.0, 0.0]
                self.data.qpos[7:7+num_joints] = q_mj
                self.data.qvel[:]              = 0.0
            else:
                if self.config.control.joint_ids_map is not None:
                    _jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
                    q_mj = np.zeros(num_joints, dtype=np.float64)
                    q_mj[_jmap] = q
                else:
                    q_mj = q
                self.data.qpos[7:7+num_joints] = q_mj
                self.data.qvel[:]              = 0.0
            mujoco.mj_kinematics(self.model, self.data)
            target_link_name = "left_ankle_roll_link" if foot_name == 'left' else "right_ankle_roll_link"
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, target_link_name)
            if body_id == -1:
                target_link_name = "left_foot" if foot_name == 'left' else "right_foot"
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, target_link_name)
            pos = self.data.xpos[body_id].copy() if body_id != -1 else np.zeros(3)
        except Exception:
            pos = np.zeros(3)
        finally:
            self.data.qpos[:] = backup_qpos
            self.data.qvel[:] = backup_qvel
        return pos

    def compute_base_height(self, q: np.ndarray) -> float:
        if self.model is None:
            return 0.0
        num_joints = self.config.num_joints
        q = np.asarray(q, dtype=np.float64)
        if len(q) != num_joints:
            return 0.0
        backup_qpos = self.data.qpos.copy()
        backup_qvel = self.data.qvel.copy()
        try:
            if self.config.control.joint_ids_map is not None:
                jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
                q_mj = np.zeros(num_joints, dtype=np.float64)
                q_mj[jmap] = q
            else:
                q_mj = q
            self.data.qpos[7:7 + num_joints] = q_mj
            self.data.qvel[:] = 0.0
            mujoco.mj_kinematics(self.model, self.data)
            height = float(self.data.qpos[2])
        except Exception:
            height = float(backup_qpos[2])
        finally:
            self.data.qpos[:] = backup_qpos
            self.data.qvel[:] = backup_qvel
        return height

    def compute_com_position(self, q: np.ndarray, normalized: bool = False) -> np.ndarray:
        import mujoco as _mj
        if self.model is None:
            return np.zeros(3)
        num_joints = self.config.num_joints
        q = np.asarray(q, dtype=np.float64)
        if len(q) != num_joints:
            return np.zeros(3)
        if self.config.control.joint_ids_map is not None:
            jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
            q_mj = np.zeros(num_joints, dtype=np.float64)
            q_mj[jmap] = q
        else:
            q_mj = q
        backup_qpos = self.data.qpos.copy()
        backup_qvel = self.data.qvel.copy()
        try:
            if normalized:
                base_z = float(self._align_base_to_ground(q_mj))
                self.data.qpos[0:3] = [0.0, 0.0, base_z]
                self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[7:7 + num_joints] = q_mj
            self.data.qvel[:] = 0.0
            _mj.mj_kinematics(self.model, self.data)
            _mj.mj_comPos(self.model, self.data)
            com = self.data.subtree_com[0].copy()
            return com
        except Exception:
            return np.zeros(3)
        finally:
            self.data.qpos[:] = backup_qpos
            self.data.qvel[:] = backup_qvel

    def compute_com_jacobian(self, q: np.ndarray, normalized: bool = False) -> np.ndarray:
        import mujoco as _mj
        if self.model is None:
            return np.zeros((3, self.config.num_joints))
        num_joints = self.config.num_joints
        q = np.asarray(q, dtype=np.float64)
        if len(q) != num_joints:
            return np.zeros((3, num_joints))
        # policy → SDK
        if self.config.control.joint_ids_map is not None:
            jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
            q_mj = np.zeros(num_joints, dtype=np.float64)
            q_mj[jmap] = q
        else:
            q_mj = q
        backup_qpos = self.data.qpos.copy()
        backup_qvel = self.data.qvel.copy()
        try:
            if normalized:
                base_z = float(self._align_base_to_ground(q_mj))
                self.data.qpos[0:3] = [0.0, 0.0, base_z]
                self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[7:7+num_joints] = q_mj
            self.data.qvel[:]              = 0.0
            _mj.mj_kinematics(self.model, self.data)
            _mj.mj_comPos(self.model, self.data)
            jacp = np.zeros((3, self.model.nv))
            _mj.mj_jacSubtreeCom(self.model, self.data, jacp, 0)
            jac_joints = jacp[:, 6:6+num_joints].copy()
        except Exception:
            jac_joints = np.zeros((3, num_joints))
        finally:
            self.data.qpos[:] = backup_qpos
            self.data.qvel[:] = backup_qvel
        return jac_joints

    def compute_foot_jacobian(self, q: np.ndarray, foot_name: str,
                               normalized: bool = False) -> np.ndarray:
        if self.model is None: return np.zeros((3, self.config.num_joints))
        num_joints = self.config.num_joints
        q = np.asarray(q, dtype=np.float64)
        if len(q) != num_joints:
            return np.zeros((3, num_joints))
        backup_qpos = self.data.qpos.copy()
        backup_qvel = self.data.qvel.copy()
        try:
            if normalized:
                if self.config.control.joint_ids_map is not None:
                    _jmap = np.asarray(self.config.control.joint_ids_map, dtype=np.int64)
                    q_mj = np.zeros(num_joints, dtype=np.float64)
                    q_mj[_jmap] = q
                else:
                    q_mj = q
                base_z = float(self._align_base_to_ground(q_mj))
                self.data.qpos[0:3]            = [0.0, 0.0, base_z]
                self.data.qpos[3:7]            = [1.0, 0.0, 0.0, 0.0]
                self.data.qpos[7:7+num_joints] = q_mj
                self.data.qvel[:]              = 0.0
            else:
                self.data.qpos[7:7+num_joints] = q
                self.data.qvel[:]              = 0.0
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            jac     = np.zeros((3, self.model.nv))
            jac_rot = np.zeros((3, self.model.nv))
            target_link_name = "left_ankle_roll_link" if foot_name == 'left' else "right_ankle_roll_link"
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, target_link_name)
            if body_id != -1:
                mujoco.mj_jac(self.model, self.data, jac, jac_rot, self.data.xpos[body_id], body_id)
            jac_joints = jac[:, 6:6+num_joints].copy()
        except Exception:
            jac_joints = np.zeros((3, num_joints))
        finally:
            self.data.qpos[:] = backup_qpos
            self.data.qvel[:] = backup_qvel
            mujoco.mj_kinematics(self.model, self.data)
        return jac_joints

def get_executor() -> MuJoCoExecutor:
    return MuJoCoExecutor.get_instance()
