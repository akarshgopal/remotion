"""Stage 1 adapter: Parse NVIDIA GEM-X outputs (SOMA 77-joint / 29-joint `motion.pt` +
optional EgoHand `hands.pt`) into the canonical `MotionClip` representation.

Also provides a physically realistic synthetic acrobatic/combat moveset generator for
offline testing, CI, and validating new FrameSpec YAML limits before spending GPU minutes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from moveset_mocap.frame_builder import forward_kinematics, quat_xyzw_to_wxyz
from moveset_mocap.schema import MotionClip

# Canonical 22-joint core body skeleton extracted from SOMA-77 / SMPL-X.
# Order is topological (parents always precede children).
CANONICAL_BODY_JOINTS: List[Tuple[str, int, Tuple[float, float, float]]] = [
    ("pelvis", -1, (0.0, 0.94, 0.0)),
    ("left_hip", 0, (0.10, -0.05, 0.0)),
    ("right_hip", 0, (-0.10, -0.05, 0.0)),
    ("spine1", 0, (0.0, 0.12, 0.0)),
    ("left_knee", 1, (0.0, -0.43, 0.0)),
    ("right_knee", 2, (0.0, -0.43, 0.0)),
    ("spine2", 3, (0.0, 0.14, 0.0)),
    ("left_ankle", 4, (0.0, -0.42, 0.0)),
    ("right_ankle", 5, (0.0, -0.42, 0.0)),
    ("spine3", 6, (0.0, 0.14, 0.0)),
    ("left_foot_tip", 7, (0.0, -0.04, 0.14)),
    ("right_foot_tip", 8, (0.0, -0.04, 0.14)),
    ("neck", 9, (0.0, 0.16, 0.0)),
    ("left_collar", 9, (0.08, 0.11, 0.0)),
    ("right_collar", 9, (-0.08, 0.11, 0.0)),
    ("head", 12, (0.0, 0.13, 0.0)),
    ("left_shoulder", 13, (0.11, 0.02, 0.0)),
    ("right_shoulder", 14, (-0.11, 0.02, 0.0)),
    ("left_elbow", 16, (0.28, 0.0, 0.0)),
    ("right_elbow", 17, (-0.28, 0.0, 0.0)),
    ("left_wrist", 18, (0.26, 0.0, 0.0)),
    ("right_wrist", 19, (-0.26, 0.0, 0.0)),
]

# Mapping from common SOMA-77 / SMPL-X / BVH joint name aliases to canonical names
SOMA_NAME_ALIASES: Dict[str, str] = {
    "Hips": "pelvis",
    "Pelvis": "pelvis",
    "pelvis": "pelvis",
    "LeftUpLeg": "left_hip",
    "LeftHip": "left_hip",
    "left_hip": "left_hip",
    "RightUpLeg": "right_hip",
    "RightHip": "right_hip",
    "right_hip": "right_hip",
    "Spine": "spine1",
    "Spine1": "spine1",
    "spine1": "spine1",
    "Spine2": "spine2",
    "spine2": "spine2",
    "Spine3": "spine3",
    "Chest": "spine3",
    "spine3": "spine3",
    "LeftLeg": "left_knee",
    "LeftKnee": "left_knee",
    "left_knee": "left_knee",
    "RightLeg": "right_knee",
    "RightKnee": "right_knee",
    "right_knee": "right_knee",
    "LeftFoot": "left_ankle",
    "LeftAnkle": "left_ankle",
    "left_ankle": "left_ankle",
    "RightFoot": "right_ankle",
    "RightAnkle": "right_ankle",
    "right_ankle": "right_ankle",
    "LeftToeBase": "left_foot_tip",
    "RightToeBase": "right_foot_tip",
    "Neck": "neck",
    "neck": "neck",
    "Head": "head",
    "head": "head",
    "LeftShoulder": "left_collar",
    "RightShoulder": "right_collar",
    "LeftArm": "left_shoulder",
    "left_shoulder": "left_shoulder",
    "RightArm": "right_shoulder",
    "right_shoulder": "right_shoulder",
    "LeftForeArm": "left_elbow",
    "left_elbow": "left_elbow",
    "RightForeArm": "right_elbow",
    "right_elbow": "right_elbow",
    "LeftHand": "left_wrist",
    "left_wrist": "left_wrist",
    "RightHand": "right_wrist",
    "right_wrist": "right_wrist",
}


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def _rot_to_quat_wxyz(rot_arr: np.ndarray) -> np.ndarray:
    """Convert axis-angle (..., 3), 3x3 rotation matrix (..., 3, 3), or xyzw/wxyz quat to wxyz."""
    arr = np.asarray(rot_arr, dtype=np.float64)
    if arr.shape[-2:] == (3, 3):
        lead = arr.shape[:-2]
        q_xyzw = Rotation.from_matrix(arr.reshape(-1, 3, 3)).as_quat().reshape(*lead, 4)
        return quat_xyzw_to_wxyz(q_xyzw)
    if arr.shape[-1] == 3:
        lead = arr.shape[:-1]
        q_xyzw = Rotation.from_rotvec(arr.reshape(-1, 3)).as_quat().reshape(*lead, 4)
        return quat_xyzw_to_wxyz(q_xyzw)
    if arr.shape[-1] == 4:
        norm = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.clip(norm, 1e-8, None)
    raise ValueError(f"Unsupported rotation tensor shape: {arr.shape}")


def load_gemx_motion_pt(
    motion_pt_path: str | Path,
    hands_pt_path: Optional[str | Path] = None,
    fps: float = 30.0,
) -> MotionClip:
    """Load an NVIDIA GEM-X `motion.pt` checkpoint output into a canonical `MotionClip`.

    GEM-X `gem-infer motion-video` saves world-space and camera-space SOMA predictions
    (commonly under `pred_world` / `soma_params_global` / `body_pose` + `global_orient` + `transl`
    or `joints_world` / `rotations`). This adapter normalizes those nested dict schemas cleanly.
    """
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to load GEM-X .pt outputs. Install torch or export NPZ on Modal."
        ) from exc

    raw = torch.load(Path(motion_pt_path), map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict in GEM-X output {motion_pt_path}, got {type(raw)}")

    # Unwrap common GEM-X / GVHMR nested keys (`pred_world`, `soma_params_global`, `global`, etc.)
    world = (
        raw.get("pred_world")
        or raw.get("soma_params_global")
        or raw.get("world")
        or raw.get("global")
        or raw
    )

    fps_val = float(raw.get("fps", world.get("fps", fps)))

    # 1) Root translation (T, 3)
    transl_key = next(
        (k for k in ("transl", "root_trans", "root_pos", "trans") if k in world), None
    )
    if transl_key is None:
        raise KeyError(
            f"Could not find root translation key in GEM-X output. Available keys: {list(world.keys())}"
        )
    root_pos = _to_numpy(world[transl_key]).astype(np.float64)
    if root_pos.ndim == 3 and root_pos.shape[0] == 1:
        root_pos = root_pos[0]
    T = root_pos.shape[0]

    # 2) Joint rotations -> (T, J, 4) wxyz
    if "local_rot_quat" in world:
        local_quats = _rot_to_quat_wxyz(_to_numpy(world["local_rot_quat"]))
    elif "global_orient" in world and "body_pose" in world:
        g_ori = _to_numpy(world["global_orient"])
        b_pose = _to_numpy(world["body_pose"])
        if g_ori.ndim == 3 and g_ori.shape[0] == 1:
            g_ori = g_ori[0]
        if b_pose.ndim >= 3 and b_pose.shape[0] == 1 and b_pose.shape[1] == T:
            b_pose = b_pose[0]
        # Reshape flattened axis-angle (T, 3*(J-1)) -> (T, J-1, 3)
        if b_pose.ndim == 2 and b_pose.shape[-1] % 3 == 0:
            b_pose = b_pose.reshape(T, -1, 3)
        if g_ori.ndim == 2 and g_ori.shape[-1] == 3:
            g_ori = g_ori[:, None, :]
        q_root = _rot_to_quat_wxyz(g_ori)
        q_body = _rot_to_quat_wxyz(b_pose)
        local_quats = np.concatenate([q_root, q_body], axis=1)
    elif "rotations" in world:
        local_quats = _rot_to_quat_wxyz(_to_numpy(world["rotations"]))
    else:
        raise KeyError(
            f"Could not find joint rotation keys in GEM-X output. Available keys: {list(world.keys())}"
        )

    J_in = local_quats.shape[1]

    # 3) Joint names, parents, offsets
    raw_names = raw.get("joint_names") or world.get("joint_names")
    if raw_names is not None and len(raw_names) == J_in:
        joint_names = [SOMA_NAME_ALIASES.get(str(n), str(n)) for n in raw_names]
    else:
        # Map leading joints to canonical 22-joint names; preserve extra joints (e.g. fingers in SOMA-77)
        base_names = [entry[0] for entry in CANONICAL_BODY_JOINTS]
        joint_names = [
            base_names[i] if i < len(base_names) else f"soma_joint_{i:02d}" for i in range(J_in)
        ]

    if "parents" in world and len(world["parents"]) == J_in:
        parents = _to_numpy(world["parents"]).astype(np.int32)
    else:
        base_parents = [entry[1] for entry in CANONICAL_BODY_JOINTS]
        parents = np.asarray(
            [base_parents[i] if i < len(base_parents) else 0 for i in range(J_in)],
            dtype=np.int32,
        )

    if "offsets" in world and len(world["offsets"]) == J_in:
        offsets = _to_numpy(world["offsets"]).astype(np.float64)
    else:
        base_offsets = [entry[2] for entry in CANONICAL_BODY_JOINTS]
        offsets = np.asarray(
            [base_offsets[i] if i < len(base_offsets) else (0.0, 0.05, 0.0) for i in range(J_in)],
            dtype=np.float64,
        )

    # 4) Optional world joint positions & foot contact logits
    joint_pos_world = None
    for jk in ("joints_world", "joints", "pred_joints_global", "kp3d"):
        if jk in world:
            jp = _to_numpy(world[jk]).astype(np.float64)
            if jp.ndim == 4 and jp.shape[0] == 1:
                jp = jp[0]
            if jp.shape[:2] == (T, J_in):
                joint_pos_world = jp
                break

    if joint_pos_world is None:
        joint_pos_world, _ = forward_kinematics(parents, offsets, root_pos, local_quats)

    foot_contacts = None
    for ck in ("contact", "foot_contacts", "contacts", "stationary"):
        if ck in world:
            c = _to_numpy(world[ck]).astype(np.float64)
            if c.ndim == 3 and c.shape[0] == 1:
                c = c[0]
            if c.shape[0] == T and c.shape[-1] >= 2:
                # Apply sigmoid if values look like raw logits
                if c.min() < 0.0 or c.max() > 1.0:
                    c = 1.0 / (1.0 + np.exp(-np.clip(c, -20.0, 20.0)))
                foot_contacts = c[:, :2]
                break

    metadata: Dict[str, str] = {"source_file": str(motion_pt_path)}
    if hands_pt_path is not None and Path(hands_pt_path).exists():
        metadata["hands_file"] = str(hands_pt_path)

    return MotionClip(
        fps=fps_val,
        joint_names=joint_names,
        parents=parents,
        offsets=offsets,
        root_pos=root_pos,
        local_rot_quat=local_quats,
        joint_pos_world=joint_pos_world,
        foot_contacts=foot_contacts,
        source_format=f"soma{J_in}",
        metadata=metadata,
    )


def generate_synthetic_moveset(
    duration_sec: float = 3.0,
    fps: float = 30.0,
    style: str = "sword_combo",
) -> MotionClip:
    """Generate a dynamic synthetic combat moveset (lunge + overhead slash + spin kick)
    with intentionally extreme human speeds/angles to stress-test retargeting limits."""
    T = int(round(duration_sec * fps))
    t = np.linspace(0.0, duration_sec, T, endpoint=False)
    J = len(CANONICAL_BODY_JOINTS)

    joint_names = [c[0] for c in CANONICAL_BODY_JOINTS]
    parents = np.asarray([c[1] for c in CANONICAL_BODY_JOINTS], dtype=np.int32)
    offsets = np.asarray([c[2] for c in CANONICAL_BODY_JOINTS], dtype=np.float64)
    idx = {name: i for i, name in enumerate(joint_names)}

    # Root trajectory: forward lunge + small combat hop + recovery
    root_pos = np.zeros((T, 3), dtype=np.float64)
    root_pos[:, 2] = 0.85 * (1.0 - np.cos(np.pi * t / duration_sec))  # forward Z lunge
    hop = np.exp(-((t - 0.55 * duration_sec) / 0.18) ** 2)
    root_pos[:, 1] = 0.94 + 0.35 * hop - 0.08 * np.sin(2.0 * np.pi * t / duration_sec) ** 2
    root_pos[:, 0] = 0.12 * np.sin(2.0 * np.pi * t / duration_sec)

    # Local Euler angles (rad) -> convert to wxyz quats
    eulers = np.zeros((T, J, 3), dtype=np.float64)

    # Torso twist & lean during overhead cleave
    phase = 2.0 * np.pi * t / duration_sec
    eulers[:, idx["pelvis"], 1] = np.deg2rad(35.0 * np.sin(phase))
    eulers[:, idx["spine1"], 0] = np.deg2rad(22.0 * np.sin(phase))
    eulers[:, idx["spine3"], 1] = np.deg2rad(45.0 * np.sin(phase + 0.4))

    # Aggressive right-arm overhead slash (intentionally exceeds heavy_knight shoulder ROM & speed!)
    slash = np.sin(2.5 * phase)
    eulers[:, idx["right_shoulder"], 0] = np.deg2rad(-140.0 * np.maximum(slash, 0.0) + 40.0 * np.maximum(-slash, 0.0))
    eulers[:, idx["right_shoulder"], 2] = np.deg2rad(-135.0 * np.abs(slash))
    eulers[:, idx["right_elbow"], 1] = np.deg2rad(125.0 * (0.5 + 0.5 * np.cos(2.5 * phase)))

    # Counter-balance left arm
    eulers[:, idx["left_shoulder"], 0] = np.deg2rad(-65.0 * np.sin(phase + 1.0))
    eulers[:, idx["left_shoulder"], 2] = np.deg2rad(70.0 * (0.5 + 0.5 * np.sin(phase)))
    eulers[:, idx["left_elbow"], 1] = np.deg2rad(-95.0 * (0.5 + 0.5 * np.sin(phase)))

    # High combat lunge + knee drive
    eulers[:, idx["left_hip"], 0] = np.deg2rad(-85.0 * np.maximum(np.sin(phase), 0.0))
    eulers[:, idx["left_knee"], 0] = np.deg2rad(110.0 * np.maximum(np.sin(phase), 0.0))
    eulers[:, idx["right_hip"], 0] = np.deg2rad(-105.0 * np.maximum(-np.sin(phase), 0.0))
    eulers[:, idx["right_knee"], 0] = np.deg2rad(125.0 * np.maximum(-np.sin(phase), 0.0))

    # Convert to unit quaternions (w, x, y, z)
    q_xyzw = Rotation.from_euler("xyz", eulers.reshape(-1, 3), degrees=False).as_quat()
    local_quats = quat_xyzw_to_wxyz(q_xyzw.reshape(T, J, 4))

    joint_pos_world, _ = forward_kinematics(parents, offsets, root_pos, local_quats)
    # Shift vertically so lowest foot rests cleanly on y = 0 at frame 0
    min_y = min(joint_pos_world[0, idx["left_ankle"], 1], joint_pos_world[0, idx["right_ankle"], 1])
    root_pos[:, 1] -= min_y
    joint_pos_world[:, :, 1] -= min_y

    # Foot contacts: grounded except during mid-combo hop
    left_contact = ((hop < 0.35) & (joint_pos_world[:, idx["left_ankle"], 1] < 0.10)).astype(np.float64)
    right_contact = ((hop < 0.35) & (joint_pos_world[:, idx["right_ankle"], 1] < 0.10)).astype(np.float64)
    foot_contacts = np.stack([left_contact, right_contact], axis=-1)

    return MotionClip(
        fps=fps,
        joint_names=joint_names,
        parents=parents,
        offsets=offsets,
        root_pos=root_pos,
        local_rot_quat=local_quats,
        joint_pos_world=joint_pos_world,
        foot_contacts=foot_contacts,
        source_format="synthetic_soma22",
        metadata={"style": style},
    )
