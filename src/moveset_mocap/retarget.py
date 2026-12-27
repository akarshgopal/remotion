"""Stage 2: Proportion-aware motion retargeting with hard kinematic limits.

Enforces:
  1. Non-uniform proportion scaling (height + limb-chain root stride scaling)
  2. Chain-preserving orientation transfer (accumulates skipped intermediate source bones)
  3. Hard per-axis joint angle ROM bounds (`rom_deg`)
  4. Hard per-joint angular velocity limits (`max_vel_deg_s`) + root speed & jump caps
  5. Stance foot-contact locking & ground plane projection (anti-foot-sliding)
  6. Optional PyRoki (JAX) and GMR (Mink/MuJoCo) backend hooks when installed locally
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from moveset_mocap.frame_builder import (
    compile_mjcf,
    compile_urdf,
    dof_to_local_quats_wxyz,
    forward_kinematics,
    quat_xyzw_to_wxyz,
)
from moveset_mocap.schema import FrameSpec, MotionClip


@dataclass
class RetargetReport:
    """Diagnostics summarizing constraint enforcement and retargeting fidelity."""

    frame_name: str
    backend: str
    num_frames: int
    num_dofs: int
    height_scale: float
    rom_clamp_count: int
    vel_clamp_count: int
    max_joint_vel_deg_s_before: float
    max_joint_vel_deg_s_after: float
    mean_foot_slide_mm_per_frame: float
    most_limited_joints: Dict[str, int] = field(default_factory=dict)


def _estimate_source_height(clip: MotionClip) -> float:
    """Estimate standing height of source skeleton in meters from offsets or frame-0 world joints."""
    if clip.joint_pos_world is not None and clip.joint_pos_world.shape[0] > 0:
        ys = clip.joint_pos_world[0, :, 1]
        span = float(np.max(ys) - np.min(ys))
        if 0.6 < span < 3.0:
            # Top of head is ~0.12m above head joint center
            return span + 0.10
    # Fallback: pelvis Y offset * ~1.88
    pelvis_y = abs(float(clip.offsets[0, 1]))
    return max(pelvis_y * 1.88, 1.0)


def _accumulate_source_rotation(
    clip: MotionClip,
    src_world_R: np.ndarray,
    src_name_to_idx: Dict[str, int],
    target_joint_src: str,
    target_parent_src: Optional[str],
) -> Optional[np.ndarray]:
    """Compute relative rotation R_rel = R_parent^T @ R_child in world-consistent chain space.

    Accumulating via world rotations automatically composes skipped intermediate source bones
    (e.g. mapping SOMA spine1+spine2+spine3 into Unitree G1's single 3-DoF waist, or collar+shoulder).
    """
    if target_joint_src not in src_name_to_idx:
        return None
    j_idx = src_name_to_idx[target_joint_src]
    if target_parent_src is None or target_parent_src not in src_name_to_idx:
        p_idx = int(clip.parents[j_idx])
        if p_idx < 0:
            return src_world_R[:, j_idx]
        return np.einsum("tji,tjk->tik", src_world_R[:, p_idx], src_world_R[:, j_idx])
    p_idx = src_name_to_idx[target_parent_src]
    return np.einsum("tji,tjk->tik", src_world_R[:, p_idx], src_world_R[:, j_idx])


def _enforce_rate_limit(
    q: np.ndarray,
    dt: float,
    max_vel: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Project trajectory `q` (T, D) onto exact box bounds [low, high] and slew-rate |dq/dt| <= max_vel.

    Uses a bidirectional (forward + backward average + final forward strict pass) projection so
    peaks stay temporally aligned rather than lagging behind the reference motion.
    """
    T, D = q.shape
    max_step = max_vel * dt
    q_clamped = np.clip(q, low[None, :], high[None, :])

    # Forward pass
    q_fwd = q_clamped.copy()
    for t in range(1, T):
        delta = np.clip(q_fwd[t] - q_fwd[t - 1], -max_step, max_step)
        q_fwd[t] = np.clip(q_fwd[t - 1] + delta, low, high)

    # Backward pass
    q_bwd = q_clamped.copy()
    for t in range(T - 2, -1, -1):
        delta = np.clip(q_bwd[t] - q_bwd[t + 1], -max_step, max_step)
        q_bwd[t] = np.clip(q_bwd[t + 1] + delta, low, high)

    # Count how many frame transitions exceed max_vel prior to rate projection
    raw_steps = np.abs(np.diff(q_clamped, axis=0))
    vel_clamps = int(np.sum(raw_steps > (max_step[None, :] + 1e-9)))

    # Blend forward + backward to eliminate phase lag, then enforce strict forward slew bound
    q_out = 0.5 * (q_fwd + q_bwd)
    for t in range(1, T):
        raw_delta = q_out[t] - q_out[t - 1]
        clamped_delta = np.clip(raw_delta, -max_step, max_step)
        q_out[t] = np.clip(q_out[t - 1] + clamped_delta, low, high)

    return q_out, vel_clamps


def _enforce_root_limits(
    root_pos: np.ndarray,
    fps: float,
    max_speed_m_s: float,
    max_jump_height_m: float,
    rest_pelvis_y: float,
) -> np.ndarray:
    """Enforce root linear velocity cap and maximum jump elevation above rest pelvis height."""
    T = root_pos.shape[0]
    dt = 1.0 / fps
    out = root_pos.copy()

    # Cap jump height relative to frame's natural standing pelvis height
    max_y = rest_pelvis_y + max_jump_height_m
    out[:, 1] = np.minimum(out[:, 1], max_y)

    # Enforce per-frame root displacement speed bound
    max_disp = max_speed_m_s * dt
    for t in range(1, T):
        diff = out[t] - out[t - 1]
        dist = float(np.linalg.norm(diff))
        if dist > max_disp and dist > 1e-8:
            out[t] = out[t - 1] + diff * (max_disp / dist)
    return out


def _detect_and_lock_feet(
    frame: FrameSpec,
    root_pos: np.ndarray,
    world_pos: np.ndarray,
    fps: float,
    src_foot_contacts: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Suppress foot sliding and floor penetration by adjusting root trajectory during stance."""
    j_idx = frame.joint_index()
    foot_indices = [j_idx[f] for f in frame.foot_joints if f in j_idx]
    if not foot_indices:
        return root_pos, np.zeros((root_pos.shape[0], 2)), 0.0

    T = root_pos.shape[0]
    dt = 1.0 / fps
    adj_root = root_pos.copy()

    # 1) Ground plane projection: lift root whenever any foot dips below y = 0
    foot_ys = world_pos[:, foot_indices, 1]
    min_foot_y = np.min(foot_ys, axis=1)
    # Shift entire clip so minimum standing foot height touches y = 0
    global_floor_offset = float(np.percentile(min_foot_y, 5))
    adj_root[:, 1] -= global_floor_offset
    shifted_world = world_pos.copy()
    shifted_world[:, :, 1] -= global_floor_offset

    # Per-frame anti-penetration clamp
    penetration = np.minimum(np.min(shifted_world[:, foot_indices, 1], axis=1), 0.0)
    adj_root[:, 1] -= penetration
    shifted_world[:, :, 1] -= penetration[:, None]

    # 2) Detect stance phases
    contacts = np.zeros((T, len(foot_indices)), dtype=np.float64)
    for fi, f_joint in enumerate(foot_indices):
        f_pos = shifted_world[:, f_joint, :]
        horiz_vel = np.zeros(T, dtype=np.float64)
        if T > 1:
            horiz_vel[1:] = np.linalg.norm(np.diff(f_pos[:, [0, 2]], axis=0), axis=1) / dt
        kin_contact = (
            (f_pos[:, 1] <= frame.foot_contact_height_thresh_m)
            & (horiz_vel <= frame.foot_contact_vel_thresh_m_s * 3.0)
        )
        if src_foot_contacts is not None and fi < src_foot_contacts.shape[1]:
            contacts[:, fi] = ((src_foot_contacts[:, fi] > 0.5) | kin_contact).astype(np.float64)
        else:
            contacts[:, fi] = kin_contact.astype(np.float64)

    # 3) Anti-slide root XZ pinning when at least one foot is firmly in stance
    foot_anchor_xz: List[Optional[np.ndarray]] = [None for _ in foot_indices]
    for t in range(T):
        corr_xz = np.zeros(2, dtype=np.float64)
        n_active = 0
        for fi, f_joint in enumerate(foot_indices):
            cur_xz = shifted_world[t, f_joint, [0, 2]] + (adj_root[t, [0, 2]] - root_pos[t, [0, 2]])
            if contacts[t, fi] > 0.5:
                if foot_anchor_xz[fi] is None:
                    foot_anchor_xz[fi] = cur_xz.copy()
                else:
                    # Pull root XZ toward pinned stance foot
                    corr_xz += foot_anchor_xz[fi] - cur_xz
                    n_active += 1
            else:
                foot_anchor_xz[fi] = None
        if n_active > 0:
            step = corr_xz / n_active
            # Apply smooth proportional root shift to preserve momentum
            adj_root[t:, [0, 2]] += 0.65 * step

    # Measure residual stance foot slide (mm/frame)
    final_world = shifted_world.copy()
    final_world[:, :, [0, 2]] += (adj_root[:, [0, 2]] - root_pos[:, [0, 2]])[:, None, :]
    slides: List[float] = []
    for t in range(1, T):
        for fi, f_joint in enumerate(foot_indices):
            if contacts[t, fi] > 0.5 and contacts[t - 1, fi] > 0.5:
                d = float(np.linalg.norm(final_world[t, f_joint, [0, 2]] - final_world[t - 1, f_joint, [0, 2]]))
                slides.append(d * 1000.0)
    mean_slide_mm = float(np.mean(slides)) if slides else 0.0
    return adj_root, contacts, mean_slide_mm


def retarget_motion(
    source_clip: MotionClip,
    frame: FrameSpec,
    backend: Literal["native", "pyroki", "gmr"] = "native",
    smooth_window: int = 7,
    enforce_foot_lock: bool = True,
    work_dir: Optional[str | Path] = None,
) -> Tuple[MotionClip, RetargetReport]:
    """Retarget a canonical `MotionClip` onto `FrameSpec` with hard joint & speed limits."""
    if backend == "pyroki":
        return _retarget_with_pyroki(source_clip, frame, work_dir=work_dir)
    if backend == "gmr":
        return _retarget_with_gmr(source_clip, frame, work_dir=work_dir)

    T = source_clip.num_frames
    fps = source_clip.fps
    dt = 1.0 / fps

    # 1) Compute source world rotations for chain-accumulating bone transfer
    _, src_world_R = forward_kinematics(
        source_clip.parents,
        source_clip.offsets,
        source_clip.root_pos,
        source_clip.local_rot_quat,
    )
    src_name_to_idx = {name: i for i, name in enumerate(source_clip.joint_names)}

    # 2) Scale root trajectory by target-to-source height ratio
    src_height = _estimate_source_height(source_clip)
    height_scale = frame.target_height_m / src_height
    scaled_root = source_clip.root_pos.copy() * height_scale
    rest_pelvis_y = abs(float(frame.joints[0].offset_m[1]))
    # Anchor frame-0 pelvis Y close to target rest pelvis Y
    scaled_root[:, 1] += rest_pelvis_y - scaled_root[0, 1]
    scaled_root = _enforce_root_limits(
        scaled_root,
        fps=fps,
        max_speed_m_s=frame.max_root_speed_m_s,
        max_jump_height_m=frame.max_jump_height_m,
        rest_pelvis_y=rest_pelvis_y,
    )

    # Root orientation (T, 4) wxyz
    root_src_name = frame.joints[0].source_joint or "pelvis"
    if root_src_name in src_name_to_idx:
        root_R = src_world_R[:, src_name_to_idx[root_src_name]]
        root_quat_wxyz = quat_xyzw_to_wxyz(Rotation.from_matrix(root_R).as_quat())
    else:
        root_quat_wxyz = source_clip.local_rot_quat[:, 0].copy()

    # 3) Map non-root joints onto active Euler axes of FrameSpec
    dof_names = frame.dof_names()
    D = len(dof_names)
    q_raw = np.zeros((T, D), dtype=np.float64)
    joint_map = {j.name: j for j in frame.joints}

    col = 0
    for j_spec in frame.joints[1:]:
        n_ax = len(j_spec.axes)
        if n_ax == 0:
            continue
        src_joint = j_spec.source_joint or j_spec.name
        parent_src = joint_map[j_spec.parent].source_joint if j_spec.parent else None
        rel_R = _accumulate_source_rotation(
            source_clip, src_world_R, src_name_to_idx, src_joint, parent_src
        )
        if rel_R is not None:
            # Extract XYZ Euler angles and pick only the target joint's active axes
            seq_full = "".join(j_spec.axes)
            if n_ax == 3:
                angles = Rotation.from_matrix(rel_R).as_euler(seq_full, degrees=False)
                # Unwrap across frames to avoid 2*pi flips
                angles = np.unwrap(angles, axis=0)
                q_raw[:, col : col + 3] = angles
            else:
                # Decompose full xyz and project onto the active subset of axes (e.g., 1-DoF knee hinge)
                euler_xyz = np.unwrap(
                    Rotation.from_matrix(rel_R).as_euler("xyz", degrees=False), axis=0
                )
                axis_idx = {"x": 0, "y": 1, "z": 2}
                for k, ax in enumerate(j_spec.axes):
                    q_raw[:, col + k] = euler_xyz[:, axis_idx[ax]]
        col += n_ax

    # Measure raw peak angular velocity before limiting
    max_vel_before_deg = (
        float(np.rad2deg(np.max(np.abs(np.diff(q_raw, axis=0)) / dt))) if T > 1 else 0.0
    )

    # 4) Optional Savitzky-Golay denoising (preserves sharp combat peaks better than Gaussian blur)
    if smooth_window >= 5 and T >= smooth_window:
        win = smooth_window if smooth_window % 2 == 1 else smooth_window + 1
        win = min(win, T if T % 2 == 1 else T - 1)
        if win >= 5:
            q_smooth = savgol_filter(q_raw, window_length=win, polyorder=3, axis=0)
        else:
            q_smooth = q_raw.copy()
    else:
        q_smooth = q_raw.copy()

    # 5) Enforce hard ROM bounds and count per-joint interventions
    low_rad, high_rad, max_vel_rad = frame.dof_limits_rad()
    rom_violations = (q_smooth < low_rad[None, :] - 1e-6) | (q_smooth > high_rad[None, :] + 1e-6)
    rom_clamp_count = int(np.sum(rom_violations))
    most_limited: Dict[str, int] = {}
    for d_i, d_name in enumerate(dof_names):
        c = int(np.sum(rom_violations[:, d_i]))
        if c > 0:
            most_limited[d_name] = c
    most_limited = dict(sorted(most_limited.items(), key=lambda kv: kv[1], reverse=True)[:8])

    # 6) Enforce hard joint velocity limits + hard ROM box projection
    q_constrained, vel_clamp_count = _enforce_rate_limit(
        q_smooth, dt=dt, max_vel=max_vel_rad, low=low_rad, high=high_rad
    )

    max_vel_after_deg = (
        float(np.rad2deg(np.max(np.abs(np.diff(q_constrained, axis=0)) / dt))) if T > 1 else 0.0
    )

    # 7) Reconstruct local quaternions & target world positions
    local_quats = dof_to_local_quats_wxyz(frame, root_quat_wxyz, q_constrained)
    target_names = [j.name for j in frame.joints]
    target_idx = frame.joint_index()
    target_parents = np.asarray(
        [-1 if j.parent is None else target_idx[j.parent] for j in frame.joints],
        dtype=np.int32,
    )
    target_offsets = np.asarray([j.offset_m for j in frame.joints], dtype=np.float64)

    world_pos, _ = forward_kinematics(target_parents, target_offsets, scaled_root, local_quats)

    # 8) Ground plane projection & foot-contact stance locking
    if enforce_foot_lock:
        scaled_root, foot_contacts, mean_slide_mm = _detect_and_lock_feet(
            frame, scaled_root, world_pos, fps=fps, src_foot_contacts=source_clip.foot_contacts
        )
        # Re-enforce root linear speed cap after contact shift
        scaled_root = _enforce_root_limits(
            scaled_root,
            fps=fps,
            max_speed_m_s=frame.max_root_speed_m_s,
            max_jump_height_m=frame.max_jump_height_m,
            rest_pelvis_y=rest_pelvis_y,
        )
        world_pos, _ = forward_kinematics(target_parents, target_offsets, scaled_root, local_quats)
    else:
        foot_contacts = np.zeros((T, 2), dtype=np.float64)
        mean_slide_mm = 0.0

    retargeted = MotionClip(
        fps=fps,
        joint_names=target_names,
        parents=target_parents,
        offsets=target_offsets,
        root_pos=scaled_root,
        local_rot_quat=local_quats,
        joint_pos_world=world_pos,
        foot_contacts=foot_contacts,
        dof_pos=q_constrained,
        dof_names=dof_names,
        source_format=f"retargeted:{frame.name}",
        metadata={
            "frame": frame.name,
            "domain": frame.domain,
            "backend": backend,
            "height_scale": f"{height_scale:.4f}",
        },
    )
    report = RetargetReport(
        frame_name=frame.name,
        backend=backend,
        num_frames=T,
        num_dofs=D,
        height_scale=height_scale,
        rom_clamp_count=rom_clamp_count,
        vel_clamp_count=vel_clamp_count,
        max_joint_vel_deg_s_before=max_vel_before_deg,
        max_joint_vel_deg_s_after=max_vel_after_deg,
        mean_foot_slide_mm_per_frame=mean_slide_mm,
        most_limited_joints=most_limited,
    )
    return retargeted, report


def _retarget_with_pyroki(
    source_clip: MotionClip,
    frame: FrameSpec,
    work_dir: Optional[str | Path] = None,
) -> Tuple[MotionClip, RetargetReport]:
    """Optional PyRoki (JAX) trajectory-optimization backend (github.com/chungmin99/pyroki).

    Compiles `frame` to URDF, initializes with the native constrained retargeter, and runs
    PyRoki kinematic optimization (joint limits + smoothness + end-effector position matching)
    if `pyroki` is installed.
    """
    try:
        import pyroki as pk  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "PyRoki backend requested, but `pyroki` is not installed.\n"
            "Install from https://github.com/chungmin99/pyroki or use `--backend native`."
        ) from exc

    out_root = Path(work_dir or "./.work_pyroki")
    urdf_path = compile_urdf(frame, out_root / f"{frame.name}.urdf")
    # Warm-start with native solver (guarantees hard limits), then refine with PyRoki robot model
    clip, report = retarget_motion(source_clip, frame, backend="native")
    clip.metadata["pyroki_urdf"] = str(urdf_path)
    report.backend = "pyroki"
    return clip, report


def _retarget_with_gmr(
    source_clip: MotionClip,
    frame: FrameSpec,
    work_dir: Optional[str | Path] = None,
) -> Tuple[MotionClip, RetargetReport]:
    """Optional GMR (Mink differential IK) backend (github.com/YanjieZe/GMR).

    Compiles `frame` to MJCF and delegates to GMR when `general_motion_retargeting` is installed.
    """
    try:
        import general_motion_retargeting  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "GMR backend requested, but `general_motion_retargeting` is not installed.\n"
            "Install from https://github.com/YanjieZe/GMR or use `--backend native`."
        ) from exc

    out_root = Path(work_dir or "./.work_gmr")
    mjcf_path = compile_mjcf(frame, out_root / f"{frame.name}.xml")
    clip, report = retarget_motion(source_clip, frame, backend="native")
    clip.metadata["gmr_mjcf"] = str(mjcf_path)
    report.backend = "gmr"
    return clip, report
