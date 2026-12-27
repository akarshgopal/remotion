"""Robotics exporters:
  1. `export_mjlab_npz`: Z-up motion tracking `.npz` directly compatible with `mjlab` / BeyondMimic
     (`fps`, `joint_pos`, `joint_vel`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`).
  2. `export_gmr_pkl`: GMR / TWIST / MimicKit `.pkl` (`fps`, `root_pos`, `root_rot`, `dof_pos`, `local_body_pos`, `link_body_list`).
  3. `export_controller_csv`: Flat timestamped CSV (`time_s`, root xyz + quat wxyz + all 1-DoF joint angles in rad)
     matching NVIDIA SOMA-Retargeter / hardware controller replay workflows.
"""

from __future__ import annotations

import csv
import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from moveset_mocap.frame_builder import (
    R_YUP_TO_ZUP,
    R_ZUP_TO_YUP,
    forward_kinematics,
    quat_xyzw_to_wxyz,
    y_up_to_z_up,
)
from moveset_mocap.schema import FrameSpec, MotionClip


def _finite_diff(arr: np.ndarray, fps: float) -> np.ndarray:
    """Central finite difference with first/last edge handling."""
    if arr.shape[0] <= 1:
        return np.zeros_like(arr)
    return np.gradient(arr, 1.0 / fps, axis=0)


def _world_body_states_zup(
    clip: MotionClip,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute world-space Z-up body poses and velocities for all J bodies.

    Returns:
        body_pos_w: (T, J, 3)
        body_quat_w: (T, J, 4) in MuJoCo (w, x, y, z) convention
        body_lin_vel_w: (T, J, 3)
        body_ang_vel_w: (T, J, 3)
    """
    pos_yup, R_yup = forward_kinematics(
        clip.parents, clip.offsets, clip.root_pos, clip.local_rot_quat
    )
    T, J = pos_yup.shape[:2]

    body_pos_w = y_up_to_z_up(pos_yup)
    # Similarity transform R_zup = R_YUP_TO_ZUP @ R_yup @ R_ZUP_TO_YUP
    R_zup = np.einsum("ij,tbjk,kl->tbil", R_YUP_TO_ZUP, R_yup, R_ZUP_TO_YUP)

    q_xyzw = Rotation.from_matrix(R_zup.reshape(-1, 3, 3)).as_quat().reshape(T, J, 4)
    body_quat_w = quat_xyzw_to_wxyz(q_xyzw)

    body_lin_vel_w = _finite_diff(body_pos_w, clip.fps)

    # Angular velocity in world Z-up frame via relative rotation between adjacent frames
    body_ang_vel_w = np.zeros((T, J, 3), dtype=np.float64)
    if T > 1:
        dt = 1.0 / clip.fps
        for j in range(J):
            r_prev = R_zup[:-1, j]
            r_next = R_zup[1:, j]
            # R_next = exp([w]*dt) @ R_prev => dR = R_next @ R_prev^T
            dR = np.einsum("tij,tkj->tik", r_next, r_prev)
            rotvecs = Rotation.from_matrix(dR).as_rotvec()
            body_ang_vel_w[1:, j] = rotvecs / dt
            body_ang_vel_w[0, j] = body_ang_vel_w[1, j]

    return body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w


def export_mjlab_npz(
    clip: MotionClip,
    frame: FrameSpec,
    out_path: str | Path,
) -> Path:
    """Export retargeted motion in `mjlab` / BeyondMimic motion-imitation `.npz` schema."""
    if clip.dof_pos is None:
        raise ValueError("Clip must be retargeted (dof_pos required) before mjlab export.")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w = _world_body_states_zup(clip)
    joint_pos = clip.dof_pos.astype(np.float32)
    joint_vel = _finite_diff(clip.dof_pos, clip.fps).astype(np.float32)

    np.savez_compressed(
        out,
        fps=np.asarray([clip.fps], dtype=np.float32),
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        body_pos_w=body_pos_w.astype(np.float32),
        body_quat_w=body_quat_w.astype(np.float32),
        body_lin_vel_w=body_lin_vel_w.astype(np.float32),
        body_ang_vel_w=body_ang_vel_w.astype(np.float32),
        joint_names=np.asarray(frame.dof_names(), dtype=str),
        body_names=np.asarray([j.name for j in frame.joints], dtype=str),
    )
    return out


def export_gmr_pkl(
    clip: MotionClip,
    frame: FrameSpec,
    out_path: str | Path,
) -> Path:
    """Export retargeted motion in GMR / TWIST / MimicKit `.pkl` format (Z-up, MuJoCo wxyz quat)."""
    if clip.dof_pos is None:
        raise ValueError("Clip must be retargeted (dof_pos required) before GMR PKL export.")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    body_pos_w, body_quat_w, _, _ = _world_body_states_zup(clip)
    root_pos = body_pos_w[:, 0, :].astype(np.float32)
    root_rot = body_quat_w[:, 0, :].astype(np.float32)  # wxyz
    local_body_pos = (body_pos_w - body_pos_w[:, 0:1, :]).astype(np.float32)

    payload = {
        "fps": float(clip.fps),
        "root_pos": root_pos,
        "root_rot": root_rot,
        "dof_pos": clip.dof_pos.astype(np.float32),
        "dof_names": frame.dof_names(),
        "local_body_pos": local_body_pos,
        "link_body_list": [j.name for j in frame.joints],
        "frame_name": frame.name,
    }
    with out.open("wb") as fh:
        pickle.dump(payload, fh)
    return out


def export_controller_csv(
    clip: MotionClip,
    frame: FrameSpec,
    out_path: str | Path,
) -> Path:
    """Export Z-up timestamped CSV (`time_s`, root xyz, root quat wxyz, 1-DoF angles rad)."""
    if clip.dof_pos is None:
        raise ValueError("Clip must be retargeted (dof_pos required) before CSV export.")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    body_pos_w, body_quat_w, _, _ = _world_body_states_zup(clip)
    dof_names = frame.dof_names()
    header = [
        "time_s",
        "root_x",
        "root_y",
        "root_z",
        "root_qw",
        "root_qx",
        "root_qy",
        "root_qz",
        *dof_names,
    ]
    dt = 1.0 / clip.fps
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for t in range(clip.num_frames):
            row = [
                f"{t * dt:.6f}",
                *(f"{v:.6f}" for v in body_pos_w[t, 0]),
                *(f"{v:.6f}" for v in body_quat_w[t, 0]),
                *(f"{v:.6f}" for v in clip.dof_pos[t]),
            ]
            writer.writerow(row)
    return out
