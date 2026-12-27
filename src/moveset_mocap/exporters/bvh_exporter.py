"""Games exporter: Write clean standard BVH files with optional UE5 Manny / Mixamo / Unity
Humanoid bone name remapping, centimeter scaling, and in-place vs. root-motion toggles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from moveset_mocap.frame_builder import quat_wxyz_to_xyzw
from moveset_mocap.schema import FrameSpec, MotionClip


def export_bvh(
    clip: MotionClip,
    out_path: str | Path,
    frame: Optional[FrameSpec] = None,
    rig_preset: Optional[str] = None,
    scale: float = 100.0,  # meters -> centimeters (UE5 / Blender / Maya standard)
    in_place: bool = False,
) -> Path:
    """Export a `MotionClip` to standard BioVision Hierarchy (`.bvh`).

    Args:
        clip: Canonical Y-up MotionClip.
        out_path: Destination `.bvh` path.
        frame: Optional FrameSpec for looking up `rig_preset` bone name remappings.
        rig_preset: Preset key inside `frame.rig_presets` (e.g. 'ue5_manny', 'mixamo', 'unity_humanoid').
        scale: Unit multiplier (100.0 converts meters -> centimeters for UE5/FBX).
        in_place: If True, zeroes horizontal XZ root translation while keeping vertical hop/bounce.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    name_map: Dict[str, str] = {}
    if frame is not None and rig_preset is not None:
        if rig_preset not in frame.rig_presets:
            raise KeyError(
                f"Rig preset '{rig_preset}' not found in FrameSpec '{frame.name}'. "
                f"Available: {list(frame.rig_presets.keys())}"
            )
        name_map = frame.rig_presets[rig_preset]

    J = clip.num_joints
    children: Dict[int, List[int]] = {i: [] for i in range(J)}
    for i in range(1, J):
        p = int(clip.parents[i])
        children[p].append(i)

    # Depth-first traversal order so HIERARCHY matches MOTION column order exactly
    dfs_order: List[int] = []
    lines: List[str] = ["HIERARCHY"]

    def write_joint(j_idx: int, depth: int) -> None:
        indent = "  " * depth
        raw_name = clip.joint_names[j_idx]
        bone_name = name_map.get(raw_name, raw_name)
        dfs_order.append(j_idx)

        tag = "ROOT" if depth == 0 else "JOINT"
        lines.append(f"{indent}{tag} {bone_name}")
        lines.append(f"{indent}{{")
        off = clip.offsets[j_idx] * scale
        if depth == 0:
            # Root offset is 0 0 0 because world root position lives in X/Y/Zposition channels
            lines.append(f"{indent}  OFFSET 0.000000 0.000000 0.000000")
            lines.append(
                f"{indent}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
            )
        else:
            lines.append(f"{indent}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
            lines.append(f"{indent}  CHANNELS 3 Zrotation Xrotation Yrotation")

        kids = children[j_idx]
        if kids:
            for c_idx in kids:
                write_joint(c_idx, depth + 1)
        else:
            # End Site stub (10 cm along bone direction or +Y)
            bone_dir = clip.offsets[j_idx]
            norm = float(np.linalg.norm(bone_dir))
            tip = (bone_dir / norm * 0.10 * scale) if norm > 1e-4 else np.array([0.0, 0.10 * scale, 0.0])
            lines.append(f"{indent}  End Site")
            lines.append(f"{indent}  {{")
            lines.append(f"{indent}    OFFSET {tip[0]:.6f} {tip[1]:.6f} {tip[2]:.6f}")
            lines.append(f"{indent}  }}")
        lines.append(f"{indent}}}")

    write_joint(0, 0)

    # MOTION block
    T = clip.num_frames
    frame_time = 1.0 / max(clip.fps, 1e-6)
    lines.append("MOTION")
    lines.append(f"Frames: {T}")
    lines.append(f"Frame Time: {frame_time:.6f}")

    root_pos = clip.root_pos.copy() * scale
    if in_place and T > 0:
        root_pos[:, 0] = root_pos[0, 0]
        root_pos[:, 2] = root_pos[0, 2]

    # Convert all local quaternions (w, x, y, z) -> intrinsic ZXY Euler degrees (BVH standard)
    eulers_zxy = np.zeros((T, J, 3), dtype=np.float64)
    for j in range(J):
        q_xyzw = quat_wxyz_to_xyzw(clip.local_rot_quat[:, j, :])
        eulers_zxy[:, j, :] = Rotation.from_quat(q_xyzw).as_euler("ZXY", degrees=True)

    for t in range(T):
        vals: List[str] = [
            f"{root_pos[t, 0]:.5f}",
            f"{root_pos[t, 1]:.5f}",
            f"{root_pos[t, 2]:.5f}",
        ]
        for j in dfs_order:
            rz, rx, ry = eulers_zxy[t, j]
            vals.append(f"{rz:.4f}")
            vals.append(f"{rx:.4f}")
            vals.append(f"{ry:.4f}")
        lines.append(" ".join(vals))

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
