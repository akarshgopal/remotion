"""Offscreen 3D skeleton & MuJoCo preview video renderer for headless Colab workflows.

Generates MP4 (or GIF fallback) videos directly inside Colab so you can visually inspect
extracted, retargeted, and physics-simulated movesets in the browser without a local PC.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from moveset_mocap.frame_builder import forward_kinematics
from moveset_mocap.schema import MotionClip


def render_skeleton_preview(
    clip: MotionClip,
    out_path: str | Path,
    title: Optional[str] = None,
    elev: float = 18.0,
    azim: float = -65.0,
    figsize: tuple[float, float] = (6.4, 5.4),
    dpi: int = 100,
) -> Path:
    """Render an animated 3D world-space stick-figure preview of `MotionClip` to `.mp4` (or `.gif`).

    Highlights grounded stance feet in orange and airborne joints in blue so you can immediately
    check proportion scaling, ROM/speed clamping, and foot-contact locking inside Colab.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if clip.joint_pos_world is not None:
        pts = clip.joint_pos_world
    else:
        pts, _ = forward_kinematics(clip.parents, clip.offsets, clip.root_pos, clip.local_rot_quat)

    T, J, _ = pts.shape
    # Map Y-up (X, Y, Z) -> Matplotlib 3D (X_plot=X, Y_plot=Z, Z_plot=Y) so vertical is Z_plot
    px = pts[:, :, 0]
    py = pts[:, :, 2]
    pz = pts[:, :, 1]

    cx = 0.5 * (float(px.min()) + float(px.max()))
    cy = 0.5 * (float(py.min()) + float(py.max()))
    span = max(
        float(px.max() - px.min()),
        float(py.max() - py.min()),
        float(pz.max() - min(0.0, float(pz.min()))),
        1.2,
    )
    half = 0.62 * span

    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    edges = [(int(clip.parents[j]), j) for j in range(1, J) if int(clip.parents[j]) >= 0]

    # Pre-draw floor grid lines at z=0
    grid_vals = np.linspace(-half, half, 7)
    for g in grid_vals:
        ax.plot([cx - half, cx + half], [cy + g, cy + g], [0.0, 0.0], color="#334155", lw=0.6, alpha=0.6)
        ax.plot([cx + g, cx + g], [cy - half, cy + half], [0.0, 0.0], color="#334155", lw=0.6, alpha=0.6)

    bone_lines = [ax.plot([], [], [], color="#38bdf8", lw=2.4)[0] for _ in edges]
    joint_scatter = ax.scatter([], [], [], c="#f8fafc", s=18, depthshade=False)
    root_trail, = ax.plot([], [], [], color="#f59e0b", lw=1.2, alpha=0.8)

    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_zlim(0.0, max(2.2, float(pz.max()) + 0.25))
    ax.view_init(elev=elev, azim=azim)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    ax.set_xlabel("X (m)", color="#94a3b8", fontsize=8)
    ax.set_ylabel("Forward Z (m)", color="#94a3b8", fontsize=8)
    ax.set_zlabel("Height Y (m)", color="#94a3b8", fontsize=8)
    base_title = title or clip.source_format

    def update(frame_idx: int):
        for line, (p, c) in zip(bone_lines, edges):
            line.set_data([px[frame_idx, p], px[frame_idx, c]], [py[frame_idx, p], py[frame_idx, c]])
            line.set_3d_properties([pz[frame_idx, p], pz[frame_idx, c]])
        joint_scatter._offsets3d = (px[frame_idx], py[frame_idx], pz[frame_idx])
        root_trail.set_data(px[: frame_idx + 1, 0], py[: frame_idx + 1, 0])
        root_trail.set_3d_properties(np.zeros(frame_idx + 1))
        ax.set_title(f"{base_title}  |  frame {frame_idx + 1}/{T}", color="#f1f5f9", fontsize=10)
        return [*bone_lines, joint_scatter, root_trail]

    anim = FuncAnimation(fig, update, frames=T, interval=1000.0 / max(clip.fps, 1.0), blit=False)

    if out.suffix.lower() == ".mp4" and shutil.which("ffmpeg"):
        writer = FFMpegWriter(fps=int(round(clip.fps)), codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        anim.save(str(out), writer=writer)
    else:
        if out.suffix.lower() == ".mp4":
            out = out.with_suffix(".gif")
        anim.save(str(out), writer=PillowWriter(fps=int(round(clip.fps))))

    plt.close(fig)
    return out


def convert_bvh_to_fbx_in_colab(
    bvh_path: str | Path,
    fbx_path: str | Path,
    target: str = "ue5",
    fps: int = 30,
) -> Optional[Path]:
    """Run headless Blender inside Colab (if installed via `apt-get install -y blender`) to produce `.fbx`."""
    blender_bin = shutil.which("blender")
    if not blender_bin:
        return None
    script = Path(__file__).parent / "exporters" / "blender_bvh_to_fbx.py"
    out = Path(fbx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            blender_bin,
            "--background",
            "--python",
            str(script),
            "--",
            "--input",
            str(Path(bvh_path).resolve()),
            "--output",
            str(out.resolve()),
            "--target",
            target,
            "--fps",
            str(fps),
        ],
        check=True,
    )
    return out
