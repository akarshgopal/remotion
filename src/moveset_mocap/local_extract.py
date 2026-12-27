"""Local NVIDIA GEM-X runner tailored for a 16 GB RTX 4060 Ti workstation.

Invokes the official `gem-infer` CLI from NVlabs/GEM-X:
  - Body Motion (`motion-video --task body`) with Contact/IK postprocessing & optional ViPE camera SLAM
  - Optional Hand Pose (`pose-video --task hand`) using EgoHand-v1
and converts the resulting `motion.pt` into a canonical `MotionClip` `.npz`.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Literal, Optional

from moveset_mocap.gemx_adapter import load_gemx_motion_pt


def run_local_gemx(
    video_path: str | Path,
    out_dir: str | Path,
    gemx_repo_dir: str | Path,
    soma_assets_dir: str | Path,
    config_yaml: Optional[str | Path] = None,
    camera_mode: Literal["vipe", "static"] = "vipe",
    extract_hands: bool = False,
    egohand_ckpt: Optional[str | Path] = None,
    hand_detector_onnx: Optional[str | Path] = None,
    postprocess: bool = True,
    device: str = "cuda",
) -> Path:
    """Run NVIDIA GEM-X locally on a 16 GB CUDA GPU and export canonical `motion_clip.npz`."""
    gem_infer = shutil.which("gem-infer")
    if not gem_infer:
        raise RuntimeError(
            "NVIDIA GEM-X (`gem-infer`) is not installed in the active environment.\n"
            "Install it via:\n"
            "  git clone https://github.com/NVlabs/GEM-X.git && cd GEM-X\n"
            "  pip install -e '.[video,hand]'\n"
            "Or run extraction serverless on Modal via `modal run modal_apps/modal_gemx.py`."
        )

    v_path = Path(video_path).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    repo = Path(gemx_repo_dir).resolve()
    cfg = Path(config_yaml).resolve() if config_yaml else (repo / "docs/configs/body_video_native77.yaml")

    motion_pt = out_root / "motion.pt"
    body_cmd = [
        gem_infer,
        "motion-video",
        "--task",
        "body",
        "--input",
        str(v_path),
        "--config",
        str(cfg),
        "--device",
        device,
        "--camera-mode",
        camera_mode,
        "--soma-assets",
        str(Path(soma_assets_dir).resolve()),
        "--output",
        str(motion_pt),
    ]
    if postprocess:
        body_cmd.append("--postprocess")

    def _run_gem(cmd: list[str]) -> None:
        res = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"gem-infer failed (exit {res.returncode}): {' '.join(cmd)}\n"
                f"--- STDOUT ---\n{res.stdout[-2000:]}\n"
                f"--- STDERR ---\n{res.stderr[-2000:]}"
            )

    _run_gem(body_cmd)

    hands_pt: Optional[Path] = None
    if extract_hands:
        if not egohand_ckpt or not hand_detector_onnx:
            raise ValueError(
                "extract_hands=True requires both --egohand-ckpt and --hand-detector-onnx."
            )
        hands_pt = out_root / "hands.pt"
        hand_cmd = [
            gem_infer,
            "pose-video",
            "--task",
            "hand",
            "--input",
            str(v_path),
            "--release",
            "hand",
            "--checkpoint",
            str(Path(egohand_ckpt).resolve()),
            "--hand-detector",
            str(Path(hand_detector_onnx).resolve()),
            "--soma-assets",
            str(Path(soma_assets_dir).resolve()),
            "--device",
            device,
            "--output",
            str(hands_pt),
        ]
        _run_gem(hand_cmd)

    clip = load_gemx_motion_pt(motion_pt, hands_pt_path=hands_pt, fps=30.0)
    return clip.save_npz(out_root / "motion_clip.npz")
