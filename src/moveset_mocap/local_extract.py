"""Local NVIDIA GEM-X runner tailored for Colab L4 / local 16 GB RTX 4060 Ti workstations.

Invokes the official `gem-infer` CLI from NVlabs/GEM-X:
  - Auto-downloads the required OpenMMLab YOLOX HumanArt person detector (`yolox_humanart.onnx`)
  - Uses `weights/body_video_native77.yaml` (resolves checkpoints relative to weights/)
  - Defaults to GEM-X's built-in SIFT/homography moving-camera estimator (`camera_mode="auto"`),
    with optional `static` or external `vipe`
  - Only passes `--postprocess --soma-assets` when SOMA geometry assets actually exist on disk
    (raw Motion world-space parameters work without SOMA assets, and Stage 2 handles foot locking)
"""

from __future__ import annotations

import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Literal, Optional

from moveset_mocap.gemx_adapter import load_gemx_motion_pt

YOLOX_HUMANART_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "yolox_x_8xb8-300e_humanart-a39d44ed.zip"
)


def ensure_yolox_detector(weights_dir: str | Path) -> Path:
    """Download & extract `yolox_humanart.onnx` into `weights_dir` if missing."""
    w_dir = Path(weights_dir).resolve()
    w_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = w_dir / "yolox_humanart.onnx"
    if onnx_path.exists() and onnx_path.stat().st_size > 1024:
        return onnx_path

    zip_path = w_dir / "yolox_humanart.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(YOLOX_HUMANART_URL, str(zip_path))

    with zipfile.ZipFile(zip_path) as archive:
        member = next(name for name in archive.namelist() if name.endswith("/end2end.onnx"))
        with archive.open(member) as src, onnx_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    zip_path.unlink(missing_ok=True)
    return onnx_path


def run_local_gemx(
    video_path: str | Path,
    out_dir: str | Path,
    gemx_repo_dir: str | Path,
    soma_assets_dir: Optional[str | Path] = None,
    weights_dir: Optional[str | Path] = None,
    config_yaml: Optional[str | Path] = None,
    camera_mode: Literal["auto", "static", "vipe"] = "auto",
    extract_hands: bool = False,
    egohand_ckpt: Optional[str | Path] = None,
    hand_detector_onnx: Optional[str | Path] = None,
    postprocess: bool = False,
    device: str = "cuda",
) -> Path:
    """Run NVIDIA GEM-X on a CUDA GPU and export canonical `motion_clip.npz`."""
    gem_infer = shutil.which("gem-infer")
    if not gem_infer:
        raise RuntimeError(
            "NVIDIA GEM-X (`gem-infer`) is not installed in the active environment.\n"
            "Install it via:\n"
            "  git clone https://github.com/NVlabs/GEM-X.git && cd GEM-X\n"
            "  pip install -e '.[video,hand]'"
        )

    v_path = Path(video_path).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    repo = Path(gemx_repo_dir).resolve()
    w_dir = Path(weights_dir).resolve() if weights_dir else (repo / "weights")

    # Ensure YOLOX person detector exists in weights/
    ensure_yolox_detector(w_dir)

    # Prefer downloaded weights/body_video_native77.yaml (resolves checkpoints relative to weights/)
    if config_yaml is not None:
        cfg = Path(config_yaml).resolve()
    elif (w_dir / "body_video_native77.yaml").exists():
        cfg = (w_dir / "body_video_native77.yaml").resolve()
    else:
        cfg = (repo / "docs/configs/body_video_native77.yaml").resolve()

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
        "--output",
        str(motion_pt),
    ]
    # Note: omitting --camera-mode uses GEM-X's built-in SIFT/homography moving-camera estimator.
    # Only pass --camera-mode when explicitly 'static' or 'vipe' (vipe requires separate CUDA install).
    if camera_mode in ("static", "vipe"):
        body_cmd.extend(["--camera-mode", camera_mode])

    # Only pass --postprocess / --soma-assets when SOMA geometry assets actually exist on disk
    soma_path = Path(soma_assets_dir).resolve() if soma_assets_dir else None
    if postprocess and soma_path is not None and soma_path.exists():
        body_cmd.extend(["--postprocess", "--soma-assets", str(soma_path)])

    def _run_gem(cmd: list[str]) -> None:
        res = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"gem-infer failed (exit {res.returncode}): {' '.join(cmd)}\n"
                f"--- STDOUT ---\n{res.stdout[-2500:]}\n"
                f"--- STDERR ---\n{res.stderr[-2500:]}"
            )

    _run_gem(body_cmd)

    hands_pt: Optional[Path] = None
    if extract_hands:
        if not egohand_ckpt or not hand_detector_onnx or soma_path is None or not soma_path.exists():
            raise ValueError(
                "extract_hands=True requires egohand_ckpt, hand_detector_onnx, and existing soma_assets_dir."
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
            str(soma_path),
            "--device",
            device,
            "--output",
            str(hands_pt),
        ]
        _run_gem(hand_cmd)

    clip = load_gemx_motion_pt(motion_pt, hands_pt_path=hands_pt, fps=30.0)
    return clip.save_npz(out_root / "motion_clip.npz")
