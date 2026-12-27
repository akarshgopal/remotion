"""Modal serverless GPU app for Stage 0 + Stage 1:
YouTube URL / local MP4 -> PySceneDetect shot slicing -> NVIDIA GEM-X (Body Motion + ViPE + optional EgoHand).

Usage from your local machine (where `modal token set` is already authenticated):
  1. One-time weight cache into a Modal Volume (commercial-permissive NVIDIA GEM-X weights):
       modal run modal_apps/modal_gemx.py::download_weights

  2. Extract 3D moveset from a YouTube URL (e.g., 10s sword combo):
       modal run modal_apps/modal_gemx.py \
         --source "https://www.youtube.com/watch?v=YOUR_VIDEO" \
         --start-sec 12.0 --end-sec 22.0 \
         --camera-mode vipe \
         --out-dir ./outputs/combo_01

  3. Extract from a local video file:
       modal run modal_apps/modal_gemx.py --source ./my_clip.mp4 --out-dir ./outputs/my_clip
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "moveset-mocap-gemx"
WEIGHTS_VOL_NAME = "gemx-soma-weights"
OUTPUTS_VOL_NAME = "moveset-mocap-outputs"

app = modal.App(APP_NAME)

weights_vol = modal.Volume.from_name(WEIGHTS_VOL_NAME, create_if_missing=True)
outputs_vol = modal.Volume.from_name(OUTPUTS_VOL_NAME, create_if_missing=True)

# Container image with FFmpeg, yt-dlp, PySceneDetect, PyTorch CUDA, and NVlabs/GEM-X.
# Cached by Modal after the first build (~4-6 min first build, instant cold starts afterward).
gemx_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install(
        "git",
        "git-lfs",
        "ffmpeg",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "build-essential",
        "wget",
    )
    .pip_install(
        "torch>=2.5",
        "torchvision",
        "huggingface_hub>=0.26",
        "yt-dlp>=2025.1",
        "scenedetect[opencv]>=0.6.4",
        "opencv-python-headless>=4.10",
        "numpy>=1.26",
        "scipy>=1.12",
        "pyyaml>=6.0",
        "pydantic>=2.7",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/NVlabs/GEM-X.git /opt/GEM-X",
        "cd /opt/GEM-X && pip install -e '.[video,hand]'",
    )
    .add_local_python_source("moveset_mocap")
)


@app.function(
    image=gemx_image,
    volumes={"/weights": weights_vol},
    timeout=1800,
    secrets=[modal.Secret.from_name("huggingface-secret", required=False)],
)
def download_weights(include_egohand: bool = True) -> str:
    """Download NVIDIA GEM-X + SOMA assets into the persistent Modal Volume `/weights`."""
    from huggingface_hub import snapshot_download

    gemx_dir = Path("/weights/gem-x")
    gemx_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="nvidia/GEM-X",
        local_dir=str(gemx_dir),
        local_dir_use_symlinks=False,
    )

    if include_egohand:
        hand_dir = Path("/weights/egohand")
        hand_dir.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id="nvidia/EgoHand-v1",
                local_dir=str(hand_dir),
                local_dir_use_symlinks=False,
            )
        except Exception as exc:
            print(f"[warn] Could not download nvidia/EgoHand-v1 (may require HF access approval): {exc}")

    weights_vol.commit()
    return f"Cached GEM-X weights in Modal Volume '{WEIGHTS_VOL_NAME}' under /weights."


@app.function(
    image=gemx_image,
    gpu="A10G",  # 24 GB VRAM — comfortably fits GEM-X + ViPE + EgoHand; swap to "L40S" for 48 GB
    volumes={"/weights": weights_vol, "/outputs": outputs_vol},
    timeout=1200,
)
def extract_moveset_remote(
    job_name: str,
    source_url: Optional[str] = None,
    video_bytes: Optional[bytes] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    hud_crop_frac: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    split_shots: bool = True,
    camera_mode: str = "vipe",
    extract_hands: bool = False,
    postprocess: bool = True,
) -> Dict[str, List[bytes]]:
    """Run Stage 0 (ingest/shot split) + Stage 1 (NVIDIA GEM-X) on Modal A10G.

    Returns a dict mapping relative filenames -> file bytes so the local entrypoint
    can save `motion_clip.npz` (and raw `motion.pt`) straight to your local disk.
    """
    from moveset_mocap.gemx_adapter import load_gemx_motion_pt
    from moveset_mocap.ingest import ingest_source

    job_dir = Path("/outputs") / job_name
    job_dir.mkdir(parents=True, exist_ok=True)

    if video_bytes is not None:
        local_in = job_dir / "uploaded_input.mp4"
        local_in.write_bytes(video_bytes)
        source = str(local_in)
    elif source_url:
        source = source_url
    else:
        raise ValueError("Provide either source_url or video_bytes.")

    # Stage 0: Ingest, 30 fps normalize, HUD crop, split on hard camera cuts
    segments = ingest_source(
        source=source,
        work_dir=job_dir / "ingest",
        start_sec=start_sec,
        end_sec=end_sec,
        hud_crop_frac=hud_crop_frac,
        split_shots=split_shots,
    )

    soma_assets = Path("/weights/gem-x/soma")
    if not soma_assets.exists():
        soma_assets = Path("/weights/gem-x/assets/soma")
    gemx_repo = Path("/opt/GEM-X")
    cfg_yaml = gemx_repo / "docs/configs/body_video_native77.yaml"

    artifacts: Dict[str, bytes] = {}
    for seg_i, seg in enumerate(segments):
        seg_out = job_dir / f"shot_{seg_i:03d}"
        seg_out.mkdir(parents=True, exist_ok=True)
        motion_pt = seg_out / "motion.pt"

        cmd = [
            "gem-infer",
            "motion-video",
            "--task",
            "body",
            "--input",
            str(seg.video_path),
            "--config",
            str(cfg_yaml),
            "--device",
            "cuda",
            "--camera-mode",
            camera_mode,
            "--soma-assets",
            str(soma_assets),
            "--output",
            str(motion_pt),
        ]
        if postprocess:
            cmd.append("--postprocess")
        subprocess.run(cmd, cwd=str(gemx_repo), check=True)

        hands_pt: Optional[Path] = None
        if extract_hands:
            hands_pt = seg_out / "hands.pt"
            hand_ckpt = Path("/weights/egohand/egohand_s060000.ckpt")
            hand_det = Path("/weights/gem-x/hand_detector.onnx")
            subprocess.run(
                [
                    "gem-infer",
                    "pose-video",
                    "--task",
                    "hand",
                    "--input",
                    str(seg.video_path),
                    "--release",
                    "hand",
                    "--checkpoint",
                    str(hand_ckpt),
                    "--hand-detector",
                    str(hand_det),
                    "--soma-assets",
                    str(soma_assets),
                    "--device",
                    "cuda",
                    "--output",
                    str(hands_pt),
                ],
                cwd=str(gemx_repo),
                check=True,
            )

        clip = load_gemx_motion_pt(motion_pt, hands_pt_path=hands_pt, fps=30.0)
        npz_path = clip.save_npz(seg_out / "motion_clip.npz")
        artifacts[f"shot_{seg_i:03d}/motion_clip.npz"] = npz_path.read_bytes()
        artifacts[f"shot_{seg_i:03d}/motion.pt"] = motion_pt.read_bytes()

    outputs_vol.commit()
    return {"files": list(artifacts.keys()), "payloads": list(artifacts.values())}  # type: ignore[dict-item]


@app.local_entrypoint()
def main(
    source: str,
    out_dir: str = "./outputs/gemx_run",
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    camera_mode: str = "vipe",
    split_shots: bool = True,
    extract_hands: bool = False,
    hud_crop_top: float = 0.0,
    hud_crop_bottom: float = 0.0,
    hud_crop_left: float = 0.0,
    hud_crop_right: float = 0.0,
) -> None:
    """Local CLI entrypoint executed via `modal run modal_apps/modal_gemx.py --source ...`."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    job_name = out_root.name

    source_url: Optional[str] = None
    video_bytes: Optional[bytes] = None
    if source.startswith(("http://", "https://")):
        source_url = source
    else:
        video_bytes = Path(source).read_bytes()

    result = extract_moveset_remote.remote(
        job_name=job_name,
        source_url=source_url,
        video_bytes=video_bytes,
        start_sec=start_sec,
        end_sec=end_sec,
        hud_crop_frac=(hud_crop_top, hud_crop_bottom, hud_crop_left, hud_crop_right),
        split_shots=split_shots,
        camera_mode=camera_mode,
        extract_hands=extract_hands,
    )

    for rel_name, raw_bytes in zip(result["files"], result["payloads"]):
        dest = out_root / str(rel_name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
        print(f"Saved: {dest}")
