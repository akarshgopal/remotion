"""Stage 0: YouTube/video ingest and game-footage preprocessing.

Handles:
  - Downloading YouTube clips with yt-dlp (optional start/end timestamp trimming)
  - Normalizing framerate to 30 fps (required by NVIDIA GEM-X temporal Body Motion)
  - Optional HUD margin cropping (prevents game UI overlays from distracting ViPE SLAM)
  - Automatic hard-cut scene splitting via PySceneDetect so world-space trackers never jump cuts
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class ClipSegment:
    """A single continuous-camera video segment ready for 3D motion extraction."""

    video_path: Path
    start_sec: float
    end_sec: float
    fps: float = 30.0


def _require_bin(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(
            f"Required executable '{name}' not found on PATH. "
            f"Install it (e.g. apt install {name} or pip install moveset-mocap[ingest])."
        )
    return found


def _run_checked(cmd: List[str]) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {res.returncode}): {' '.join(cmd)}\n"
            f"--- STDERR ---\n{res.stderr[-2000:].strip()}"
        )
    return res


def download_youtube_clip(
    url: str,
    out_dir: str | Path,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    max_height: int = 1080,
) -> Path:
    """Download a YouTube (or yt-dlp supported) video-only clip as MP4."""
    yt_dlp = _require_bin("yt-dlp")
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_template = str(out_root / "source_raw.%(ext)s")

    cmd = [
        yt_dlp,
        "-f",
        f"bv*[height<={max_height}][ext=mp4]/bv*[height<={max_height}]/b[height<={max_height}]/b",
        "--merge-output-format",
        "mp4",
        "-o",
        out_template,
    ]
    if start_sec is not None or end_sec is not None:
        s = f"{start_sec:.2f}" if start_sec is not None else "0"
        e = f"{end_sec:.2f}" if end_sec is not None else "inf"
        cmd.extend(["--download-sections", f"*{s}-{e}", "--force-keyframes-at-cuts"])
    cmd.append(url)

    _run_checked(cmd)
    raw_mp4 = out_root / "source_raw.mp4"
    if not raw_mp4.exists():
        matches = sorted(out_root.glob("source_raw.*"))
        if not matches:
            raise FileNotFoundError(f"yt-dlp completed but no output found in {out_root}")
        raw_mp4 = matches[0]
    return raw_mp4


def normalize_video(
    input_video: str | Path,
    output_video: str | Path,
    target_fps: float = 30.0,
    hud_crop_frac: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    max_duration_sec: Optional[float] = 60.0,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> Path:
    """Normalize clip to constant 30 fps H.264, optional timestamp trim, and HUD edge crop.

    Args:
        hud_crop_frac: (top, bottom, left, right) fractional margins in [0, 0.4] to crop out game UI.
        max_duration_sec: GEM-X motion-video natively supports up to 60s per clip.
    """
    ffmpeg = _require_bin("ffmpeg")
    in_path = Path(input_video)
    out_path = Path(output_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    top, bottom, left, right = hud_crop_frac
    vf_filters: List[str] = [f"fps={target_fps}"]
    if any(m > 0.0 for m in (top, bottom, left, right)):
        w_expr = f"iw*{1.0 - left - right:.4f}"
        h_expr = f"ih*{1.0 - top - bottom:.4f}"
        x_expr = f"iw*{left:.4f}"
        y_expr = f"ih*{top:.4f}"
        # Ensure even dimensions for libx264
        vf_filters.append(
            f"crop=trunc(({w_expr})/2)*2:trunc(({h_expr})/2)*2:trunc({x_expr}):trunc({y_expr})"
        )

    cmd = [ffmpeg, "-y"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    if end_sec is not None and (start_sec is None or end_sec > start_sec):
        cmd.extend(["-to", f"{end_sec:.3f}"])
    cmd.extend(["-i", str(in_path), "-vf", ",".join(vf_filters)])
    if max_duration_sec is not None:
        cmd.extend(["-t", f"{max_duration_sec:.2f}"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-an",  # Strip audio for clean motion extraction
            str(out_path),
        ]
    )
    _run_checked(cmd)
    return out_path


def split_on_scene_cuts(
    video_path: str | Path,
    out_dir: str | Path,
    threshold: float = 27.0,
    min_scene_sec: float = 0.75,
    max_clip_sec: float = 55.0,
) -> List[ClipSegment]:
    """Split a normalized 30 fps video on hard camera cuts using PySceneDetect.

    Falls back to returning the single normalized clip if PySceneDetect is not installed
    or if no cuts are detected. Also subdivides clips longer than `max_clip_sec` (GEM-X 60s cap).
    """
    in_path = Path(video_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        from scenedetect import ContentDetector, detect  # type: ignore
    except ImportError:
        return [ClipSegment(video_path=in_path, start_sec=0.0, end_sec=0.0)]

    scene_list = detect(str(in_path), ContentDetector(threshold=threshold))
    if not scene_list:
        return [ClipSegment(video_path=in_path, start_sec=0.0, end_sec=0.0)]

    ffmpeg = _require_bin("ffmpeg")
    segments: List[ClipSegment] = []
    seg_idx = 0
    for start_tc, end_tc in scene_list:
        s_sec = float(start_tc.get_seconds())
        e_sec = float(end_tc.get_seconds())
        if (e_sec - s_sec) < min_scene_sec:
            continue

        # Chunk long continuous shots so GEM-X never exceeds its 60s window
        cur = s_sec
        while cur < e_sec - 0.1:
            nxt = min(cur + max_clip_sec, e_sec)
            seg_path = out_root / f"shot_{seg_idx:03d}.mp4"
            _run_checked(
                [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{cur:.3f}",
                    "-to",
                    f"{nxt:.3f}",
                    "-i",
                    str(in_path),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-an",
                    str(seg_path),
                ]
            )
            segments.append(ClipSegment(video_path=seg_path, start_sec=cur, end_sec=nxt))
            seg_idx += 1
            cur = nxt

    return segments or [ClipSegment(video_path=in_path, start_sec=0.0, end_sec=0.0)]


def ingest_source(
    source: str,
    work_dir: str | Path,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    hud_crop_frac: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    split_shots: bool = True,
) -> List[ClipSegment]:
    """End-to-end Stage 0 entrypoint accepting either a YouTube URL or local MP4 path."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)

    is_url = source.startswith(("http://", "https://"))
    if is_url:
        raw_path = download_youtube_clip(source, root / "raw", start_sec=start_sec, end_sec=end_sec)
        local_start, local_end = None, None
    else:
        raw_path = Path(source)
        if not raw_path.exists():
            raise FileNotFoundError(f"Input video does not exist: {raw_path}")
        local_start, local_end = start_sec, end_sec

    norm_path = normalize_video(
        raw_path,
        root / "normalized_30fps.mp4",
        target_fps=30.0,
        hud_crop_frac=hud_crop_frac,
        max_duration_sec=None if split_shots else 60.0,
        start_sec=local_start,
        end_sec=local_end,
    )
    if split_shots:
        return split_on_scene_cuts(norm_path, root / "shots")
    return [ClipSegment(video_path=norm_path, start_sec=0.0, end_sec=0.0)]
