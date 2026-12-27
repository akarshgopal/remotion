"""Unified CLI (`moveset`) covering Games (BVH/FBX) and Robotics (MJCF/URDF/mjlab/GMR/CSV)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from moveset_mocap.exporters.bvh_exporter import export_bvh
from moveset_mocap.exporters.robotics_exporter import (
    export_controller_csv,
    export_gmr_pkl,
    export_mjlab_npz,
)
from moveset_mocap.frame_builder import compile_mjcf, compile_urdf
from moveset_mocap.gemx_adapter import generate_synthetic_moveset, load_gemx_motion_pt
from moveset_mocap.ingest import ingest_source
from moveset_mocap.local_extract import run_local_gemx
from moveset_mocap.physics_bridge import generate_mjlab_task_bundle, validate_physics_local
from moveset_mocap.retarget import retarget_motion
from moveset_mocap.schema import FrameSpec, MotionClip

app = typer.Typer(
    name="moveset",
    help="Video-to-3D moveset extraction, proportion/limit retargeting, and physics RL for games & robotics.",
    no_args_is_help=True,
)
console = Console()


@app.command("ingest")
def cmd_ingest(
    source: str = typer.Argument(..., help="YouTube URL or local MP4 path"),
    out_dir: Path = typer.Option(Path("./outputs/ingest"), "--out", "-o"),
    start_sec: Optional[float] = typer.Option(None, help="Optional trim start (seconds)"),
    end_sec: Optional[float] = typer.Option(None, help="Optional trim end (seconds)"),
    crop_top: float = typer.Option(0.0, help="HUD crop fraction from top [0..0.4]"),
    crop_bottom: float = typer.Option(0.0, help="HUD crop fraction from bottom [0..0.4]"),
    split_shots: bool = typer.Option(True, help="Split on hard camera cuts via PySceneDetect"),
) -> None:
    """Stage 0: Download, normalize to 30 fps, crop HUD, and split on camera cuts."""
    segments = ingest_source(
        source=source,
        work_dir=out_dir,
        start_sec=start_sec,
        end_sec=end_sec,
        hud_crop_frac=(crop_top, crop_bottom, 0.0, 0.0),
        split_shots=split_shots,
    )
    console.print(f"[green]Prepared {len(segments)} shot segment(s) in {out_dir}:[/green]")
    for s in segments:
        console.print(f"  • {s.video_path} ({s.start_sec:.2f}s → {s.end_sec:.2f}s)")


@app.command("extract-local")
def cmd_extract_local(
    video: Path = typer.Argument(..., help="Normalized 30 fps MP4 clip"),
    gemx_repo: Path = typer.Option(..., "--gemx-repo", help="Local clone of NVlabs/GEM-X"),
    soma_assets: Optional[Path] = typer.Option(None, "--soma-assets", help="Optional local SOMA assets directory"),
    weights_dir: Optional[Path] = typer.Option(None, "--weights-dir", help="Downloaded nvidia/GEM-X weights directory"),
    out_dir: Path = typer.Option(Path("./outputs/gemx_local"), "--out", "-o"),
    camera_mode: str = typer.Option("auto", help="'auto' (built-in SIFT/homography), 'static', or 'vipe'"),
    extract_hands: bool = typer.Option(False, help="Also run EgoHand-v1 hand pose"),
    egohand_ckpt: Optional[Path] = typer.Option(None),
    hand_detector: Optional[Path] = typer.Option(None),
) -> None:
    """Stage 1 (Local 16 GB RTX 4060 Ti): Run NVIDIA GEM-X and save canonical motion_clip.npz."""
    mode = camera_mode if camera_mode in ("auto", "static", "vipe") else "auto"
    npz_path = run_local_gemx(
        video_path=video,
        out_dir=out_dir,
        gemx_repo_dir=gemx_repo,
        soma_assets_dir=soma_assets,
        weights_dir=weights_dir,
        camera_mode=mode,  # type: ignore[arg-type]
        extract_hands=extract_hands,
        egohand_ckpt=egohand_ckpt,
        hand_detector_onnx=hand_detector,
    )
    console.print(f"[green]Extracted canonical MotionClip:[/green] {npz_path}")


@app.command("parse-gemx")
def cmd_parse_gemx(
    motion_pt: Path = typer.Argument(..., help="Path to GEM-X motion.pt"),
    out_npz: Path = typer.Option(Path("./outputs/motion_clip.npz"), "--out", "-o"),
    hands_pt: Optional[Path] = typer.Option(None, help="Optional EgoHand hands.pt"),
    fps: float = typer.Option(30.0),
) -> None:
    """Convert an existing GEM-X `motion.pt` checkpoint into canonical `motion_clip.npz`."""
    clip = load_gemx_motion_pt(motion_pt, hands_pt_path=hands_pt, fps=fps)
    saved = clip.save_npz(out_npz)
    console.print(
        f"[green]Parsed {clip.num_frames} frames ({clip.num_joints} joints, {clip.fps} fps) -> {saved}[/green]"
    )


@app.command("compile-frame")
def cmd_compile_frame(
    frame_yaml: Path = typer.Argument(..., help="Path to FrameSpec YAML"),
    out_dir: Path = typer.Option(Path("./outputs/frame_assets"), "--out", "-o"),
) -> None:
    """Compile a declarative FrameSpec YAML into MuJoCo MJCF (.xml) and URDF (.urdf)."""
    frame = FrameSpec.from_yaml(frame_yaml)
    mjcf = compile_mjcf(frame, out_dir / f"{frame.name}.xml")
    urdf = compile_urdf(frame, out_dir / f"{frame.name}.urdf")
    console.print(f"[green]Compiled FrameSpec '{frame.name}' ({len(frame.dof_names())} DoFs):[/green]")
    console.print(f"  • MJCF: {mjcf}")
    console.print(f"  • URDF: {urdf}")


@app.command("retarget")
def cmd_retarget(
    clip_npz: Path = typer.Argument(..., help="Canonical MotionClip .npz from Stage 1"),
    frame_yaml: Path = typer.Argument(..., help="Target FrameSpec YAML"),
    out_dir: Path = typer.Option(Path("./outputs/retargeted"), "--out", "-o"),
    backend: str = typer.Option("native", help="Retargeter backend: native | pyroki | gmr"),
    rig_preset: Optional[str] = typer.Option(
        None, help="Optional BVH bone preset (e.g. ue5_manny, mixamo, unity_humanoid)"
    ),
    in_place: bool = typer.Option(False, help="Zero horizontal XZ root motion for game loops"),
    blender_fbx: Optional[str] = typer.Option(
        None, help="If set ('ue5' or 'unity'), also run headless Blender to export .fbx"
    ),
    prepare_rl: bool = typer.Option(
        True, help="Also generate mjlab RL task bundle (MJCF + NPZ + config)"
    ),
) -> None:
    """Stage 2 + Stage 4: Retarget clip with joint/velocity/foot limits & export Games + Robotics formats."""
    src_clip = MotionClip.load_npz(clip_npz)
    frame = FrameSpec.from_yaml(frame_yaml)

    retargeted, report = retarget_motion(
        src_clip,
        frame,
        backend=backend,  # type: ignore[arg-type]
        work_dir=out_dir / "work",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    retargeted_npz = retargeted.save_npz(out_dir / f"{frame.name}_retargeted.npz")
    bvh_path = export_bvh(
        retargeted,
        out_dir / f"{frame.name}.bvh",
        frame=frame,
        rig_preset=rig_preset,
        in_place=in_place,
    )
    mjlab_npz = export_mjlab_npz(retargeted, frame, out_dir / f"{frame.name}_mjlab.npz")
    gmr_pkl = export_gmr_pkl(retargeted, frame, out_dir / f"{frame.name}_gmr.pkl")
    ctrl_csv = export_controller_csv(retargeted, frame, out_dir / f"{frame.name}_controller.csv")
    mjcf_path = compile_mjcf(frame, out_dir / f"{frame.name}.xml")
    urdf_path = compile_urdf(frame, out_dir / f"{frame.name}.urdf")

    table = Table(title=f"Retargeting Summary — {frame.name} ({frame.domain})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Frames / DoFs", f"{report.num_frames} frames @ {retargeted.fps:.1f} fps / {report.num_dofs} DoFs")
    table.add_row("Height Scale", f"{report.height_scale:.3f}x (target {frame.target_height_m:.2f}m)")
    table.add_row("Joint ROM Clamps", str(report.rom_clamp_count))
    table.add_row("Velocity Limit Clamps", str(report.vel_clamp_count))
    table.add_row(
        "Peak Joint Speed",
        f"{report.max_joint_vel_deg_s_before:.1f} → {report.max_joint_vel_deg_s_after:.1f} deg/s",
    )
    table.add_row("Mean Stance Foot Slide", f"{report.mean_foot_slide_mm_per_frame:.2f} mm/frame")
    if report.most_limited_joints:
        top = ", ".join(f"{k}({v})" for k, v in list(report.most_limited_joints.items())[:4])
        table.add_row("Most ROM-Limited DoFs", top)
    console.print(table)

    console.print("[bold green]Exports written:[/bold green]")
    console.print(f"  [Games]    BVH:        {bvh_path}")
    console.print(f"  [Robotics] mjlab NPZ:  {mjlab_npz}")
    console.print(f"  [Robotics] GMR PKL:    {gmr_pkl}")
    console.print(f"  [Robotics] CSV:        {ctrl_csv}")
    console.print(f"  [Frame]    MJCF/URDF:  {mjcf_path} | {urdf_path}")
    console.print(f"  [Canon]    NPZ:        {retargeted_npz}")

    if prepare_rl:
        bundle = generate_mjlab_task_bundle(retargeted, frame, out_dir / "mjlab_rl_bundle")
        console.print(f"  [Stage 3]  RL Bundle:  {bundle}")

    if blender_fbx:
        blender_bin = shutil.which("blender")
        if not blender_bin:
            console.print("[yellow]Blender not found on PATH; skipping automatic .fbx conversion.[/yellow]")
        else:
            fbx_out = out_dir / f"{frame.name}_{blender_fbx}.fbx"
            script = Path(__file__).parent / "exporters" / "blender_bvh_to_fbx.py"
            subprocess.run(
                [
                    blender_bin,
                    "--background",
                    "--python",
                    str(script),
                    "--",
                    "--input",
                    str(bvh_path),
                    "--output",
                    str(fbx_out),
                    "--target",
                    blender_fbx,
                ],
                check=True,
            )
            console.print(f"  [Games]    FBX:        {fbx_out}")


@app.command("validate-physics")
def cmd_validate_physics(
    retargeted_npz: Path = typer.Argument(..., help="Retargeted MotionClip .npz"),
    frame_yaml: Path = typer.Argument(..., help="Target FrameSpec YAML"),
    out_dir: Path = typer.Option(Path("./outputs/physics_check"), "--out", "-o"),
    bake: bool = typer.Option(False, help="Export the MuJoCo PD-simulated trajectory to BVH/NPZ"),
) -> None:
    """Stage 3 (Local CPU): Validate actuator torque, gravity, and balance in MuJoCo."""
    clip = MotionClip.load_npz(retargeted_npz)
    frame = FrameSpec.from_yaml(frame_yaml)
    report, baked = validate_physics_local(clip, frame, work_dir=out_dir, bake_simulated_clip=bake)

    if not report.mujoco_available:
        console.print(
            "[yellow]MuJoCo is not installed locally. Install with `pip install moveset-mocap[mujoco]` "
            "or run full GPU RL tracking on Modal via `modal run modal_apps/modal_mjlab_rl.py`.[/yellow]"
        )
        return

    console.print(f"[bold cyan]Physics Validation — {frame.name}[/bold cyan]")
    console.print(f"  • Mean Joint Tracking Error: {report.mean_joint_tracking_err_deg:.2f} deg")
    console.print(f"  • Peak Torque Utilization:   {report.max_torque_utilization_pct:.1f}%")
    console.print(f"  • Torque-Saturated Frames:   {report.pct_frames_torque_saturated:.1f}%")
    console.print(f"  • Min Root Height:           {report.min_root_height_m:.3f} m")
    console.print(f"  • Fell Over:                 {report.fell_over}")
    if baked is not None:
        baked_bvh = export_bvh(baked, out_dir / f"{frame.name}_physics_baked.bvh", frame=frame)
        baked_npz = export_mjlab_npz(baked, frame, out_dir / f"{frame.name}_physics_baked_mjlab.npz")
        console.print(f"[green]Baked simulated rollout -> {baked_bvh} & {baked_npz}[/green]")


@app.command("demo")
def cmd_demo(
    frame_yaml: Path = typer.Option(
        Path("configs/frames/heavy_knight.yaml"),
        "--frame",
        "-f",
        help="FrameSpec YAML to retarget the synthetic combat moveset onto",
    ),
    out_dir: Path = typer.Option(Path("./outputs/demo_run"), "--out", "-o"),
    rig_preset: Optional[str] = typer.Option(None, help="Optional BVH bone preset"),
) -> None:
    """Run an offline end-to-end demo (synthetic sword combo -> retarget -> Games + Robotics exports)."""
    src = generate_synthetic_moveset(duration_sec=3.0, fps=30.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_npz = src.save_npz(out_dir / "source_synthetic_combo.npz")
    cmd_retarget(
        clip_npz=src_npz,
        frame_yaml=frame_yaml,
        out_dir=out_dir,
        backend="native",
        rig_preset=rig_preset,
        in_place=False,
        blender_fbx=None,
        prepare_rl=True,
    )


if __name__ == "__main__":
    app()
