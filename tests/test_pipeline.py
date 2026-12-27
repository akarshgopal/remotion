"""End-to-end automated tests verifying FrameSpecs, MJCF/URDF compilation, constrained
retargeting (hard joint ROM & velocity limits), BVH export, robotics exports, and Modal syntax.
"""

from __future__ import annotations

import ast
import csv
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from moveset_mocap.exporters.bvh_exporter import export_bvh
from moveset_mocap.exporters.robotics_exporter import (
    export_controller_csv,
    export_gmr_pkl,
    export_mjlab_npz,
)
from moveset_mocap.frame_builder import compile_mjcf, compile_urdf, y_up_to_z_up, z_up_to_y_up
from moveset_mocap.gemx_adapter import generate_synthetic_moveset
from moveset_mocap.physics_bridge import generate_mjlab_task_bundle
from moveset_mocap.retarget import retarget_motion
from moveset_mocap.schema import FrameSpec, MotionClip

REPO_ROOT = Path(__file__).resolve().parent.parent
FRAMES_DIR = REPO_ROOT / "configs" / "frames"


@pytest.mark.parametrize(
    "yaml_name,expected_min_dofs",
    [
        ("ue5_manny.yaml", 35),
        ("heavy_knight.yaml", 35),
        ("stylized_agile.yaml", 35),
        ("unitree_g1_29dof.yaml", 29),
    ],
)
def test_frame_specs_and_compilers(tmp_path: Path, yaml_name: str, expected_min_dofs: int) -> None:
    frame = FrameSpec.from_yaml(FRAMES_DIR / yaml_name)
    dofs = frame.dof_names()
    if yaml_name == "unitree_g1_29dof.yaml":
        assert len(dofs) == 29, f"Expected exact 29 DoFs for Unitree G1, got {len(dofs)}"
    else:
        assert len(dofs) >= expected_min_dofs

    mjcf_path = compile_mjcf(frame, tmp_path / f"{frame.name}.xml")
    urdf_path = compile_urdf(frame, tmp_path / f"{frame.name}.urdf")

    mjcf_root = ET.parse(mjcf_path).getroot()
    assert mjcf_root.tag == "mujoco"
    hinges = mjcf_root.findall(".//joint[@type='hinge']")
    actuators = mjcf_root.findall(".//actuator/position")
    assert len(hinges) == len(dofs)
    assert len(actuators) == len(dofs)

    urdf_root = ET.parse(urdf_path).getroot()
    assert urdf_root.tag == "robot"
    revolutes = urdf_root.findall(".//joint[@type='revolute']")
    assert len(revolutes) == len(dofs)


def test_coordinate_roundtrip() -> None:
    pts = np.array([[1.2, 0.8, -0.5], [-0.3, 1.7, 2.1]])
    assert np.allclose(z_up_to_y_up(y_up_to_z_up(pts)), pts, atol=1e-12)


@pytest.mark.parametrize("frame_yaml", ["heavy_knight.yaml", "ue5_manny.yaml", "unitree_g1_29dof.yaml"])
def test_retarget_enforces_hard_joint_and_velocity_limits(tmp_path: Path, frame_yaml: str) -> None:
    src = generate_synthetic_moveset(duration_sec=2.5, fps=30.0)
    frame = FrameSpec.from_yaml(FRAMES_DIR / frame_yaml)

    retargeted, report = retarget_motion(src, frame, backend="native", enforce_foot_lock=True)
    assert retargeted.dof_pos is not None
    assert retargeted.num_frames == src.num_frames

    low_rad, high_rad, max_vel_rad = frame.dof_limits_rad()
    q = retargeted.dof_pos
    dt = 1.0 / retargeted.fps

    # 1) Hard ROM bounds strictly satisfied on EVERY frame & DoF
    assert np.all(q >= low_rad[None, :] - 1e-6), f"Lower ROM violation on {frame.name}"
    assert np.all(q <= high_rad[None, :] + 1e-6), f"Upper ROM violation on {frame.name}"

    # 2) Hard angular velocity bounds strictly satisfied on EVERY frame & DoF
    dq_dt = np.abs(np.diff(q, axis=0)) / dt
    assert np.all(dq_dt <= max_vel_rad[None, :] + 1e-4), f"Velocity limit violation on {frame.name}"

    # 3) Root linear speed cap strictly satisfied
    root_speeds = np.linalg.norm(np.diff(retargeted.root_pos, axis=0), axis=1) / dt
    assert np.all(root_speeds <= frame.max_root_speed_m_s + 1e-4)

    # 4) Heavy Knight armor restrictions must actively clamp the aggressive synthetic slash
    if frame_yaml == "heavy_knight.yaml":
        assert report.rom_clamp_count > 0 or report.vel_clamp_count > 0

    # 5) Round-trip MotionClip NPZ save/load
    saved = retargeted.save_npz(tmp_path / "retargeted.npz")
    reloaded = MotionClip.load_npz(saved)
    assert reloaded.num_frames == retargeted.num_frames
    assert np.allclose(reloaded.dof_pos, retargeted.dof_pos)


def test_games_bvh_and_robotics_exports(tmp_path: Path) -> None:
    src = generate_synthetic_moveset(duration_sec=1.5, fps=30.0)

    # Games: UE5 Manny BVH export with UE5 bone names
    manny = FrameSpec.from_yaml(FRAMES_DIR / "ue5_manny.yaml")
    manny_clip, _ = retarget_motion(src, manny)
    bvh_path = export_bvh(
        manny_clip,
        tmp_path / "ue5_manny.bvh",
        frame=manny,
        rig_preset="ue5_manny",
        in_place=True,
    )
    bvh_text = bvh_path.read_text(encoding="utf-8")
    assert "ROOT pelvis" in bvh_text
    assert "JOINT upperarm_l" in bvh_text
    assert f"Frames: {manny_clip.num_frames}" in bvh_text

    # Verify exact float channel count per motion frame: 3 root pos + 3*J rotations
    motion_lines = bvh_text.split("Frame Time:")[1].strip().splitlines()[1:]
    assert len(motion_lines) == manny_clip.num_frames
    expected_cols = 3 + 3 * manny_clip.num_joints
    assert len(motion_lines[0].split()) == expected_cols

    # Robotics: Unitree G1 exports (mjlab NPZ, GMR PKL, controller CSV, RL bundle)
    g1 = FrameSpec.from_yaml(FRAMES_DIR / "unitree_g1_29dof.yaml")
    g1_clip, _ = retarget_motion(src, g1)

    mjlab_npz = export_mjlab_npz(g1_clip, g1, tmp_path / "g1_mjlab.npz")
    data = np.load(mjlab_npz)
    for key in ("fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        assert key in data
    assert data["joint_pos"].shape == (g1_clip.num_frames, 29)
    assert data["body_pos_w"].shape == (g1_clip.num_frames, g1_clip.num_joints, 3)

    gmr_pkl = export_gmr_pkl(g1_clip, g1, tmp_path / "g1_gmr.pkl")
    with gmr_pkl.open("rb") as fh:
        pkl_data = pickle.load(fh)
    assert pkl_data["dof_pos"].shape == (g1_clip.num_frames, 29)
    assert pkl_data["root_rot"].shape == (g1_clip.num_frames, 4)

    csv_path = export_controller_csv(g1_clip, g1, tmp_path / "g1_ctrl.csv")
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == g1_clip.num_frames + 1
    assert len(rows[0]) == 1 + 3 + 4 + 29

    bundle = generate_mjlab_task_bundle(g1_clip, g1, tmp_path / "rl_bundle")
    assert (bundle / "unitree_g1_29dof.xml").exists()
    assert (bundle / "reference_motion_mjlab.npz").exists()
    ast.parse((bundle / "mjlab_task_config.py").read_text(encoding="utf-8"))


def test_mujoco_physics_validation_and_bake(tmp_path: Path) -> None:
    from moveset_mocap.physics_bridge import validate_physics_local

    src = generate_synthetic_moveset(duration_sec=1.0, fps=30.0)
    g1 = FrameSpec.from_yaml(FRAMES_DIR / "unitree_g1_29dof.yaml")
    g1_clip, _ = retarget_motion(src, g1)

    report, baked = validate_physics_local(g1_clip, g1, work_dir=tmp_path, bake_simulated_clip=True)
    assert report.mujoco_available is True
    assert report.num_frames == g1_clip.num_frames
    assert report.max_torque_utilization_pct > 0.0
    assert baked is not None
    assert baked.dof_pos is not None
    assert baked.dof_pos.shape == (g1_clip.num_frames, 29)


def test_render_skeleton_preview(tmp_path: Path) -> None:
    from moveset_mocap.preview import render_skeleton_preview

    src = generate_synthetic_moveset(duration_sec=0.4, fps=15.0)
    knight = FrameSpec.from_yaml(FRAMES_DIR / "heavy_knight.yaml")
    clip, _ = retarget_motion(src, knight)

    out_vid = render_skeleton_preview(clip, tmp_path / "knight_preview.gif", dpi=60)
    assert out_vid.exists()
    assert out_vid.stat().st_size > 1024


def test_modal_blender_and_colab_notebook_parse_cleanly() -> None:
    import json

    scripts = [
        REPO_ROOT / "modal_apps" / "modal_gemx.py",
        REPO_ROOT / "modal_apps" / "modal_mjlab_rl.py",
        REPO_ROOT / "src" / "moveset_mocap" / "exporters" / "blender_bvh_to_fbx.py",
    ]
    for script in scripts:
        ast.parse(script.read_text(encoding="utf-8"))

    nb = json.loads((REPO_ROOT / "notebooks" / "colab_prototype.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 8
    for cell in code_cells:
        ast.parse("".join(cell["source"]))

    nb_oneclick = json.loads(
        (REPO_ROOT / "notebooks" / "moveset_oneclick_colab.ipynb").read_text(encoding="utf-8")
    )
    oneclick_cells = [c for c in nb_oneclick["cells"] if c["cell_type"] == "code"]
    assert len(oneclick_cells) == 2
    for cell in oneclick_cells:
        ast.parse("".join(cell["source"]))
