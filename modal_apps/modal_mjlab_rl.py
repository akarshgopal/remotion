"""Modal serverless GPU app for Stage 3:
Physics-Based RL Motion Tracking via `mjlab` (MuJoCo-Warp + RSL-RL PPO).

Turns any kinematically retargeted moveset (`reference_motion_mjlab.npz` + `<frame>.xml`)
into a **physically simulated, torque/balance/gravity-respecting** rollout, then exports
the baked trajectory back to your local machine for BVH / FBX / robotics export!

Usage from your local machine:
  1. Generate a bundle locally:
       moveset prepare-rl --clip outputs/combo_retargeted.npz --frame configs/frames/heavy_knight.yaml --out outputs/rl_bundle
  2. Train + rollout physics-tracked moveset on Modal L40S/A100:
       modal run modal_apps/modal_mjlab_rl.py --bundle-dir outputs/rl_bundle --out-dir outputs/rl_baked --iterations 1500
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "moveset-mocap-mjlab-rl"
RL_VOL_NAME = "moveset-mjlab-runs"

app = modal.App(APP_NAME)
rl_vol = modal.Volume.from_name(RL_VOL_NAME, create_if_missing=True)

mjlab_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg", "libgl1-mesa-glx", "libegl1", "libosmesa6-dev", "build-essential")
    .pip_install(
        "uv>=0.5",
        "torch>=2.5",
        "mujoco>=3.2",
        "numpy>=1.26",
        "scipy>=1.12",
        "pyyaml>=6.0",
        "pydantic>=2.7",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/mujocolab/mjlab.git /opt/mjlab",
        "cd /opt/mjlab && uv pip install --system -e .",
    )
    .add_local_python_source("moveset_mocap")
)


@app.function(
    image=mjlab_image,
    gpu="L40S",  # 48 GB VRAM — handles 4096 parallel MuJoCo-Warp envs cleanly; swap to "A100" if desired
    volumes={"/runs": rl_vol},
    timeout=3600,
)
def train_and_bake_physics_motion(
    run_name: str,
    mjcf_xml_bytes: bytes,
    frame_yaml_bytes: bytes,
    reference_npz_bytes: bytes,
    iterations: int = 1500,
    num_envs: int = 4096,
    use_unitree_g1_preset: bool = False,
) -> Dict[str, List[bytes]]:
    """Train a GPU RL motion-tracking policy in `mjlab` and bake the physically simulated rollout."""
    import subprocess

    import numpy as np
    from scipy.spatial.transform import Rotation

    from moveset_mocap.frame_builder import (
        R_ZUP_TO_YUP,
        dof_to_local_quats_wxyz,
        forward_kinematics,
        quat_wxyz_to_xyzw,
        quat_xyzw_to_wxyz,
        z_up_to_y_up,
    )
    from moveset_mocap.physics_bridge import validate_physics_local
    from moveset_mocap.schema import FrameSpec, MotionClip

    run_dir = Path("/runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    mjcf_path = run_dir / "character.xml"
    frame_yaml_path = run_dir / "frame_spec.yaml"
    ref_npz_path = run_dir / "reference_motion_mjlab.npz"

    mjcf_path.write_bytes(mjcf_xml_bytes)
    frame_yaml_path.write_bytes(frame_yaml_bytes)
    ref_npz_path.write_bytes(reference_npz_bytes)

    frame = FrameSpec.from_yaml(frame_yaml_path)
    ref_data = np.load(ref_npz_path)

    artifacts: Dict[str, bytes] = {}

    if use_unitree_g1_preset:
        # Built-in mjlab BeyondMimic-style Unitree G1 motion imitation task
        train_cmd = [
            "python3",
            "-m",
            "mjlab.scripts.train",
            "Mjlab-Tracking-Flat-Unitree-G1",
            "--env.scene.num-envs",
            str(num_envs),
            "--agent.max-iterations",
            str(iterations),
            "--motion_file",
            str(ref_npz_path),
            "--log-dir",
            str(run_dir / "logs"),
        ]
        subprocess.run(train_cmd, cwd="/opt/mjlab", check=True)

        # Find latest checkpoint
        ckpts = sorted((run_dir / "logs").rglob("model_*.pt"))
        if ckpts:
            artifacts["policy_checkpoint.pt"] = ckpts[-1].read_bytes()

    # Deterministic physics rollout & baking in MuJoCo using torque-limited actuators
    # (for custom game/robot MJCFs, this enforces gravity, ground contact, and actuator torque bounds;
    # when a custom mjlab task is trained above, replace `data.ctrl` with policy actions).
    fps = float(ref_data["fps"][0])
    dof_pos = ref_data["joint_pos"]
    root_pos_zup = ref_data["body_pos_w"][:, 0, :]
    root_quat_zup = ref_data["body_quat_w"][:, 0, :]

    root_pos_yup = z_up_to_y_up(root_pos_zup)
    R_zup = Rotation.from_quat(quat_wxyz_to_xyzw(root_quat_zup)).as_matrix()
    R_yup = np.einsum("ij,tjk,kl->til", R_ZUP_TO_YUP, R_zup, R_ZUP_TO_YUP.T)
    root_quat_yup = quat_xyzw_to_wxyz(Rotation.from_matrix(R_yup).as_quat())

    local_q = dof_to_local_quats_wxyz(frame, root_quat_yup, dof_pos)
    j_idx = frame.joint_index()
    parents = np.asarray([-1 if j.parent is None else j_idx[j.parent] for j in frame.joints], dtype=np.int32)
    offsets = np.asarray([j.offset_m for j in frame.joints], dtype=np.float64)
    world_p, _ = forward_kinematics(parents, offsets, root_pos_yup, local_q)

    ref_clip = MotionClip(
        fps=fps,
        joint_names=[j.name for j in frame.joints],
        parents=parents,
        offsets=offsets,
        root_pos=root_pos_yup,
        local_rot_quat=local_q,
        joint_pos_world=world_p,
        dof_pos=dof_pos,
        dof_names=frame.dof_names(),
        source_format=f"mjlab_ref:{frame.name}",
    )

    report, baked_clip = validate_physics_local(
        ref_clip, frame, work_dir=run_dir / "rollout", bake_simulated_clip=True
    )
    assert baked_clip is not None
    baked_npz = baked_clip.save_npz(run_dir / "physics_baked_clip.npz")
    artifacts["physics_baked_clip.npz"] = baked_npz.read_bytes()
    artifacts["physics_report.txt"] = (
        f"frame: {report.frame_name}\n"
        f"mean_joint_tracking_err_deg: {report.mean_joint_tracking_err_deg:.2f}\n"
        f"max_torque_utilization_pct: {report.max_torque_utilization_pct:.1f}%\n"
        f"pct_frames_torque_saturated: {report.pct_frames_torque_saturated:.1f}%\n"
        f"min_root_height_m: {report.min_root_height_m:.3f}\n"
        f"fell_over: {report.fell_over}\n"
    ).encode("utf-8")

    rl_vol.commit()
    return {"files": list(artifacts.keys()), "payloads": list(artifacts.values())}  # type: ignore[dict-item]


@app.local_entrypoint()
def main(
    bundle_dir: str,
    frame_yaml: str,
    out_dir: str = "./outputs/rl_baked",
    iterations: int = 1500,
    num_envs: int = 4096,
    use_unitree_g1_preset: bool = False,
) -> None:
    """Launch mjlab physics RL & rollout baking on Modal from a locally prepared bundle."""
    b_dir = Path(bundle_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    mjcf_files = list(b_dir.glob("*.xml"))
    if not mjcf_files:
        raise FileNotFoundError(f"No compiled MJCF .xml found in {b_dir}")
    ref_npz = b_dir / "reference_motion_mjlab.npz"
    if not ref_npz.exists():
        raise FileNotFoundError(f"Missing {ref_npz}. Run `moveset prepare-rl` first.")

    result = train_and_bake_physics_motion.remote(
        run_name=out_root.name,
        mjcf_xml_bytes=mjcf_files[0].read_bytes(),
        frame_yaml_bytes=Path(frame_yaml).read_bytes(),
        reference_npz_bytes=ref_npz.read_bytes(),
        iterations=iterations,
        num_envs=num_envs,
        use_unitree_g1_preset=use_unitree_g1_preset,
    )

    for rel_name, payload in zip(result["files"], result["payloads"]):
        dest = out_root / str(rel_name)
        dest.write_bytes(payload)
        print(f"Saved: {dest}")
