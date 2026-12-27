"""Stage 3: Physics & Dynamics bridge for `mjlab` (MuJoCo-Warp GPU RL) and local MuJoCo validation.

Provides:
  1. `validate_physics_local`: Runs a fast CPU MuJoCo torque-saturated PD rollout of the
     retargeted motion against the compiled FrameSpec MJCF, measuring torque saturation,
     ground-contact feasibility, and balance drift — and can bake the physically simulated
     trajectory straight back to a canonical `MotionClip`.
  2. `generate_mjlab_task_bundle`: Generates a self-contained directory containing:
       - `<frame>.xml` (compiled MJCF with exact joint/torque/inertia specs)
       - `reference_motion_mjlab.npz` (Z-up motion file in mjlab tracking schema)
       - `task_config.py` (mjlab `ManagerBasedRlEnvCfg` + `RslRlOnPolicyRunnerCfg` registration)
     ready to run locally on your 16 GB RTX 4060 Ti OR on Modal via `modal_apps/modal_mjlab_rl.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from moveset_mocap.exporters.robotics_exporter import export_mjlab_npz
from moveset_mocap.frame_builder import (
    R_ZUP_TO_YUP,
    compile_mjcf,
    dof_to_local_quats_wxyz,
    forward_kinematics,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    y_up_to_z_up,
    z_up_to_y_up,
)
from moveset_mocap.schema import FrameSpec, MotionClip


@dataclass
class PhysicsValidationReport:
    """Summary of dynamic feasibility under gravity, ground friction, and actuator torque caps."""

    frame_name: str
    mujoco_available: bool
    num_frames: int
    mean_joint_tracking_err_deg: float
    max_torque_utilization_pct: float
    pct_frames_torque_saturated: float
    min_root_height_m: float
    fell_over: bool


def validate_physics_local(
    retargeted_clip: MotionClip,
    frame: FrameSpec,
    work_dir: str | Path,
    bake_simulated_clip: bool = False,
) -> Tuple[PhysicsValidationReport, Optional[MotionClip]]:
    """Simulate a torque-limited PD rollout in MuJoCo (CPU) to check physical feasibility.

    If `mujoco` is not installed locally, returns a graceful report noting MuJoCo is absent
    and points to `pip install moveset-mocap[mujoco]` or `modal_apps/modal_mjlab_rl.py`.
    """
    out_root = Path(work_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    mjcf_path = compile_mjcf(frame, out_root / f"{frame.name}.xml")

    try:
        import mujoco  # type: ignore
    except ImportError:
        return (
            PhysicsValidationReport(
                frame_name=frame.name,
                mujoco_available=False,
                num_frames=retargeted_clip.num_frames,
                mean_joint_tracking_err_deg=0.0,
                max_torque_utilization_pct=0.0,
                pct_frames_torque_saturated=0.0,
                min_root_height_m=float(np.min(retargeted_clip.root_pos[:, 1])),
                fell_over=False,
            ),
            None,
        )

    assert retargeted_clip.dof_pos is not None, "Expected retargeted clip with dof_pos populated."
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)

    T = retargeted_clip.num_frames
    dt_frame = 1.0 / retargeted_clip.fps
    substeps = max(int(round(dt_frame / model.opt.timestep)), 1)

    # Initialize qpos at frame 0 (Z-up coordinates)
    root_zup_0 = y_up_to_z_up(retargeted_clip.root_pos[0])
    # Add small clearance so feet start cleanly above floor plane
    root_zup_0[2] = max(root_zup_0[2], 0.05)
    root_R_yup_0 = Rotation.from_quat(quat_wxyz_to_xyzw(retargeted_clip.local_rot_quat[0, 0])).as_matrix()
    root_R_zup_0 = R_ZUP_TO_YUP.T @ root_R_yup_0 @ R_ZUP_TO_YUP
    root_q_zup_0 = quat_xyzw_to_wxyz(Rotation.from_matrix(root_R_zup_0).as_quat())

    data.qpos[0:3] = root_zup_0
    data.qpos[3:7] = root_q_zup_0
    n_dof = min(retargeted_clip.dof_pos.shape[1], model.nu)
    data.qpos[7 : 7 + n_dof] = retargeted_clip.dof_pos[0, :n_dof]
    mujoco.mj_forward(model, data)

    force_limits = np.abs(model.actuator_forcerange[:n_dof, 1])
    force_limits = np.where(force_limits > 1e-3, force_limits, 100.0)

    sim_root_yup = np.zeros((T, 3), dtype=np.float64)
    sim_root_q_yup = np.zeros((T, 4), dtype=np.float64)
    sim_dof = np.zeros((T, n_dof), dtype=np.float64)
    joint_errs: list[float] = []
    peak_util = 0.0
    sat_frames = 0
    min_root_z = float("inf")

    for t in range(T):
        target_q = retargeted_clip.dof_pos[t, :n_dof]
        data.ctrl[:n_dof] = target_q
        for _ in range(substeps):
            mujoco.mj_step(model, data)

        cur_q = data.qpos[7 : 7 + n_dof].copy()
        sim_dof[t] = cur_q
        joint_errs.append(float(np.rad2deg(np.mean(np.abs(cur_q - target_q)))))

        util = np.abs(data.actuator_force[:n_dof]) / force_limits
        peak_util = max(peak_util, float(np.max(util) * 100.0))
        if np.any(util >= 0.98):
            sat_frames += 1

        root_z = float(data.qpos[2])
        min_root_z = min(min_root_z, root_z)

        sim_root_yup[t] = z_up_to_y_up(data.qpos[0:3].copy())
        sim_R_zup = Rotation.from_quat(quat_wxyz_to_xyzw(data.qpos[3:7].copy())).as_matrix()
        sim_R_yup = R_ZUP_TO_YUP @ sim_R_zup @ R_ZUP_TO_YUP.T
        sim_root_q_yup[t] = quat_xyzw_to_wxyz(Rotation.from_matrix(sim_R_yup).as_quat())

    rest_h = abs(float(frame.joints[0].offset_m[1]))
    fell_over = min_root_z < (0.40 * rest_h)

    report = PhysicsValidationReport(
        frame_name=frame.name,
        mujoco_available=True,
        num_frames=T,
        mean_joint_tracking_err_deg=float(np.mean(joint_errs)),
        max_torque_utilization_pct=peak_util,
        pct_frames_torque_saturated=100.0 * sat_frames / max(T, 1),
        min_root_height_m=min_root_z,
        fell_over=fell_over,
    )

    baked_clip: Optional[MotionClip] = None
    if bake_simulated_clip:
        local_q = dof_to_local_quats_wxyz(frame, sim_root_q_yup, sim_dof)
        world_p, _ = forward_kinematics(
            retargeted_clip.parents, retargeted_clip.offsets, sim_root_yup, local_q
        )
        baked_clip = MotionClip(
            fps=retargeted_clip.fps,
            joint_names=retargeted_clip.joint_names,
            parents=retargeted_clip.parents,
            offsets=retargeted_clip.offsets,
            root_pos=sim_root_yup,
            local_rot_quat=local_q,
            joint_pos_world=world_p,
            foot_contacts=retargeted_clip.foot_contacts,
            dof_pos=sim_dof,
            dof_names=retargeted_clip.dof_names,
            source_format=f"mujoco_pd:{frame.name}",
            metadata={**retargeted_clip.metadata, "physics_pass": "mujoco_pd"},
        )

    return report, baked_clip


def generate_mjlab_task_bundle(
    retargeted_clip: MotionClip,
    frame: FrameSpec,
    bundle_dir: str | Path,
) -> Path:
    """Create a ready-to-train `mjlab` motion-imitation task bundle (MJCF + NPZ + Python config)."""
    root = Path(bundle_dir)
    root.mkdir(parents=True, exist_ok=True)

    mjcf_path = compile_mjcf(frame, root / f"{frame.name}.xml")
    motion_npz = export_mjlab_npz(retargeted_clip, frame, root / "reference_motion_mjlab.npz")

    task_id = f"Mjlab-Tracking-Flat-{frame.name.title().replace('_', '-')}"
    config_src = f'''"""Auto-generated mjlab (MuJoCo-Warp) motion-tracking task config for `{frame.name}`.

Launch locally on your 16 GB RTX 4060 Ti (after installing https://github.com/mujocolab/mjlab):
    uv run train {task_id} --env.scene.num-envs 2048 --motion_file {motion_npz.name}

Or run at 4096+ parallel envs on Modal L40S/A100:
    modal run modal_apps/modal_mjlab_rl.py --bundle-dir {root} --iterations 1500
"""

from pathlib import Path

TASK_ID = "{task_id}"
FRAME_NAME = "{frame.name}"
MJCF_PATH = Path(__file__).parent / "{mjcf_path.name}"
MOTION_NPZ_PATH = Path(__file__).parent / "{motion_npz.name}"
NUM_DOFS = {len(frame.dof_names())}
DOF_NAMES = {frame.dof_names()!r}
FOOT_BODIES = {frame.foot_joints!r}

# Recommended BeyondMimic / mjlab PPO tracking reward weights
REWARD_WEIGHTS = {{
    "anchor_pos": 1.0,
    "anchor_ori": 0.75,
    "body_pos": 1.5,
    "body_ori": 1.0,
    "body_lin_vel": 0.5,
    "body_ang_vel": 0.5,
    "joint_pos": 1.2,
    "joint_vel": 0.25,
    "action_rate_l2": -0.02,
    "joint_torque_l2": -1e-4,
    "dof_limit_penalty": -10.0,
}}
'''
    (root / "mjlab_task_config.py").write_text(config_src, encoding="utf-8")
    return root
