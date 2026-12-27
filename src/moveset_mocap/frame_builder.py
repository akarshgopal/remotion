"""Compile declarative FrameSpec YAML files into MuJoCo MJCF (.xml), URDF (.urdf),
and run fast vectorized Forward Kinematics in canonical Y-up or robotics Z-up coordinates.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple
from xml.dom import minidom

import numpy as np
from scipy.spatial.transform import Rotation

from moveset_mocap.schema import FrameSpec, JointLimitSpec


def y_up_to_z_up(vec: np.ndarray) -> np.ndarray:
    """Convert right-handed Y-up (X-right, Y-up, Z-forward) to robotics Z-up (X-forward, Y-left, Z-up).

    Mapping: (x_y, y_y, z_y) -> (z_y, -x_y, y_y), det = +1 (proper rotation).
    """
    v = np.asarray(vec, dtype=np.float64)
    out = np.empty_like(v)
    out[..., 0] = v[..., 2]
    out[..., 1] = -v[..., 0]
    out[..., 2] = v[..., 1]
    return out


def z_up_to_y_up(vec: np.ndarray) -> np.ndarray:
    """Inverse of `y_up_to_z_up`: (x_z, y_z, z_z) -> (-y_z, z_z, x_z)."""
    v = np.asarray(vec, dtype=np.float64)
    out = np.empty_like(v)
    out[..., 0] = -v[..., 1]
    out[..., 1] = v[..., 2]
    out[..., 2] = v[..., 0]
    return out


# Rotation matrix R such that v_zup = R @ v_yup
R_YUP_TO_ZUP = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
R_ZUP_TO_YUP = R_YUP_TO_ZUP.T


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def rotmat_y_up_to_z_up(R: np.ndarray) -> np.ndarray:
    """Similarity transform of a 3x3 rotation matrix from Y-up frame to Z-up frame."""
    return R_YUP_TO_ZUP @ R @ R_ZUP_TO_YUP


def forward_kinematics(
    parents: np.ndarray,
    offsets: np.ndarray,
    root_pos: np.ndarray,
    local_rot_quat_wxyz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute world joint positions (T, J, 3) and world rotations (T, J, 3, 3).

    Args:
        parents: (J,) int array, -1 for root.
        offsets: (J, 3) rest offsets in meters.
        root_pos: (T, 3) world root translation.
        local_rot_quat_wxyz: (T, J, 4) local joint quaternions (w, x, y, z).
    """
    T, J = local_rot_quat_wxyz.shape[:2]
    local_R = Rotation.from_quat(
        quat_wxyz_to_xyzw(local_rot_quat_wxyz.reshape(-1, 4))
    ).as_matrix().reshape(T, J, 3, 3)

    world_pos = np.zeros((T, J, 3), dtype=np.float64)
    world_R = np.zeros((T, J, 3, 3), dtype=np.float64)

    world_pos[:, 0] = root_pos
    world_R[:, 0] = local_R[:, 0]

    for j in range(1, J):
        p = int(parents[j])
        world_R[:, j] = world_R[:, p] @ local_R[:, j]
        world_pos[:, j] = world_pos[:, p] + np.einsum("tij,j->ti", world_R[:, p], offsets[j])

    return world_pos, world_R


def dof_to_local_quats_wxyz(
    frame: FrameSpec,
    root_quat_wxyz: np.ndarray,
    dof_pos: np.ndarray,
) -> np.ndarray:
    """Convert root quaternion (T, 4) + 1-DoF hinge vector (T, D) into per-joint local quats (T, J, 4)."""
    T = root_quat_wxyz.shape[0]
    J = len(frame.joints)
    out = np.zeros((T, J, 4), dtype=np.float64)
    out[:, 0] = root_quat_wxyz

    idx = 0
    for j_idx, j_spec in enumerate(frame.joints[1:], start=1):
        n_ax = len(j_spec.axes)
        if n_ax == 0:
            out[:, j_idx, 0] = 1.0
            continue
        angles = dof_pos[:, idx : idx + n_ax]
        seq = "".join(j_spec.axes)  # intrinsic/extrinsic matches MJCF sequential hinge order
        rot = Rotation.from_euler(seq, angles, degrees=False)
        out[:, j_idx] = quat_xyzw_to_wxyz(rot.as_quat())
        idx += n_ax
    return out


def _pretty_xml(elem: ET.Element) -> str:
    raw = ET.tostring(elem, encoding="utf-8")
    return minidom.parseString(raw).toprettyxml(indent="  ")


def _axis_vector_z_up(axis: str) -> str:
    """Map canonical Y-up axis ('x', 'y', 'z') into robotics Z-up hinge axis vector."""
    canonical = {
        "x": np.array([1.0, 0.0, 0.0]),
        "y": np.array([0.0, 1.0, 0.0]),
        "z": np.array([0.0, 0.0, 1.0]),
    }[axis]
    zup = y_up_to_z_up(canonical)
    return f"{zup[0]:.4g} {zup[1]:.4g} {zup[2]:.4g}"


def compile_mjcf(frame: FrameSpec, out_path: str | Path) -> Path:
    """Compile a FrameSpec into a simulation-ready MuJoCo MJCF (.xml) with joint limits,
    inertial capsules, floor plane, and PD/torque-limited actuators for mjlab & MuJoCo."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    children_map: Dict[str, List[JointLimitSpec]] = {j.name: [] for j in frame.joints}
    for j in frame.joints[1:]:
        assert j.parent is not None
        children_map[j.parent].append(j)

    mujoco = ET.Element("mujoco", model=frame.name)
    ET.SubElement(
        mujoco,
        "compiler",
        angle="radian",
        coordinate="local",
        autolimits="true",
    )
    ET.SubElement(mujoco, "option", timestep="0.002", iterations="50", integrator="implicitfast")

    default = ET.SubElement(mujoco, "default")
    ET.SubElement(default, "joint", limited="true", armature="0.01", damping="1.0")
    ET.SubElement(
        default,
        "geom",
        condim="3",
        friction="1.0 0.005 0.0001",
        rgba="0.32 0.56 0.82 1.0",
    )

    asset = ET.SubElement(mujoco, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        rgb1="0.16 0.19 0.24",
        rgb2="0.22 0.26 0.32",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="grid_mat",
        texture="grid",
        texrepeat="12 12",
        reflectance="0.15",
    )

    worldbody = ET.SubElement(mujoco, "worldbody")
    ET.SubElement(worldbody, "light", pos="0 0 4.5", dir="0 0 -1", diffuse="0.9 0.9 0.9")
    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        size="25 25 0.05",
        material="grid_mat",
    )

    actuator = ET.SubElement(mujoco, "actuator")

    def add_body(parent_elem: ET.Element, j_spec: JointLimitSpec, is_root: bool) -> None:
        pos_zup = y_up_to_z_up(np.asarray(j_spec.offset_m, dtype=np.float64))
        body = ET.SubElement(
            parent_elem,
            "body",
            name=j_spec.name,
            pos=f"{pos_zup[0]:.5f} {pos_zup[1]:.5f} {pos_zup[2]:.5f}",
        )
        ET.SubElement(body, "site", name=f"{j_spec.name}_site", pos="0 0 0", size="0.02")

        if is_root:
            ET.SubElement(body, "freejoint", name=f"{j_spec.name}_free")
        else:
            for axis in j_spec.axes:
                dof_name = f"{j_spec.name}_{axis}"
                lo_deg, hi_deg = j_spec.rom_deg.get(axis, (-180.0, 180.0))
                lo_rad, hi_rad = np.deg2rad(lo_deg), np.deg2rad(hi_deg)
                ET.SubElement(
                    body,
                    "joint",
                    name=dof_name,
                    type="hinge",
                    axis=_axis_vector_z_up(axis),
                    range=f"{lo_rad:.5f} {hi_rad:.5f}",
                    damping=f"{j_spec.damping_kd:.3f}",
                )
                ET.SubElement(
                    actuator,
                    "position",
                    name=f"{dof_name}_act",
                    joint=dof_name,
                    kp=f"{j_spec.stiffness_kp:.2f}",
                    kv=f"{j_spec.damping_kd:.2f}",
                    forcerange=f"{-j_spec.max_torque_nm:.2f} {j_spec.max_torque_nm:.2f}",
                    ctrlrange=f"{lo_rad:.5f} {hi_rad:.5f}",
                )

        # Add collision/inertia geometry spanning toward child(ren) or a compact sphere for leaf
        kids = children_map[j_spec.name]
        if kids:
            per_mass = max(j_spec.mass_kg / len(kids), 0.15)
            for idx, child in enumerate(kids):
                c_zup = y_up_to_z_up(np.asarray(child.offset_m, dtype=np.float64))
                length = float(np.linalg.norm(c_zup))
                if length > 1e-3:
                    ET.SubElement(
                        body,
                        "geom",
                        name=f"{j_spec.name}_link_{idx}",
                        type="capsule",
                        fromto=f"0 0 0 {c_zup[0]:.5f} {c_zup[1]:.5f} {c_zup[2]:.5f}",
                        size=f"{j_spec.capsule_radius_m:.4f}",
                        mass=f"{per_mass:.3f}",
                    )
                else:
                    ET.SubElement(
                        body,
                        "geom",
                        name=f"{j_spec.name}_geom_{idx}",
                        type="sphere",
                        size=f"{j_spec.capsule_radius_m:.4f}",
                        mass=f"{per_mass:.3f}",
                    )
        else:
            if j_spec.name in frame.foot_joints:
                # Flat box foot for stable ground contact in simulation
                ET.SubElement(
                    body,
                    "geom",
                    name=f"{j_spec.name}_sole",
                    type="box",
                    pos="0.04 0 -0.025",
                    size="0.10 0.045 0.025",
                    mass=f"{max(j_spec.mass_kg, 0.4):.3f}",
                    rgba="0.88 0.44 0.25 1.0",
                )
            else:
                ET.SubElement(
                    body,
                    "geom",
                    name=f"{j_spec.name}_tip",
                    type="sphere",
                    size=f"{j_spec.capsule_radius_m:.4f}",
                    mass=f"{max(j_spec.mass_kg, 0.2):.3f}",
                )

        for child in kids:
            add_body(body, child, is_root=False)

    add_body(worldbody, frame.joints[0], is_root=True)
    out.write_text(_pretty_xml(mujoco), encoding="utf-8")
    return out


def compile_urdf(frame: FrameSpec, out_path: str | Path) -> Path:
    """Compile a FrameSpec into a standard URDF (.urdf) for PyRoki / ROS2 / Isaac / GMR."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    robot = ET.Element("robot", name=frame.name)

    def add_link(link_name: str, mass: float, radius: float) -> None:
        link = ET.SubElement(robot, "link", name=link_name)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", value=f"{max(mass, 0.05):.4f}")
        i_val = max(0.4 * mass * (radius**2), 1e-4)
        ET.SubElement(
            inertial,
            "inertia",
            ixx=f"{i_val:.6f}",
            ixy="0",
            ixz="0",
            iyy=f"{i_val:.6f}",
            iyz="0",
            izz=f"{i_val:.6f}",
        )
        visual = ET.SubElement(link, "visual")
        geom = ET.SubElement(visual, "geometry")
        ET.SubElement(geom, "sphere", radius=f"{radius:.4f}")

    # Root link
    root = frame.joints[0]
    add_link(root.name, root.mass_kg, root.capsule_radius_m)

    for j_spec in frame.joints[1:]:
        assert j_spec.parent is not None
        pos_zup = y_up_to_z_up(np.asarray(j_spec.offset_m, dtype=np.float64))
        prev_link = j_spec.parent
        axes = j_spec.axes or ["x"]

        for ax_idx, axis in enumerate(axes):
            is_last = ax_idx == len(axes) - 1
            child_link = j_spec.name if is_last else f"{j_spec.name}_virt_{axis}"
            add_link(
                child_link,
                j_spec.mass_kg if is_last else 0.01,
                j_spec.capsule_radius_m if is_last else 0.01,
            )
            joint_el = ET.SubElement(
                robot, "joint", name=f"{j_spec.name}_{axis}", type="revolute"
            )
            ET.SubElement(joint_el, "parent", link=prev_link)
            ET.SubElement(joint_el, "child", link=child_link)
            if ax_idx == 0:
                xyz = f"{pos_zup[0]:.5f} {pos_zup[1]:.5f} {pos_zup[2]:.5f}"
            else:
                xyz = "0 0 0"
            ET.SubElement(joint_el, "origin", xyz=xyz, rpy="0 0 0")
            ET.SubElement(joint_el, "axis", xyz=_axis_vector_z_up(axis))
            lo_deg, hi_deg = j_spec.rom_deg.get(axis, (-180.0, 180.0))
            ET.SubElement(
                joint_el,
                "limit",
                lower=f"{np.deg2rad(lo_deg):.5f}",
                upper=f"{np.deg2rad(hi_deg):.5f}",
                effort=f"{j_spec.max_torque_nm:.2f}",
                velocity=f"{np.deg2rad(j_spec.max_vel_deg_s):.4f}",
            )
            prev_link = child_link

    out.write_text(_pretty_xml(robot), encoding="utf-8")
    return out
