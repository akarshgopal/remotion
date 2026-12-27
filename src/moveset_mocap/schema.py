"""Core data contracts for canonical 3D motion clips and target character/robot frames."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import yaml
from pydantic import BaseModel, Field, field_validator


class JointLimitSpec(BaseModel):
    """Per-axis rotational bounds, speed limits, and actuator dynamics for a single joint."""

    name: str
    parent: Optional[str] = None
    # Offset from parent joint in meters (right-handed Y-up for canonical skeleton; Z-up auto-converted for MJCF/URDF)
    offset_m: Tuple[float, float, float]
    # Active Euler rotation axes for this joint (subset of 'x', 'y', 'z'), e.g. ['x', 'y', 'z'] or ['x'] for hinge knee
    axes: List[Literal["x", "y", "z"]] = Field(default_factory=lambda: ["x", "y", "z"])
    # Min/max angle in degrees per active axis, keyed by 'x', 'y', 'z'
    rom_deg: Dict[Literal["x", "y", "z"], Tuple[float, float]] = Field(default_factory=dict)
    # Maximum angular velocity per active axis in deg/s
    max_vel_deg_s: float = 360.0
    # Maximum angular acceleration in deg/s^2 (used for jerk/accel limiting)
    max_acc_deg_s2: float = 2400.0
    # Physics parameters for MJCF/URDF & mjlab RL tracking
    mass_kg: float = 2.5
    max_torque_nm: float = 80.0
    stiffness_kp: float = 120.0
    damping_kd: float = 8.0
    capsule_radius_m: float = 0.045
    # Optional canonical source joint name (SOMA / SMPL) that drives this target joint
    source_joint: Optional[str] = None


class FrameSpec(BaseModel):
    """Declarative specification of a game character rig or robotics frame."""

    name: str
    domain: Literal["game", "robotics", "hybrid"] = "hybrid"
    description: str = ""
    # Target standing height in meters (used for global root translation scaling)
    target_height_m: float = 1.75
    # Global linear root velocity / jump height limits
    max_root_speed_m_s: float = 8.0
    max_jump_height_m: float = 1.2
    # Foot contact locking threshold (horizontal speed in m/s below which stance foot is pinned)
    foot_contact_vel_thresh_m_s: float = 0.08
    foot_contact_height_thresh_m: float = 0.09
    foot_joints: List[str] = Field(default_factory=lambda: ["left_foot", "right_foot"])
    # Joint hierarchy in topological order (root first)
    joints: List[JointLimitSpec]
    # Optional target rig bone name remappings (e.g. ue5_manny, mixamo, unity_humanoid, urdf)
    rig_presets: Dict[str, Dict[str, str]] = Field(default_factory=dict)

    @field_validator("joints")
    @classmethod
    def validate_hierarchy(cls, joints: List[JointLimitSpec]) -> List[JointLimitSpec]:
        if not joints:
            raise ValueError("FrameSpec.joints must not be empty.")
        if joints[0].parent is not None:
            raise ValueError("First joint in FrameSpec.joints must be root (parent=None).")
        seen = set()
        for j in joints:
            if j.name in seen:
                raise ValueError(f"Duplicate joint name: {j.name}")
            if j.parent is not None and j.parent not in seen:
                raise ValueError(
                    f"Joint '{j.name}' references parent '{j.parent}' before it is defined."
                )
            for axis in j.axes:
                if axis in j.rom_deg:
                    lo, hi = j.rom_deg[axis]
                    if lo > hi:
                        raise ValueError(f"Joint '{j.name}' axis '{axis}' has min > max: {(lo, hi)}")
            seen.add(j.name)
        return joints

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FrameSpec":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.model_dump(mode="python"), sort_keys=False),
            encoding="utf-8",
        )

    def joint_index(self) -> Dict[str, int]:
        return {j.name: i for i, j in enumerate(self.joints)}

    def dof_names(self) -> List[str]:
        """Ordered list of 1-DoF hinge names (excluding 6-DoF root freejoint)."""
        names: List[str] = []
        for j in self.joints[1:]:
            for axis in j.axes:
                names.append(f"{j.name}_{axis}")
        return names

    def dof_limits_rad(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (lower_rad, upper_rad, max_vel_rad_s) arrays for all non-root DoFs."""
        lows, highs, vels = [], [], []
        for j in self.joints[1:]:
            for axis in j.axes:
                lo_deg, hi_deg = j.rom_deg.get(axis, (-180.0, 180.0))
                lows.append(np.deg2rad(lo_deg))
                highs.append(np.deg2rad(hi_deg))
                vels.append(np.deg2rad(j.max_vel_deg_s))
        return (
            np.asarray(lows, dtype=np.float64),
            np.asarray(highs, dtype=np.float64),
            np.asarray(vels, dtype=np.float64),
        )


class MotionClip:
    """Canonical world-space motion container shared across Stages 1–4.

    Coordinate convention (canonical):
      - Right-handed Y-up (matches BVH/FBX/GEM-X camera-aligned world space; converted to Z-up automatically
        for MuJoCo/URDF/mjlab robotics export).
      - `joint_names`: list of J joint names.
      - `parents`: int array (J,), -1 for root.
      - `offsets`: float64 array (J, 3) rest-pose bone offsets in meters.
      - `root_pos`: float64 array (T, 3) world root position in meters.
      - `local_rot_quat`: float64 array (T, J, 4) local joint rotations in (w, x, y, z) unit quaternions.
      - `joint_pos_world`: optional float64 array (T, J, 3) world joint positions in meters.
      - `foot_contacts`: optional float64 array (T, 2) contact probabilities [left_foot, right_foot] in [0, 1].
      - `dof_pos`: optional float64 array (T, D) generalized 1-DoF joint angles in radians (for retargeted frames).
      - `dof_names`: optional list of D DoF names matching `dof_pos`.
    """

    def __init__(
        self,
        fps: float,
        joint_names: List[str],
        parents: np.ndarray,
        offsets: np.ndarray,
        root_pos: np.ndarray,
        local_rot_quat: np.ndarray,
        joint_pos_world: Optional[np.ndarray] = None,
        foot_contacts: Optional[np.ndarray] = None,
        dof_pos: Optional[np.ndarray] = None,
        dof_names: Optional[List[str]] = None,
        source_format: str = "soma77",
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        self.fps = float(fps)
        self.joint_names = list(joint_names)
        self.parents = np.asarray(parents, dtype=np.int32)
        self.offsets = np.asarray(offsets, dtype=np.float64)
        self.root_pos = np.asarray(root_pos, dtype=np.float64)
        self.local_rot_quat = np.asarray(local_rot_quat, dtype=np.float64)
        self.joint_pos_world = (
            None if joint_pos_world is None else np.asarray(joint_pos_world, dtype=np.float64)
        )
        self.foot_contacts = (
            None if foot_contacts is None else np.asarray(foot_contacts, dtype=np.float64)
        )
        self.dof_pos = None if dof_pos is None else np.asarray(dof_pos, dtype=np.float64)
        self.dof_names = None if dof_names is None else list(dof_names)
        self.source_format = source_format
        self.metadata = dict(metadata or {})

    @property
    def num_frames(self) -> int:
        return int(self.root_pos.shape[0])

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {
            "fps": np.asarray([self.fps], dtype=np.float64),
            "joint_names": np.asarray(self.joint_names, dtype=str),
            "parents": self.parents,
            "offsets": self.offsets,
            "root_pos": self.root_pos,
            "local_rot_quat": self.local_rot_quat,
            "source_format": np.asarray([self.source_format], dtype=str),
        }
        if self.joint_pos_world is not None:
            payload["joint_pos_world"] = self.joint_pos_world
        if self.foot_contacts is not None:
            payload["foot_contacts"] = self.foot_contacts
        if self.dof_pos is not None:
            payload["dof_pos"] = self.dof_pos
        if self.dof_names is not None:
            payload["dof_names"] = np.asarray(self.dof_names, dtype=str)
        np.savez_compressed(out, **payload)
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> "MotionClip":
        data = np.load(Path(path), allow_pickle=False)
        return cls(
            fps=float(data["fps"][0]),
            joint_names=[str(x) for x in data["joint_names"].tolist()],
            parents=data["parents"],
            offsets=data["offsets"],
            root_pos=data["root_pos"],
            local_rot_quat=data["local_rot_quat"],
            joint_pos_world=data["joint_pos_world"] if "joint_pos_world" in data else None,
            foot_contacts=data["foot_contacts"] if "foot_contacts" in data else None,
            dof_pos=data["dof_pos"] if "dof_pos" in data else None,
            dof_names=[str(x) for x in data["dof_names"].tolist()]
            if "dof_names" in data
            else None,
            source_format=str(data["source_format"][0]) if "source_format" in data else "unknown",
        )
