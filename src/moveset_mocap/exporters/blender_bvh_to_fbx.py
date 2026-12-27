"""Headless Blender script: Convert exported `.bvh` into game-engine-ready `.fbx`
for Unreal Engine 5, Unity, or Blender/Maya.

Usage on your local machine (with Blender 4.0+ installed):
    blender --background --python src/moveset_mocap/exporters/blender_bvh_to_fbx.py -- \
        --input outputs/heavy_knight.bvh \
        --output outputs/heavy_knight.fbx \
        --target ue5
"""

from __future__ import annotations

import argparse
import sys


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Headless Blender BVH -> FBX converter")
    parser.add_argument("--input", required=True, help="Input .bvh file path")
    parser.add_argument("--output", required=True, help="Output .fbx file path")
    parser.add_argument(
        "--target",
        choices=["ue5", "unity", "blender"],
        default="ue5",
        help="Engine axis/scale preset",
    )
    parser.add_argument("--fps", type=int, default=30, help="Scene FPS")
    return parser.parse_args(argv)


def main() -> None:
    import bpy  # type: ignore  # Available inside Blender's Python runtime

    args = parse_args()

    # Clear default scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = args.fps

    # Import BVH (BVH is exported in centimeters -> scale 0.01 brings into Blender meters)
    bpy.ops.import_anim.bvh(
        filepath=args.input,
        global_scale=0.01,
        frame_start=1,
        use_fps_scale=False,
        update_scene_fps=True,
        update_scene_duration=True,
        axis_forward="-Z",
        axis_up="Y",
    )

    armature = bpy.context.active_object
    if armature is not None:
        armature.name = "Armature"

    # Engine-specific FBX export settings
    if args.target == "ue5":
        bpy.ops.export_scene.fbx(
            filepath=args.output,
            use_selection=False,
            object_types={"ARMATURE"},
            global_scale=1.0,
            apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_ALL",
            axis_forward="-Y",
            axis_up="Z",
            primary_bone_axis="Y",
            secondary_bone_axis="X",
            armature_nodetype="NULL",
            add_leaf_bones=False,
            bake_anim=True,
            bake_anim_use_all_bones=True,
            bake_anim_use_nla_strips=False,
            bake_anim_use_all_actions=False,
            bake_anim_simplify_factor=0.0,
        )
    elif args.target == "unity":
        bpy.ops.export_scene.fbx(
            filepath=args.output,
            use_selection=False,
            object_types={"ARMATURE"},
            global_scale=1.0,
            apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_UNITS",
            axis_forward="-Z",
            axis_up="Y",
            add_leaf_bones=False,
            bake_anim=True,
            bake_anim_simplify_factor=0.0,
        )
    else:
        bpy.ops.export_scene.fbx(
            filepath=args.output,
            use_selection=False,
            object_types={"ARMATURE"},
            add_leaf_bones=False,
            bake_anim=True,
        )

    print(f"[blender_bvh_to_fbx] Exported {args.output} (target={args.target})")


if __name__ == "__main__":
    main()
