# moveset-mocap

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akarshgopal/remotion/blob/main/notebooks/moveset_oneclick_colab.ipynb)

End-to-end automated pipeline for turning **YouTube / video game movesets** into proportion-retargeted, joint- & physics-constrained 3D skeletal animations for **both Games (`.bvh` / `.fbx`) and Robotics (`MJCF` / `URDF` / `mjlab` `.npz` / `GMR` `.pkl` / `.csv`)**.

Designed around your exact hardware split:
- **Modal (A10G / L40S / A100)** → Serverless batch **NVIDIA GEM-X** extraction + **mjlab (MuJoCo-Warp)** GPU RL physics tracking.
- **Local RTX 4060 Ti (16 GB) + CPU** → Stage 2 constrained retargeting, MuJoCo physics checks, Blender headless `.fbx` export, and optional local GEM-X inference.
- **Google Colab** → Quick notebook prototyping (`notebooks/colab_prototype.ipynb`).

---

## Pipeline Architecture

```text
YouTube URL / MP4
   │
   ▼  Stage 0: Ingest & Game-Clip Cleanup (yt-dlp + ffmpeg 30 fps + HUD crop + PySceneDetect)
   │
   ▼  Stage 1: NVIDIA GEM-X (Modal A10G or local 16GB 4060 Ti)
   │           • Commercial-permissive SOMA 77-joint Body Motion + ViPE moving-camera SLAM
   │           • Optional EgoHand-v1 detailed finger tracking
   │
   ▼  Stage 2: Constrained Retargeting (Local CPU/GPU via FrameSpec YAML)
   │           • Non-uniform height/proportion scaling + chain-preserving bone transfer
   │           • Hard joint ROM bounds (deg) & hard angular velocity limits (deg/s)
   │           • Stance foot-contact locking & anti-floor-penetration
   │           • Built-in solver + optional PyRoki (JAX) and GMR (Mink) backends
   │
   ▼  Stage 3: Physics & Dynamics Limitations (Optional)
   │           • Local MuJoCo torque-saturated PD validation & baking
   │           • Modal GPU RL tracking via `mjlab` (MuJoCo-Warp + RSL-RL PPO)
   │
   ▼  Stage 4: Dual Exporters
               • Games:    .bvh (UE5 Manny / Mixamo / Unity presets) + Blender headless .fbx
               • Robotics: mjlab .npz, GMR .pkl, controller .csv, compiled MJCF .xml & URDF .urdf
```

---

## 1. Local Installation (Workstation / RTX 4060 Ti 16 GB)

```bash
cd moveset-mocap
uv venv && source .venv/bin/activate   # or: python3 -m venv .venv && source .venv/bin/activate

# Core retargeter + exporters + CLI
uv pip install -e ".[ingest,modal,mujoco,dev]"
```

Verify immediately offline with the built-in synthetic combat moveset demo:

```bash
# Games preset (2.05m Heavy Knight with strict armor ROM & speed caps, UE5 Manny bone names)
moveset demo --frame configs/frames/heavy_knight.yaml --rig-preset ue5_manny --out outputs/demo_knight

# Robotics preset (1.27m Unitree G1 29-DoF with real motor limits)
moveset demo --frame configs/frames/unitree_g1_29dof.yaml --out outputs/demo_g1
```

---

## 2. Running Stage 1 (NVIDIA GEM-X) on Modal

Make sure `modal token set` is configured on your local machine.

```bash
# Step A (one-time): Cache NVIDIA GEM-X + SOMA weights into a persistent Modal Volume
modal run modal_apps/modal_gemx.py::download_weights

# Step B: Extract a 10-second YouTube moveset clip on Modal A10G
modal run modal_apps/modal_gemx.py \
  --source "https://www.youtube.com/watch?v=YOUR_VIDEO_ID" \
  --start-sec 15.0 --end-sec 25.0 \
  --hud-crop-top 0.08 --hud-crop-bottom 0.10 \
  --camera-mode vipe \
  --out-dir outputs/boss_combo
```

> **Optional Local Extraction (16 GB RTX 4060 Ti):** Clone `NVlabs/GEM-X`, download `nvidia/GEM-X` weights, and run:
> ```bash
> moveset ingest "https://www.youtube.com/watch?v=..." --start-sec 15 --end-sec 25 --out outputs/ingest
> moveset extract-local outputs/ingest/shots/shot_000.mp4 --gemx-repo ~/GEM-X --soma-assets ~/weights/soma --out outputs/boss_combo
> ```

---

## 3. Stage 2 & Stage 4: Retarget + Enforce Frame Limits + Export (Games & Robotics)

Take any extracted `motion_clip.npz` and retarget it onto any declarative `configs/frames/*.yaml` frame (or create your own):

```bash
# Export for Unreal Engine 5 (BVH + headless Blender FBX + compiled MJCF/URDF + mjlab bundle)
moveset retarget outputs/boss_combo/shot_000/motion_clip.npz \
  configs/frames/heavy_knight.yaml \
  --rig-preset ue5_manny \
  --blender-fbx ue5 \
  --out outputs/boss_combo_knight

# Export for Robotics (Unitree G1 29-DoF: mjlab .npz + GMR .pkl + controller .csv + MJCF/URDF)
moveset retarget outputs/boss_combo/shot_000/motion_clip.npz \
  configs/frames/unitree_g1_29dof.yaml \
  --out outputs/boss_combo_g1
```

---

## 4. Stage 3: True Physics & Dynamics Enforcement (`mjlab` RL on Modal + Local MuJoCo)

Kinematic retargeting guarantees **joint angle and speed bounds**. To also enforce **gravity, ground friction, balance, and actuator torque limits** on wild game movesets:

```bash
# Quick local MuJoCo torque & balance sanity check (CPU)
moveset validate-physics outputs/boss_combo_g1/unitree_g1_29dof_retargeted.npz \
  configs/frames/unitree_g1_29dof.yaml --bake --out outputs/boss_combo_g1/physics

# Full GPU RL Motion Tracking on Modal L40S (4096 parallel MuJoCo-Warp envs via mjlab)
modal run modal_apps/modal_mjlab_rl.py \
  --bundle-dir outputs/boss_combo_g1/mjlab_rl_bundle \
  --frame-yaml configs/frames/unitree_g1_29dof.yaml \
  --use-unitree-g1-preset \
  --iterations 1500 \
  --out-dir outputs/boss_combo_g1/rl_baked
```

Then convert `outputs/boss_combo_g1/rl_baked/physics_baked_clip.npz` straight back into `.bvh`/`.fbx` or robot `.npz`/`.pkl`!

---

## Customizing Your Own Character or Robot Frame

Copy any YAML in `configs/frames/`:
- **`ue5_manny.yaml`** — 1.78m human game rig (includes `ue5_manny`, `mixamo`, and `unity_humanoid` bone maps)
- **`heavy_knight.yaml`** — 2.05m bulky armored character (wide pauldrons, restricted ROM, heavy inertia)
- **`stylized_agile.yaml`** — 1.62m acrobatic game character
- **`unitree_g1_29dof.yaml`** — 1.27m Unitree G1 29-DoF humanoid robot

Edit `offset_m` (bone lengths/widths), `rom_deg` (per-axis angular limits), `max_vel_deg_s` (speed caps), and `mass_kg` / `max_torque_nm` (physics limits). `moveset compile-frame` automatically compiles your YAML into both **MuJoCo MJCF (`.xml`)** and **URDF (`.urdf`)**.

---

## Running Tests

```bash
pytest -v
```
