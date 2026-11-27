# Module 05: AetherTwin — NVIDIA-Style Physical AI Vision-Sim Studio

A **pure-software, zero-hardware Physical AI studio** inspired by **NVIDIA Isaac Sim / Omniverse / GR00T**. Move in front of your camera (or move the camera itself) and watch OpenCV perception, optical-flow ego-motion, a 3D articulated robotic arm + rigid-body physics arena, and a PyTorch Action-Chunking neural policy respond in real time.

---

## Features

1. **Camera-Coupled Embodied Control (`vision_perception.py`)**
   - Sparse **Lucas-Kanade Optical Flow + Affine Homography** (`cv2.calcOpticalFlowPyrLK`) tracks camera pan/tilt/scale ego-motion in real time.
   - Motion + adaptive saliency segmentation tracks your hand/target 3D coordinates `(x, y, z)`, velocity, and grasp/pinch trigger.
   - Includes `SyntheticCameraFeed` for zero-hardware testing or headless CI.

2. **3D Robot & Rigid-Body Physics Digital Twin (`physics_twin.py`)**
   - **4-DoF Articulated Manipulator + Parallel Gripper** with analytical Forward Kinematics, 3x4 Jacobian, Damped Least Squares (DLS) Inverse Kinematics, and PD + Gravity Compensation torques.
   - **Dynamic Physics Arena**: gravity (`-9.81 m/s²`), floor restitution & friction, magnetic gripper pick-and-place, and **Camera Ego-Motion Force Coupling** (moving the camera shifts the 3D virtual viewpoint and imparts inertial forces to physics cubes).

3. **PyTorch Action-Chunking Neural Policy (`neural_policy.py`)**
   - `EmbodiedActionChunkNet` predicts 6-step future joint + gripper action chunks from 14D proprioceptive + visual state.
   - Auto-selects `CUDA` (local RTX 4050 GPU or Google Colab T4/L4/A100) or `CPU`.
   - Supports live demonstration recording (`TELEOP`) -> one-click PyTorch training -> closed-loop `AUTONOMOUS` mode.

4. **Fully Online Web Studio (`app_online.py`) & Desktop Cockpit (`app_desktop.py`)**
   - **Online Web Studio (`http://127.0.0.1:7860`)**: Supports Browser Webcam (`getUserMedia` -> `/api/process_frame`), local PC OpenCV Webcam, or Virtual Camera, paired with a live 60 FPS 3D HTML5 Canvas Twin! Works locally AND over **Google Colab GPU**.
   - **Desktop OpenCV Cockpit**: Side-by-side live HUD + 3D software-rendered twin at ultra-low latency.

---

## Quickstart

### Option A: Fully Online Browser Studio (Recommended — PC & Colab)
```bash
python 05_nvidia_style_physical_ai_studio/app_online.py
```
Then open `http://127.0.0.1:7860` and click **"Start Live Browser Webcam"** (or **"Use PC OpenCV Cam"**).

### Option B: Desktop OpenCV Cockpit
```bash
# Live webcam + 3D physics twin:
python 05_nvidia_style_physical_ai_studio/app_desktop.py

# Headless verification with virtual camera:
python 05_nvidia_style_physical_ai_studio/app_desktop.py --virtual --headless --frames 60
```
