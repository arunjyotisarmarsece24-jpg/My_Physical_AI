# Physical AI & Simulation Laboratory

[![Physics Twin](https://img.shields.io/badge/Physical%20AI-AetherTwin%20%2B%20MuJoCo-76b900.svg)](05_nvidia_style_physical_ai_studio/README.md)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B%20Online%20Vision-blue.svg)](https://opencv.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arunjyotisarmarsece24-jpg/My_Physical_AI/blob/main/colab/Physical_AI_Colab_GPU.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%20--%203.13-brightgreen.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](LICENSE)
[![Author](https://img.shields.io/badge/Author-Arunjyoti%20Sarma%20(IIT%20BHU)-orange.svg)](https://github.com/arunjyotisarmarsece24-jpg)

A rigorous, **100% free and open-source, zero-hardware** codebase for **Physical AI (Embodied Intelligence, OpenCV Camera-Coupled Digital Twins, Rigid Body Dynamics, Physics Simulation, and Robot Learning)** — compatible with both **Local PC AI/ML (CPU + NVIDIA RTX GPU)** and **Google Colab GPU (T4 / L4 / A100)**.

---

## 🎬 Live MuJoCo Operational-Space Impedance & Contact Compliance

![Physical AI Impedance Twin](docs/images/physical_ai_impedance_twin.gif)

| Day 03 Benchmark (`daily_practice/day_03_cartesian_impedance`) | Key Physical Metrics |
| :---: | :--- |
| ![Day 03 Impedance Benchmark](daily_practice/day_03_cartesian_impedance/impedance_benchmark.png) | • **Figure-8 Steady RMS Error:** `2.874 mm` with `6.594e-05` nullspace leakage<br>• **Rigid Wall Contact Force:** `36.24 N` (`Kp=250`) vs `220.34 N` (`Kp=4000`)<br>• **15 N External Impulse:** Recovers to `0.000 mm` steady error |

---

## 🖥️ Supported Hardware & Cloud GPU Profiles

1. **Local Laptop / PC AI & Vision Profile (Verified)**:
   - **CPU**: 13th Gen Intel® Core™ i5-13420H (12 Logical Processors) *(also compatible with Intel® Core™ i7-14700T 28-Thread lab hosts)*
   - **RAM**: 16 GB
   - **GPU**: **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)**
   - **Camera**: Live OpenCV Webcam (`HP Wide Vision HD Camera`) or Browser WebRTC Webcam
   - **Note on Local PyTorch CUDA**: If `python scripts/check_env.py` reports CPU-only PyTorch on your RTX 4050 PC, enable CUDA locally with:
     ```bash
     pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
     ```
2. **Google Colab Cloud GPU Profile (`colab/Physical_AI_Colab_GPU.ipynb`)**:
   - **GPU**: NVIDIA Tesla T4 (16 GB) / L4 / A100
   - **Live Online Camera Coupling**: Stream your local laptop browser webcam directly to Google Colab's GPU via Colab's port proxy and control the 3D Physical AI Digital Twin in real time!

---

## 📂 Repository Architecture

```text
My_Physical_AI/
├── 05_nvidia_style_physical_ai_studio/       # NEW: Online OpenCV + 3D Digital Twin + PyTorch Policy
│   ├── app_online.py                         # Fully Online Browser Studio (PC & Google Colab)
│   ├── app_desktop.py                        # Native OpenCV Dual-Pane Desktop Cockpit
│   ├── vision_perception.py                  # Optical Flow Ego-Motion + Motion/Saliency Tracker
│   ├── physics_twin.py                       # Pure-Software 4-DoF Robot + 3D Rigid-Body Arena
│   ├── neural_policy.py                      # PyTorch Action-Chunking Policy (CUDA/CPU)
│   ├── templates/studio.html                 # NVIDIA-style dark cyber 3D Web Studio UI
│   └── README.md
├── colab/
│   └── Physical_AI_Colab_GPU.ipynb           # One-click Google Colab GPU Training & Online Studio
├── scripts/
│   └── check_env.py                          # Hardware, PyTorch CUDA, OpenCV & MuJoCo diagnostics
├── tests/
│   └── test_physical_ai_studio.py            # Automated pytest verification suite
├── DAILY_ROADMAP.md                          # 30-Day Physical AI Sprint Checklist
├── daily_practice/                           # Daily coding challenges & lab logs
├── 01_classical_control_and_dynamics/        # MuJoCo pendulum PD + gravity compensation & chaos
├── 02_robot_modeling_mjcf/                   # MJCF 2-DoF arm kinematics, Jacobian & Inertia
├── 03_deep_reinforcement_learning/           # Continuous-action PPO/SAC & Domain Randomization guides
├── 04_imitation_learning_and_vla/            # Action Chunking (ACT), Diffusion Policy & OpenVLA guides
├── requirements.txt                          # Local PC + Studio dependencies (NumPy 2.x compatible)
├── requirements-colab.txt                    # Google Colab GPU dependencies
└── README.md
```

---

## 🚀 Quickstart & Execution

### 1. Check PC / Colab AI & ML Compatibility
```bash
python scripts/check_env.py
```

### 2. Launch NVIDIA-Style Fully Online Physical AI Studio (Browser + OpenCV)
Move in front of your webcam (or move the camera) and watch the **3D Robot Arm, Physics Cubes, and Virtual Camera Perspective** move and react in real time with **zero physical robot hardware**:
```bash
python 05_nvidia_style_physical_ai_studio/app_online.py
```
Open `http://127.0.0.1:7860` in your browser and click **"Start Live Browser Webcam"** (or **"Use PC OpenCV Cam"**).

### 3. Launch Native Desktop OpenCV Cockpit
```bash
# Live webcam + 3D digital twin:
python 05_nvidia_style_physical_ai_studio/app_desktop.py

# Headless verification with virtual camera:
python 05_nvidia_style_physical_ai_studio/app_desktop.py --virtual --headless --frames 60
```

### 4. Run Classical MuJoCo Modules (Modules 01–02)
```bash
pip install mujoco gymnasium
python 01_classical_control_and_dynamics/01_inverted_pendulum_pd_gravcomp.py --headless
python 01_classical_control_and_dynamics/02_double_pendulum_chaos.py --headless
python 02_robot_modeling_mjcf/01_load_and_inspect_model.py
```

### 5. Run Automated Verification Tests
```bash
pytest -q
```

---

## 📐 Mathematical Foundations

### Manipulator Dynamics & Damped Least Squares IK
$$\mathbf{M}(\mathbf{q}) \ddot{\mathbf{q}} + \mathbf{C}(\mathbf{q}, \dot{\mathbf{q}})\dot{\mathbf{q}} + \mathbf{g}(\mathbf{q}) = \boldsymbol{\tau} + \mathbf{J}^T(\mathbf{q})\mathbf{F}_{\text{ext}}$$

$$\dot{\mathbf{q}}_{\text{cmd}} = \alpha \mathbf{J}^T \left(\mathbf{J}\mathbf{J}^T + \lambda^2 \mathbf{I}\right)^{-1} (\mathbf{x}_{\text{target}} - \mathbf{x}_{\text{ee}})$$

### Camera Ego-Motion Coupling
Sparse Lucas-Kanade Optical Flow tracks background feature correspondences $\{\mathbf{p}_i^{(t)} \to \mathbf{p}_i^{(t+1)}\}$ and fits an affine transform via RANSAC to extract live ego-motion $(\Delta x, \Delta y, \Delta s)$, simultaneously orbiting the 3D Digital Twin camera and injecting coupled inertial forces into free rigid bodies.
