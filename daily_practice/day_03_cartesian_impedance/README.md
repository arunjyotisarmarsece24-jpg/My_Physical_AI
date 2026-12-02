# Day 03 — Operational-Space / Cartesian Task-Space Impedance Control

- **Date:** 2026-12-02
- **Physics Engine:** MuJoCo (`RK4` @ 500 Hz)
- **Robot:** Redundant 3-DoF Planar Manipulator ($L_1=0.40\text{ m}, L_2=0.35\text{ m}, L_3=0.25\text{ m}$)

## Mathematical Control Law

Using Khatib's Operational-Space Formulation:

$$\mathbf{\Lambda}(\mathbf{q}) = \left(\mathbf{J}(\mathbf{q})\mathbf{M}(\mathbf{q})^{-1}\mathbf{J}(\mathbf{q})^T + \lambda^2 \mathbf{I}\right)^{-1}$$

$$\bar{\mathbf{J}} = \mathbf{M}^{-1}\mathbf{J}^T\mathbf{\Lambda}, \qquad \mathbf{N}^T = \mathbf{I} - \mathbf{J}^T \bar{\mathbf{J}}^T$$

$$\boldsymbol{\tau} = \mathbf{J}^T \left(\mathbf{K}_p (\mathbf{x}_d - \mathbf{x}) + \mathbf{D}_d (\dot{\mathbf{x}}_d - \dot{\mathbf{x}}) + \mathbf{\Lambda}\ddot{\mathbf{x}}_d\right) + \mathbf{N}^T \boldsymbol{\tau}_{\text{null}} + \mathbf{h}(\mathbf{q}, \dot{\mathbf{q}})$$

## Brutal Physical Benchmarks

1. **Free-Space Figure-8 Tracking + Nullspace Orthogonality:** Verifies sub-centimeter operational tracking and proves nullspace posture torques produce zero task-space acceleration leakage ($\|\mathbf{J}\mathbf{M}^{-1}\mathbf{N}^T\boldsymbol{\tau}_{\text{null}}\| \approx 0$).
2. **Unexpected Rigid Wall Contact Compliance:** Commands a trajectory 12 cm *behind* a physical MuJoCo wall (`x = 0.60 m`) and compares compliant impedance ($K_p = 250\text{ N/m}$) vs stiff position-like gains ($K_p = 4000\text{ N/m}$).
3. **15 N External Wrench Impulse Recovery:** Injects an external Cartesian force disturbance and verifies critically-damped recovery.

## Run

```bash
python daily_practice/day_03_cartesian_impedance/cartesian_impedance_mujoco.py
pytest -v tests/test_day03_impedance.py
```
