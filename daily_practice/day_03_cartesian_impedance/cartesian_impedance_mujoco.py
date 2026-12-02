"""
Day 03: Operational-Space / Cartesian Task-Space Impedance Control in MuJoCo
Author: Arunjyoti Sarma (IIT BHU)

Implements Khatib's Operational-Space Formulation on a kinematically redundant
3-DoF planar manipulator in MuJoCo:
  - Live Mass Matrix M(q) via mj_fullM + Coriolis/Gravity bias qfrc_bias
  - Operational-space inertia: Lambda(q) = (J M^-1 J^T + reg*I)^-1
  - Dynamically consistent generalized inverse: J_bar = M^-1 J^T Lambda
  - Nullspace posture projection: N^T = I - J^T J_bar^T (zero task interference)
  - 3 Physical Benchmarks:
      1. Free-space trajectory tracking + nullspace decoupling check
      2. Unexpected rigid wall contact compliance (Compliant vs High-Stiffness)
      3. External Cartesian force impulse recovery
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np


ARM_IMPEDANCE_XML = """
<mujoco model="redundant_3dof_impedance">
  <compiler angle="radian" coordinate="local"/>
  <option gravity="0 0 -9.81" timestep="0.002" integrator="RK4"/>

  <default>
    <joint damping="0.15" armature="0.015"/>
    <geom friction="0.6 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </default>

  <worldbody>
    <light diffuse=".8 .8 .8" pos="0 0 4" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.9 0.9 0.9 1"/>

    <!-- Rigid Contact Wall (enabled dynamically during contact compliance test) -->
    <body name="wall" pos="0.62 0 0.60">
      <geom name="wall_geom" type="box" size="0.02 0.25 0.35" rgba="0.85 0.25 0.25 0.85"
            contype="{wall_con}" conaffinity="{wall_con}"/>
    </body>

    <!-- Redundant 3-DoF Planar Arm (L1=0.40, L2=0.35, L3=0.25 -> max reach 1.00m) -->
    <body name="base" pos="0 0 0.40">
      <geom type="cylinder" size="0.06 0.20" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0"/>
      <body name="link1" pos="0 0 0.20">
        <joint name="j1" type="hinge" axis="0 1 0" range="-2.9 2.9"/>
        <geom type="capsule" fromto="0 0 0 0.40 0 0" size="0.028" mass="1.4" contype="0" conaffinity="0"/>
        <body name="link2" pos="0.40 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.9 2.9"/>
          <geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.024" mass="1.0" contype="0" conaffinity="0"/>
          <body name="link3" pos="0.35 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.9 2.9"/>
            <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.020" mass="0.6" contype="0" conaffinity="0"/>
            <geom name="ee_tip" type="sphere" pos="0.25 0 0" size="0.025" mass="0.1"
                  rgba="0.1 0.85 0.3 1" contype="1" conaffinity="1"/>
            <site name="ee_site" pos="0.25 0 0" size="0.015"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="m1" joint="j1" gear="1" ctrllimited="true" ctrlrange="-60 60"/>
    <motor name="m2" joint="j2" gear="1" ctrllimited="true" ctrlrange="-45 45"/>
    <motor name="m3" joint="j3" gear="1" ctrllimited="true" ctrlrange="-30 30"/>
  </actuator>
</mujoco>
"""


@dataclass
class ImpedanceConfig:
    kp_xz: Tuple[float, float] = (300.0, 300.0)
    damping_ratio: float = 1.0
    k_null: float = 8.0
    d_null: float = 1.5
    reg_lambda: float = 1e-3
    q_rest: Tuple[float, float, float] = (-0.55, 1.05, -0.50)


def compute_operational_space_torque(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_site_id: int,
    x_des: np.ndarray,
    xd_des: np.ndarray,
    xdd_des: np.ndarray,
    cfg: ImpedanceConfig,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute Khatib operational-space impedance + nullspace posture torque."""
    nv = model.nv

    # 1. End-effector position in X-Z plane
    x_cur = data.site_xpos[ee_site_id][[0, 2]].copy()

    # 2. 2x3 Planar Translational Jacobian J
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, ee_site_id)
    J = jacp[[0, 2], :]  # (2, 3)

    v_cur = J @ data.qvel

    # 3. Full symmetric joint-space mass matrix M(q)
    M = np.zeros((nv, nv))
    mujoco.mj_fullM(model, data, M)
    M_inv = np.linalg.inv(M + 1e-6 * np.eye(nv))

    # 4. Operational-space inertia Lambda = (J M^-1 J^T + reg I)^-1
    J_Minv_JT = J @ M_inv @ J.T
    Lambda = np.linalg.inv(J_Minv_JT + (cfg.reg_lambda ** 2) * np.eye(2))

    # 5. Critically damped diagonal / modal damping D_task based on apparent mass
    Kp = np.diag(cfg.kp_xz)
    # Match damping to apparent operational inertia diagonal for zeta-critical damping
    lam_diag = np.maximum(np.diag(Lambda), 0.05)
    kd_vals = 2.0 * cfg.damping_ratio * np.sqrt(np.array(cfg.kp_xz) * lam_diag)
    Dd = np.diag(kd_vals)

    # 6. Task-space wrench F_task
    pos_err = x_des - x_cur
    vel_err = xd_des - v_cur
    F_task = Kp @ pos_err + Dd @ vel_err + Lambda @ xdd_des

    # 7. Dynamically consistent generalized inverse & nullspace projector
    J_bar = M_inv @ J.T @ Lambda  # (3, 2)
    N_T = np.eye(nv) - J.T @ J_bar.T

    q_rest = np.array(cfg.q_rest, dtype=np.float64)
    tau_null = cfg.k_null * (q_rest - data.qpos) - cfg.d_null * data.qvel

    # Nullspace task-acceleration leakage check: J M^-1 N^T tau_null should be ~0
    null_leak = float(np.linalg.norm(J @ M_inv @ (N_T @ tau_null)))

    # 8. Total torque = J^T F_task + N^T tau_null + Coriolis/gravity bias
    tau = J.T @ F_task + (N_T @ tau_null) + data.qfrc_bias

    info = {
        "x": float(x_cur[0]),
        "z": float(x_cur[1]),
        "err_mm": float(np.linalg.norm(pos_err) * 1000.0),
        "null_leak": null_leak,
        "f_task_norm": float(np.linalg.norm(F_task)),
    }
    return tau, info


def run_free_space_tracking(duration: float = 4.0) -> Dict[str, np.ndarray | float]:
    """Benchmark 1: Figure-8 Cartesian tracking + nullspace decoupling."""
    model = mujoco.MjModel.from_xml_string(ARM_IMPEDANCE_XML.format(wall_con=0))
    data = mujoco.MjData(model)
    data.qpos[:] = np.array([-0.55, 1.05, -0.50])
    mujoco.mj_forward(model, data)

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    cfg = ImpedanceConfig(kp_xz=(450.0, 450.0), damping_ratio=1.0)

    x0 = data.site_xpos[ee_site_id][[0, 2]].copy()
    steps = int(duration / model.opt.timestep)
    t_arr = np.zeros(steps)
    err_arr = np.zeros(steps)
    leak_arr = np.zeros(steps)

    amp_x, amp_z = 0.08, 0.06
    w = 2.0 * np.pi * 0.5  # 0.5 Hz

    for k in range(steps):
        t = k * model.opt.timestep
        # Smooth ramp envelope over first 0.5s
        ramp = min(1.0, t / 0.5)
        xd = x0 + ramp * np.array([amp_x * np.sin(w * t), amp_z * np.sin(2.0 * w * t)])
        xdd_t = ramp * np.array([amp_x * w * np.cos(w * t), amp_z * 2.0 * w * np.cos(2.0 * w * t)])
        xddd_t = ramp * np.array([-amp_x * (w ** 2) * np.sin(w * t), -amp_z * ((2.0 * w) ** 2) * np.sin(2.0 * w * t)])

        tau, info = compute_operational_space_torque(model, data, ee_site_id, xd, xdd_t, xddd_t, cfg)
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)

        t_arr[k] = t
        err_arr[k] = info["err_mm"]
        leak_arr[k] = info["null_leak"]

    steady_mask = t_arr >= 0.8
    return {
        "t": t_arr,
        "err_mm": err_arr,
        "rms_steady_mm": float(np.sqrt(np.mean(err_arr[steady_mask] ** 2))),
        "max_null_leak": float(np.max(leak_arr)),
    }


def run_wall_contact_benchmark(kp_val: float, duration: float = 3.0) -> Dict[str, np.ndarray | float]:
    """Benchmark 2: Push into an unexpected rigid wall at x=0.60m (target x_d=0.72m)."""
    model = mujoco.MjModel.from_xml_string(ARM_IMPEDANCE_XML.format(wall_con=1))
    data = mujoco.MjData(model)
    # Start cleanly in front of the wall (x ~ 0.489m, z ~ 0.737m)
    data.qpos[:] = np.array([-1.55, 2.40, -0.85])
    mujoco.mj_forward(model, data)

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    wall_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wall_geom")
    tip_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ee_tip")
    cfg = ImpedanceConfig(
        kp_xz=(kp_val, kp_val),
        damping_ratio=1.05,
        q_rest=(-1.20, 1.85, -0.65),
    )

    x_start = data.site_xpos[ee_site_id][[0, 2]].copy()
    x_goal = np.array([0.72, x_start[1]])  # 12 cm beyond the wall surface at x=0.60!

    steps = int(duration / model.opt.timestep)
    t_arr = np.zeros(steps)
    x_arr = np.zeros(steps)
    force_arr = np.zeros(steps)

    for k in range(steps):
        t = k * model.opt.timestep
        # Minimum-jerk 1.0s approach into the wall, hold for 2.0s
        s = min(1.0, t / 1.0)
        mj = 10 * (s ** 3) - 15 * (s ** 4) + 6 * (s ** 5)
        xd = x_start + mj * (x_goal - x_start)

        tau, info = compute_operational_space_torque(
            model, data, ee_site_id, xd, np.zeros(2), np.zeros(2), cfg
        )
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)

        # Measure real MuJoCo contact normal force between ee_tip and wall_geom
        f_contact = 0.0
        for ci in range(data.ncon):
            con = data.contact[ci]
            if {con.geom1, con.geom2} == {tip_geom_id, wall_geom_id}:
                c_wrench = np.zeros(6)
                mujoco.mj_contactForce(model, data, ci, c_wrench)
                f_contact += float(np.linalg.norm(c_wrench[:3]))

        t_arr[k] = t
        x_arr[k] = info["x"]
        force_arr[k] = f_contact

    return {
        "t": t_arr,
        "x": x_arr,
        "force_N": force_arr,
        "peak_force_N": float(np.max(force_arr)),
        "steady_force_N": float(np.mean(force_arr[-250:])),
    }


def run_impulse_recovery(duration: float = 2.5) -> Dict[str, np.ndarray | float]:
    """Benchmark 3: 15 N external Cartesian wrench impulse rejection."""
    model = mujoco.MjModel.from_xml_string(ARM_IMPEDANCE_XML.format(wall_con=0))
    data = mujoco.MjData(model)
    data.qpos[:] = np.array([-0.55, 1.05, -0.50])
    mujoco.mj_forward(model, data)

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    link3_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link3")
    cfg = ImpedanceConfig(kp_xz=(350.0, 350.0), damping_ratio=1.0)
    x_hold = data.site_xpos[ee_site_id][[0, 2]].copy()

    steps = int(duration / model.opt.timestep)
    t_arr = np.zeros(steps)
    err_arr = np.zeros(steps)

    for k in range(steps):
        t = k * model.opt.timestep
        data.xfrc_applied[:] = 0.0
        if 0.40 <= t <= 0.52:
            # 15 N sudden downward disturbance
            data.xfrc_applied[link3_id, 2] = -15.0

        tau, info = compute_operational_space_torque(
            model, data, ee_site_id, x_hold, np.zeros(2), np.zeros(2), cfg
        )
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        t_arr[k] = t
        err_arr[k] = info["err_mm"]

    return {
        "t": t_arr,
        "err_mm": err_arr,
        "peak_deflection_mm": float(np.max(err_arr)),
        "final_err_mm": float(np.mean(err_arr[-100:])),
    }


def save_benchmark_plot(
    track_res: Dict, compliant_res: Dict, stiff_res: Dict, impulse_res: Dict, out_path: Path
) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)

    # Panel 1: Free-space tracking error
    axes[0].plot(track_res["t"], track_res["err_mm"], color="#00e5ff", lw=1.6)
    axes[0].set_title(f"1. Free-Space Figure-8\nSteady RMS: {track_res['rms_steady_mm']:.2f} mm")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Cartesian Error (mm)")
    axes[0].grid(alpha=0.25)

    # Panel 2: Rigid wall contact force (Compliant vs Stiff)
    axes[1].plot(stiff_res["t"], stiff_res["force_N"], color="#ff5252", lw=1.5, label=f"Stiff Kp=4000 (Peak {stiff_res['peak_force_N']:.1f} N)")
    axes[1].plot(compliant_res["t"], compliant_res["force_N"], color="#69f0ae", lw=1.8, label=f"Compliant Kp=250 (Peak {compliant_res['peak_force_N']:.1f} N)")
    axes[1].set_title("2. Unexpected Rigid Wall Contact\nForce Regulation (x_wall = 0.60 m)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Contact Normal Force (N)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: External 15N impulse rejection
    axes[2].plot(impulse_res["t"], impulse_res["err_mm"], color="#ffd740", lw=1.6)
    axes[2].axvspan(0.40, 0.52, color="#ff5252", alpha=0.2, label="15 N Impulse")
    axes[2].set_title(f"3. 15 N External Impulse Rejection\nFinal Err: {impulse_res['final_err_mm']:.2f} mm")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("End-Effector Deflection (mm)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 03 Cartesian Impedance Control Benchmark")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving PNG figure")
    args = parser.parse_args()

    track_res = run_free_space_tracking()
    compliant_res = run_wall_contact_benchmark(kp_val=250.0)
    stiff_res = run_wall_contact_benchmark(kp_val=4000.0)
    impulse_res = run_impulse_recovery()

    print("=== Day 03: Operational-Space Cartesian Impedance Control (MuJoCo) ===")
    print(f"1. Free-Space Figure-8 Steady RMS Error : {track_res['rms_steady_mm']:.3f} mm")
    print(f"   Max Nullspace Task-Leakage Residual  : {track_res['max_null_leak']:.3e}")
    print(f"2. Rigid Wall Contact (Compliant Kp=250): Peak={compliant_res['peak_force_N']:.2f} N | Steady={compliant_res['steady_force_N']:.2f} N")
    print(f"   Rigid Wall Contact (Stiff Kp=4000)   : Peak={stiff_res['peak_force_N']:.2f} N | Steady={stiff_res['steady_force_N']:.2f} N")
    print(f"3. 15 N Impulse Recovery                : Peak={impulse_res['peak_deflection_mm']:.2f} mm -> Final={impulse_res['final_err_mm']:.3f} mm")

    if not args.no_plot:
        out_png = Path(__file__).resolve().parent / "impedance_benchmark.png"
        save_benchmark_plot(track_res, compliant_res, stiff_res, impulse_res, out_png)
        print(f"Saved plot: {out_png}")


if __name__ == "__main__":
    main()
