"""
NVIDIA-Style Pure-Software 3D Physical AI Digital Twin Engine.

Models a 4-DoF articulated robotic arm + parallel gripper inside an interactive
3D rigid-body physics arena (gravity, ground restitution, Coulomb friction,
object grasping, and camera ego-motion coupling) with zero physical robot hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any

import cv2
import numpy as np

from .vision_perception import PerceptionState


@dataclass
class RigidBodyBox:
    """Dynamic 3D rigid body block in the simulated Omniverse-style workspace."""

    body_id: int
    name: str
    pos: list[float]
    vel: list[float]
    size: float
    color_bgr: tuple[int, int, int]
    color_hex: str
    mass: float = 0.6
    grasped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_id": self.body_id,
            "name": self.name,
            "pos": [round(float(v), 4) for v in self.pos],
            "vel": [round(float(v), 4) for v in self.vel],
            "size": self.size,
            "color_hex": self.color_hex,
            "mass": self.mass,
            "grasped": self.grasped,
        }


class PhysicalAITwin:
    """
    Closed-loop 3D articulated robot + physics simulation driven by OpenCV
    perception, camera ego-motion, or a PyTorch Neural Policy.
    """

    def __init__(self):
        # 4-DoF manipulator geometry (meters)
        self.base_z = 0.14
        self.l1 = 0.36
        self.l2 = 0.32
        self.l3 = 0.16
        self.joint_limits = np.array(
            [
                [-2.6, 2.6],    # Base Yaw
                [-0.35, 1.85],  # Shoulder Pitch
                [-2.2, 1.8],    # Elbow Pitch
                [-1.8, 1.8],    # Wrist Pitch
            ],
            dtype=np.float64,
        )

        # Joint state
        self.q = np.array([0.0, 0.72, -0.95, -0.35], dtype=np.float64)
        self.qd = np.zeros(4, dtype=np.float64)
        self.torques = np.zeros(4, dtype=np.float64)
        self.gripper = 1.0  # 1.0 = open, 0.0 = closed
        self.target_xyz = np.array([0.36, 0.0, 0.34], dtype=np.float64)
        self.manipulability = 0.0

        # Virtual 3D camera viewpoint (dynamically coupled to user camera ego-motion)
        self.cam_yaw = 0.55
        self.cam_pitch = 0.42
        self.cam_zoom = 1.0
        self.sync_camera_view = True
        self.ego_force_coupling = True

        # Simulation state
        self.sim_time = 0.0
        self.mode = "TELEOP"  # TELEOP | AUTONOMOUS | FREE_PHYSICS
        self.held_box_id: int | None = None
        self.boxes: list[RigidBodyBox] = []
        self.ee_trail: list[list[float]] = []
        self.reset_arena()

    def reset_arena(self) -> None:
        self.q = np.array([0.0, 0.72, -0.95, -0.35], dtype=np.float64)
        self.qd = np.zeros(4, dtype=np.float64)
        self.torques = np.zeros(4, dtype=np.float64)
        self.gripper = 1.0
        self.held_box_id = None
        self.target_xyz = np.array([0.36, 0.0, 0.34], dtype=np.float64)
        self.ee_trail.clear()
        self.boxes = [
            RigidBodyBox(0, "Payload-Alpha", [0.34, -0.18, 0.04], [0.0, 0.0, 0.0], 0.08, (60, 220, 118), "#76ff03"),
            RigidBodyBox(1, "Payload-Beta", [0.38, 0.18, 0.04], [0.0, 0.0, 0.0], 0.08, (255, 195, 45), "#2dc3ff"),
            RigidBodyBox(2, "Payload-Gamma", [0.22, 0.04, 0.04], [0.0, 0.0, 0.0], 0.075, (90, 120, 255), "#ff785a"),
        ]

    def spawn_box(self) -> RigidBodyBox:
        rng = np.random.default_rng(int(self.sim_time * 1000) % 100000 + len(self.boxes))
        idx = len(self.boxes)
        palette = [
            ((118, 255, 80), "#50ff76"),
            ((255, 210, 50), "#32d2ff"),
            ((80, 140, 255), "#ff8c50"),
            ((230, 110, 255), "#ff6ee6"),
        ]
        bgr, hx = palette[idx % len(palette)]
        box = RigidBodyBox(
            body_id=idx,
            name=f"Payload-{idx + 1}",
            pos=[
                float(rng.uniform(0.18, 0.48)),
                float(rng.uniform(-0.28, 0.28)),
                0.35,
            ],
            vel=[float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.15, 0.15)), 0.0],
            size=0.075,
            color_bgr=bgr,
            color_hex=hx,
        )
        self.boxes.append(box)
        return box

    def forward_kinematics(self, q: np.ndarray | None = None) -> list[np.ndarray]:
        """Return 3D positions [base_origin, shoulder, elbow, wrist, end_effector]."""
        if q is None:
            q = self.q
        yaw, th1, th2, th3 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        c0, s0 = math.cos(yaw), math.sin(yaw)

        p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        p1 = np.array([0.0, 0.0, self.base_z], dtype=np.float64)

        a1 = th1
        r1 = self.l1 * math.cos(a1)
        z1 = self.base_z + self.l1 * math.sin(a1)
        p2 = np.array([r1 * c0, r1 * s0, z1], dtype=np.float64)

        a2 = th1 + th2
        r2 = r1 + self.l2 * math.cos(a2)
        z2 = z1 + self.l2 * math.sin(a2)
        p3 = np.array([r2 * c0, r2 * s0, z2], dtype=np.float64)

        a3 = a2 + th3
        r3 = r2 + self.l3 * math.cos(a3)
        z3 = z2 + self.l3 * math.sin(a3)
        p4 = np.array([r3 * c0, r3 * s0, z3], dtype=np.float64)
        return [p0, p1, p2, p3, p4]

    def compute_jacobian(self, q: np.ndarray | None = None) -> np.ndarray:
        """Compute 3x4 translational Jacobian J = d(x_ee)/dq."""
        if q is None:
            q = self.q
        eps = 1e-5
        J = np.zeros((3, 4), dtype=np.float64)
        for i in range(4):
            qp = q.copy()
            qm = q.copy()
            qp[i] += eps
            qm[i] -= eps
            J[:, i] = (self.forward_kinematics(qp)[-1] - self.forward_kinematics(qm)[-1]) / (2.0 * eps)
        return J

    def solve_ik_step(self, target_xyz: np.ndarray, dt: float, rate: float = 8.5) -> np.ndarray:
        """Damped Least Squares (DLS) Inverse Kinematics step with joint limits."""
        ee = self.forward_kinematics(self.q)[-1]
        err = target_xyz - ee
        J = self.compute_jacobian(self.q)
        lam2 = 0.015
        jjt = J @ J.T
        self.manipulability = float(np.sqrt(max(0.0, np.linalg.det(jjt))))
        J_dls = J.T @ np.linalg.inv(jjt + lam2 * np.eye(3))
        q_dot_cmd = np.clip(rate * (J_dls @ err), -3.5, 3.5)

        q_next = self.q + q_dot_cmd * dt
        q_next = np.clip(q_next, self.joint_limits[:, 0], self.joint_limits[:, 1])
        return q_next

    def get_observation_vector(self) -> np.ndarray:
        """14D state vector for Neural Policy recording & autonomous inference."""
        ee = self.forward_kinematics(self.q)[-1]
        return np.concatenate(
            [
                self.q,
                self.qd,
                ee,
                self.target_xyz,
            ]
        ).astype(np.float32)

    def step(
        self,
        perception: PerceptionState,
        dt: float = 1.0 / 30.0,
        policy_action: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Advance robot kinematics/dynamics, camera coupling, and rigid-body arena."""
        dt = float(np.clip(dt, 1e-3, 0.08))
        self.sim_time += dt

        # 1. Camera Ego-Motion -> Virtual World Viewpoint Sync
        edx, edy, escale = perception.ego_motion
        if self.sync_camera_view:
            self.cam_yaw = float(np.clip(self.cam_yaw + edx * 0.045, -1.6, 2.4))
            self.cam_pitch = float(np.clip(self.cam_pitch + edy * 0.035, 0.12, 1.25))
            self.cam_zoom = float(np.clip(self.cam_zoom + escale * 0.025, 0.65, 1.55))

        # 2. Determine Desired Target / Action
        if self.mode == "AUTONOMOUS" and policy_action is not None:
            q_des = np.clip(
                np.asarray(policy_action[:4], dtype=np.float64),
                self.joint_limits[:, 0],
                self.joint_limits[:, 1],
            )
            grip_des = float(np.clip(policy_action[4] if len(policy_action) > 4 else 1.0, 0.0, 1.0))
            self.target_xyz = self.forward_kinematics(q_des)[-1]
        elif self.mode == "FREE_PHYSICS":
            # Robot tracks a gentle breathing figure-8 while physics responds to camera motion
            self.target_xyz = np.array(
                [
                    0.35 + 0.10 * math.cos(1.2 * self.sim_time),
                    0.18 * math.sin(1.6 * self.sim_time),
                    0.26 + 0.08 * math.sin(2.0 * self.sim_time),
                ],
                dtype=np.float64,
            )
            q_des = self.solve_ik_step(self.target_xyz, dt)
            grip_des = 1.0
        else:
            # TELEOP: Camera perception drives 3D workspace target directly
            nx, ny, nz = perception.target_norm
            self.target_xyz = np.array(
                [
                    float(np.clip(0.36 + (nz - 0.5) * 0.36, 0.14, 0.64)),
                    float(np.clip(nx * 0.42, -0.45, 0.45)),
                    float(np.clip(0.28 + ny * 0.26, 0.04, 0.68)),
                ],
                dtype=np.float64,
            )
            q_des = self.solve_ik_step(self.target_xyz, dt)
            grip_des = 0.0 if perception.grasp_active else 1.0

        # 3. PD + Gravity Compensation Joint Dynamics
        kp = np.array([120.0, 160.0, 130.0, 90.0])
        kd = np.array([14.0, 18.0, 14.0, 10.0])
        g_comp = np.array(
            [
                0.0,
                9.81 * 1.2 * math.cos(self.q[1]),
                9.81 * 0.7 * math.cos(self.q[1] + self.q[2]),
                9.81 * 0.25 * math.cos(self.q[1] + self.q[2] + self.q[3]),
            ]
        )
        self.torques = kp * (q_des - self.q) - kd * self.qd + g_comp
        inertia = np.array([1.2, 1.5, 1.0, 0.6])
        qdd = (self.torques - g_comp - 0.8 * self.qd) / inertia
        self.qd = np.clip(self.qd + qdd * dt, -5.0, 5.0)
        self.q = np.clip(self.q + self.qd * dt, self.joint_limits[:, 0], self.joint_limits[:, 1])
        self.gripper += (grip_des - self.gripper) * min(1.0, 10.0 * dt)

        joints = self.forward_kinematics(self.q)
        ee_pos = joints[-1]
        self.ee_trail.append([round(float(v), 4) for v in ee_pos])
        if len(self.ee_trail) > 40:
            self.ee_trail.pop(0)

        # 4. Rigid-Body Arena Physics + Grasp Contact
        self._step_boxes(ee_pos, perception, dt)

        return self.get_state_dict(joints)

    def _step_boxes(self, ee_pos: np.ndarray, perception: PerceptionState, dt: float) -> None:
        edx, edy, _ = perception.ego_motion
        want_grasp = self.gripper < 0.45

        # Release if gripper opened
        if not want_grasp and self.held_box_id is not None:
            for b in self.boxes:
                if b.body_id == self.held_box_id:
                    b.grasped = False
            self.held_box_id = None

        # Acquire nearest box within magnetic/kinematic capture radius
        if want_grasp and self.held_box_id is None:
            best_b = None
            best_d = 0.13
            for b in self.boxes:
                d = float(np.linalg.norm(np.array(b.pos) - ee_pos))
                if d < best_d:
                    best_d = d
                    best_b = b
            if best_b is not None:
                best_b.grasped = True
                self.held_box_id = best_b.body_id

        for b in self.boxes:
            if b.grasped:
                prev_pos = np.array(b.pos, dtype=np.float64)
                b.pos = [float(ee_pos[0]), float(ee_pos[1]), float(max(b.size * 0.5, ee_pos[2]))]
                b.vel = ((np.array(b.pos) - prev_pos) / dt).tolist()
                continue

            # Gravity + Camera Ego-Motion Inertial Force Field
            ax = 0.0
            ay = 0.0
            if self.ego_force_coupling:
                ax += float(edx) * 1.65
                ay += float(-edy) * 1.65

            b.vel[0] += ax * dt
            b.vel[1] += ay * dt
            b.vel[2] += -9.81 * dt

            # End-effector physical push collision
            p = np.array(b.pos, dtype=np.float64)
            diff = p - ee_pos
            dist = float(np.linalg.norm(diff))
            min_dist = b.size * 0.65 + 0.035
            if 1e-5 < dist < min_dist:
                n = diff / dist
                p = ee_pos + n * min_dist
                b.vel[0] += float(n[0]) * 1.1
                b.vel[1] += float(n[1]) * 1.1
                b.vel[2] += float(max(0.0, n[2])) * 0.8

            p[0] += b.vel[0] * dt
            p[1] += b.vel[1] * dt
            p[2] += b.vel[2] * dt

            half = b.size * 0.5
            # Floor contact + restitution + Coulomb friction
            if p[2] < half:
                p[2] = half
                if b.vel[2] < 0:
                    b.vel[2] = -0.35 * b.vel[2] if abs(b.vel[2]) > 0.25 else 0.0
                b.vel[0] *= max(0.0, 1.0 - 6.0 * dt)
                b.vel[1] *= max(0.0, 1.0 - 6.0 * dt)

            # Arena bounds [-0.15, 0.72] x [-0.52, 0.52]
            if p[0] < -0.15 + half:
                p[0] = -0.15 + half
                b.vel[0] *= -0.5
            elif p[0] > 0.72 - half:
                p[0] = 0.72 - half
                b.vel[0] *= -0.5

            if p[1] < -0.52 + half:
                p[1] = -0.52 + half
                b.vel[1] *= -0.5
            elif p[1] > 0.52 - half:
                p[1] = 0.52 - half
                b.vel[1] *= -0.5

            b.pos = [float(p[0]), float(p[1]), float(p[2])]

    def get_state_dict(self, joints: list[np.ndarray] | None = None) -> dict[str, Any]:
        if joints is None:
            joints = self.forward_kinematics(self.q)
        ee = joints[-1]
        kin_energy = float(0.5 * np.sum(self.qd**2))
        pot_energy = float(sum(b.mass * 9.81 * b.pos[2] for b in self.boxes))
        return {
            "sim_time": round(self.sim_time, 3),
            "mode": self.mode,
            "q": [round(float(v), 4) for v in self.q],
            "qd": [round(float(v), 4) for v in self.qd],
            "torques": [round(float(v), 3) for v in self.torques],
            "gripper": round(float(self.gripper), 3),
            "ee_pos": [round(float(v), 4) for v in ee],
            "target_xyz": [round(float(v), 4) for v in self.target_xyz],
            "ik_error_mm": round(float(np.linalg.norm(self.target_xyz - ee) * 1000.0), 2),
            "manipulability": round(self.manipulability, 4),
            "energy_total": round(kin_energy + pot_energy, 3),
            "joints_xyz": [[round(float(c), 4) for c in pt] for pt in joints],
            "ee_trail": self.ee_trail[-24:],
            "camera_view": {
                "yaw": round(self.cam_yaw, 4),
                "pitch": round(self.cam_pitch, 4),
                "zoom": round(self.cam_zoom, 4),
                "sync_enabled": self.sync_camera_view,
                "ego_force_enabled": self.ego_force_coupling,
            },
            "boxes": [b.to_dict() for b in self.boxes],
            "held_box_id": self.held_box_id,
        }

    def _project_3d(self, pt: np.ndarray, width: int, height: int) -> tuple[int, int, float]:
        """Project world (x, y, z) to 2D canvas coordinates using current virtual camera."""
        # Center around workspace (0.25, 0.0, 0.22)
        p = np.asarray(pt, dtype=np.float64) - np.array([0.22, 0.0, 0.20])
        cy, sy = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
        cp, sp = math.cos(self.cam_pitch), math.sin(self.cam_pitch)

        # Rotate around Z (yaw)
        x1 = cy * p[0] - sy * p[1]
        y1 = sy * p[0] + cy * p[1]
        z1 = p[2]

        # Tilt (pitch)
        y2 = cp * y1 - sp * z1
        z2 = sp * y1 + cp * z1

        focal = 520.0 * self.cam_zoom
        dist = 1.65 - y2
        if dist < 0.25:
            dist = 0.25
        u = int(width * 0.5 + focal * (x1 / dist))
        v = int(height * 0.55 - focal * (z2 / dist))
        return u, v, dist

    def render_3d_scene(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Render an NVIDIA Omniverse-inspired 3D wireframe + shaded viewport in OpenCV."""
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:] = (12, 16, 22)

        # Ground floor grid
        grid_vals = np.linspace(-0.4, 0.8, 13)
        for gx in grid_vals:
            p0 = self._project_3d(np.array([gx, -0.55, 0.0]), width, height)
            p1 = self._project_3d(np.array([gx, 0.55, 0.0]), width, height)
            cv2.line(canvas, p0[:2], p1[:2], (30, 42, 52), 1, cv2.LINE_AA)
        for gy in np.linspace(-0.55, 0.55, 12):
            p0 = self._project_3d(np.array([-0.4, gy, 0.0]), width, height)
            p1 = self._project_3d(np.array([0.8, gy, 0.0]), width, height)
            cv2.line(canvas, p0[:2], p1[:2], (30, 42, 52), 1, cv2.LINE_AA)

        # Draw world axes at origin
        orig = self._project_3d(np.array([0.0, 0.0, 0.0]), width, height)[:2]
        for axis_vec, col in [
            (np.array([0.16, 0.0, 0.0]), (60, 60, 240)),
            (np.array([0.0, 0.16, 0.0]), (90, 240, 90)),
            (np.array([0.0, 0.0, 0.16]), (240, 150, 50)),
        ]:
            ap = self._project_3d(axis_vec, width, height)[:2]
            cv2.line(canvas, orig, ap, col, 2, cv2.LINE_AA)

        # Draw 3D boxes sorted back-to-front
        box_depths = []
        for b in self.boxes:
            _, _, depth = self._project_3d(np.array(b.pos), width, height)
            box_depths.append((depth, b))
        for _, b in sorted(box_depths, key=lambda item: -item[0]):
            self._draw_3d_box(canvas, b, width, height)

        # Draw EE trail
        if len(self.ee_trail) > 1:
            trail_pts = [self._project_3d(np.array(pt), width, height)[:2] for pt in self.ee_trail]
            for i in range(1, len(trail_pts)):
                cv2.line(canvas, trail_pts[i - 1], trail_pts[i], (120, 255, 180), 1, cv2.LINE_AA)

        # Target hologram sphere
        tu, tv, _ = self._project_3d(self.target_xyz, width, height)
        cv2.circle(canvas, (tu, tv), 11, (60, 220, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, (tu, tv), 4, (140, 255, 255), -1, cv2.LINE_AA)

        # Robot links
        joints = self.forward_kinematics(self.q)
        proj = [self._project_3d(j, width, height)[:2] for j in joints]
        link_colors = [(95, 105, 120), (60, 210, 120), (245, 185, 50), (118, 255, 118)]
        widths = [12, 9, 7, 5]
        for i in range(4):
            cv2.line(canvas, proj[i], proj[i + 1], link_colors[i], widths[i], cv2.LINE_AA)
            cv2.circle(canvas, proj[i], widths[i] // 2 + 2, (220, 235, 245), -1, cv2.LINE_AA)

        # Gripper jaws indicator at end-effector
        ee_u, ee_v = proj[-1]
        jaw_spread = int(4 + 10 * self.gripper)
        cv2.line(canvas, (ee_u - jaw_spread, ee_v - 6), (ee_u - jaw_spread, ee_v + 6), (118, 255, 118), 3)
        cv2.line(canvas, (ee_u + jaw_spread, ee_v - 6), (ee_u + jaw_spread, ee_v + 6), (118, 255, 118), 3)

        # Digital Twin HUD Header
        ee = joints[-1]
        err_mm = np.linalg.norm(self.target_xyz - ee) * 1000.0
        cv2.putText(
            canvas,
            f"OMNIVERSE TWIN | MODE:{self.mode} | IK_ERR:{err_mm:.1f}mm | CAM_YAW:{math.degrees(self.cam_yaw):+.0f}d",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (118, 255, 118),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"EE:({ee[0]:.2f},{ee[1]:.2f},{ee[2]:.2f}) | TAU:[{self.torques[0]:+.1f},{self.torques[1]:+.1f},{self.torques[2]:+.1f}]Nm",
            (10, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 215, 70),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _draw_3d_box(self, canvas: np.ndarray, box: RigidBodyBox, width: int, height: int) -> None:
        h = box.size * 0.5
        cx, cy, cz = box.pos
        corners = np.array(
            [
                [cx - h, cy - h, cz - h],
                [cx + h, cy - h, cz - h],
                [cx + h, cy + h, cz - h],
                [cx - h, cy + h, cz - h],
                [cx - h, cy - h, cz + h],
                [cx + h, cy - h, cz + h],
                [cx + h, cy + h, cz + h],
                [cx - h, cy + h, cz + h],
            ],
            dtype=np.float64,
        )
        pts = [self._project_3d(c, width, height)[:2] for c in corners]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        # Top face translucent fill
        top_poly = np.array([pts[4], pts[5], pts[6], pts[7]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, top_poly, tuple(int(c * 0.45) for c in box.color_bgr))
        edge_col = (255, 255, 255) if box.grasped else box.color_bgr
        for a, b in edges:
            cv2.line(canvas, pts[a], pts[b], edge_col, 2 if box.grasped else 1, cv2.LINE_AA)
