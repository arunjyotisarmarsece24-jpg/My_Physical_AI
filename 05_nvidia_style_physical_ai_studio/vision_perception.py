"""
Real-Time OpenCV Vision Perception & Camera Ego-Motion Engine.

Extracts 3D-projected target coordinates, optical-flow camera ego-motion,
motion energy, and grasp/pinch gesture signals from any live webcam or
browser-streamed frame—without broken third-party runtime dependencies.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
import time
from typing import Any

import cv2
import numpy as np


@dataclass
class PerceptionState:
    """Structured perception output consumed by the 3D Physics Digital Twin."""

    target_norm: tuple[float, float, float] = (0.0, 0.0, 0.45)
    target_px: tuple[int, int] = (320, 240)
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    velocity_norm: tuple[float, float] = (0.0, 0.0)
    ego_motion: tuple[float, float, float] = (0.0, 0.0, 0.0)  # dx, dy, scale
    motion_energy: float = 0.0
    grasp_active: bool = False
    confidence: float = 0.0
    flow_points_count: int = 0
    detector_mode: str = "OPENCV_FLOW_KINEMATICS"
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SyntheticCameraFeed:
    """
    Generates realistic textured synthetic frames with moving targets and
    subtle camera pan/tilt drift when no physical webcam is attached.
    """

    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height
        self._t0 = time.perf_counter()
        rng = np.random.default_rng(42)
        # Pre-generate high-contrast textured background features for optical flow
        self._bg_features = [
            (
                int(rng.integers(30, width - 30)),
                int(rng.integers(30, height - 30)),
                int(rng.integers(4, 10)),
                tuple(int(c) for c in rng.integers(40, 120, size=3)),
            )
            for _ in range(45)
        ]

    def read(self) -> tuple[bool, np.ndarray]:
        t = time.perf_counter() - self._t0
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = (16, 20, 26)

        # Simulate subtle camera pan/tilt ego-motion via textured landmarks
        pan_x = int(28.0 * np.sin(0.55 * t))
        pan_y = int(18.0 * np.cos(0.42 * t))

        # Cyber grid background moving with simulated camera shift
        step = 48
        for x in range((pan_x % step) - step, self.width + step, step):
            cv2.line(frame, (x, 0), (x, self.height), (28, 38, 46), 1)
        for y in range((pan_y % step) - step, self.height + step, step):
            cv2.line(frame, (0, y), (self.width, y), (28, 38, 46), 1)

        for bx, by, r, col in self._bg_features:
            px = (bx + pan_x) % self.width
            py = (by + pan_y) % self.height
            cv2.circle(frame, (px, py), r, col, -1)

        # Moving bright target object (simulating user's hand/marker)
        cx = int(self.width * 0.5 + 165.0 * np.cos(1.15 * t))
        cy = int(self.height * 0.5 + 110.0 * np.sin(1.7 * t))
        rad = int(32 + 10 * np.sin(2.4 * t))
        cv2.circle(frame, (cx, cy), rad + 10, (25, 90, 45), -1)
        cv2.circle(frame, (cx, cy), rad, (90, 230, 120), -1)
        cv2.circle(frame, (cx, cy), max(8, rad // 3), (210, 255, 220), -1)

        cv2.putText(
            frame,
            "VIRTUAL CAMERA FEED (NO HW REQUIRED)",
            (14, self.height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (120, 220, 160),
            1,
            cv2.LINE_AA,
        )
        return True, frame


class OpenCVPerceptionEngine:
    """
    High-FPS OpenCV Computer Vision perception pipeline:
    1. Sparse Lucas-Kanade Optical Flow + Affine Homography -> camera ego-motion.
    2. Motion + Adaptive Color/Saliency Contour Tracking -> 3D target & velocity.
    3. Contour compactness / hover-dwell heuristic -> grasp trigger.
    4. NVIDIA Omniverse-style telemetry HUD overlay.
    """

    def __init__(self, mirror: bool = True, smoothing: float = 0.35):
        self.mirror = mirror
        self.smoothing = float(np.clip(smoothing, 0.05, 0.95))
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=180, varThreshold=28, detectShadows=False
        )
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._trail: deque[tuple[int, int]] = deque(maxlen=28)
        self._smoothed_norm = np.array([0.0, 0.0, 0.45], dtype=np.float64)
        self._prev_target_norm = np.array([0.0, 0.0], dtype=np.float64)
        self._smoothed_ego = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self._last_time = time.perf_counter()
        self._dwell_frames = 0
        self._last_state = PerceptionState()
        self._flow_vectors: list[tuple[tuple[int, int], tuple[int, int]]] = []

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None
        self._trail.clear()
        self._smoothed_norm = np.array([0.0, 0.0, 0.45], dtype=np.float64)
        self._smoothed_ego = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self._dwell_frames = 0

    def process(self, frame_bgr: np.ndarray, draw_hud: bool = True) -> tuple[np.ndarray, PerceptionState]:
        """Process a BGR camera frame and return (annotated_bgr, PerceptionState)."""
        now = time.perf_counter()
        dt = max(1e-3, now - self._last_time)
        self._last_time = now

        frame = cv2.flip(frame_bgr, 1) if self.mirror else frame_bgr.copy()
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Optical Flow Ego-Motion Estimation
        ego_dx, ego_dy, ego_scale, flow_vecs = self._estimate_ego_motion(gray, w, h)
        self._flow_vectors = flow_vecs
        alpha_ego = 0.45
        self._smoothed_ego = (1.0 - alpha_ego) * self._smoothed_ego + alpha_ego * np.array(
            [ego_dx, ego_dy, ego_scale], dtype=np.float64
        )

        # 2. Target Segmentation (Motion + Skin/Bright Saliency Fusion)
        fg_mask = self._bg_sub.apply(frame)
        fg_mask = cv2.medianBlur(fg_mask, 5)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Broad skin/warm-hand + bright-object saliency mask
        skin_mask = cv2.inRange(hsv, np.array([0, 28, 55]), np.array([28, 220, 255]))
        bright_mask = cv2.inRange(hsv, np.array([35, 65, 85]), np.array([95, 255, 255]))
        saliency = cv2.bitwise_or(skin_mask, bright_mask)
        combined = cv2.bitwise_or(
            cv2.bitwise_and(fg_mask, saliency),
            fg_mask,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

        motion_energy = float(np.clip(np.mean(fg_mask > 0) * 6.0, 0.0, 1.0))

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_cnt = None
        best_area = 0.0
        min_area = max(350.0, 0.002 * w * h)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > min_area and area > best_area:
                best_area = area
                best_cnt = cnt

        confidence = 0.0
        bbox = (0, 0, 0, 0)
        grasp_active = False

        if best_cnt is not None:
            x, y, bw, bh = cv2.boundingRect(best_cnt)
            bbox = (int(x), int(y), int(bw), int(bh))
            M = cv2.moments(best_cnt)
            if M["m00"] > 1e-5:
                cx = float(M["m10"] / M["m00"])
                cy = float(M["m01"] / M["m00"])
            else:
                cx = x + bw * 0.5
                cy = y + bh * 0.5

            nx = float(np.clip((cx / w) * 2.0 - 1.0, -1.0, 1.0))
            ny = float(np.clip(1.0 - (cy / h) * 2.0, -1.0, 1.0))
            # Estimate relative depth from contour area ratio
            area_ratio = float(np.clip(best_area / (0.18 * w * h), 0.05, 1.0))
            nz = float(np.clip(0.25 + 0.65 * np.sqrt(area_ratio), 0.2, 0.95))

            raw_target = np.array([nx, ny, nz], dtype=np.float64)
            self._smoothed_norm = (
                (1.0 - self.smoothing) * self._smoothed_norm + self.smoothing * raw_target
            )
            confidence = float(np.clip(0.45 + 0.55 * area_ratio, 0.0, 1.0))

            # Compactness / pinch proxy + hover dwell
            hull = cv2.convexHull(best_cnt)
            hull_area = max(1.0, cv2.contourArea(hull))
            solidity = best_area / hull_area
            speed_xy = float(np.linalg.norm(self._smoothed_norm[:2] - self._prev_target_norm) / dt)
            if speed_xy < 0.28:
                self._dwell_frames += 1
            else:
                self._dwell_frames = max(0, self._dwell_frames - 2)

            if solidity > 0.86 and (area_ratio > 0.12 or self._dwell_frames > 14):
                grasp_active = True
        else:
            # Gentle decay when no salient moving target is present
            self._dwell_frames = max(0, self._dwell_frames - 1)

        vel_xy = (self._smoothed_norm[:2] - self._prev_target_norm) / dt
        self._prev_target_norm = self._smoothed_norm[:2].copy()

        tx = int(np.clip((self._smoothed_norm[0] + 1.0) * 0.5 * w, 0, w - 1))
        ty = int(np.clip((1.0 - self._smoothed_norm[1]) * 0.5 * h, 0, h - 1))
        self._trail.append((tx, ty))

        state = PerceptionState(
            target_norm=(
                round(float(self._smoothed_norm[0]), 4),
                round(float(self._smoothed_norm[1]), 4),
                round(float(self._smoothed_norm[2]), 4),
            ),
            target_px=(tx, ty),
            bbox=bbox,
            velocity_norm=(round(float(vel_xy[0]), 4), round(float(vel_xy[1]), 4)),
            ego_motion=(
                round(float(self._smoothed_ego[0]), 4),
                round(float(self._smoothed_ego[1]), 4),
                round(float(self._smoothed_ego[2]), 4),
            ),
            motion_energy=round(motion_energy, 4),
            grasp_active=bool(grasp_active),
            confidence=round(confidence, 4),
            flow_points_count=len(flow_vecs),
            timestamp=now,
        )
        self._last_state = state

        if draw_hud:
            frame = self.render_hud(frame, state)
        return frame, state

    def _estimate_ego_motion(
        self, gray: np.ndarray, width: int, height: int
    ) -> tuple[float, float, float, list[tuple[tuple[int, int], tuple[int, int]]]]:
        flow_vectors: list[tuple[tuple[int, int], tuple[int, int]]] = []
        dx_norm, dy_norm, scale_delta = 0.0, 0.0, 0.0

        if (
            self._prev_gray is not None
            and self._prev_gray.shape == gray.shape
            and self._prev_pts is not None
            and len(self._prev_pts) >= 6
        ):
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                gray,
                self._prev_pts,
                None,
                winSize=(15, 15),
                maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
            )
            if next_pts is not None and status is not None:
                good_old = self._prev_pts[status.flatten() == 1].reshape(-1, 2)
                good_new = next_pts[status.flatten() == 1].reshape(-1, 2)
                if len(good_old) >= 6:
                    # Robust median / affine ego-motion across sparse tracks
                    M, _ = cv2.estimateAffinePartial2D(
                        good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=3.5
                    )
                    if M is not None:
                        dx_norm = float(np.clip(M[0, 2] / (0.15 * width), -1.0, 1.0))
                        dy_norm = float(np.clip(M[1, 2] / (0.15 * height), -1.0, 1.0))
                        scale = float(np.hypot(M[0, 0], M[0, 1]))
                        scale_delta = float(np.clip((scale - 1.0) * 12.0, -1.0, 1.0))
                    else:
                        deltas = good_new - good_old
                        dx_norm = float(np.clip(np.median(deltas[:, 0]) / (0.15 * width), -1.0, 1.0))
                        dy_norm = float(np.clip(np.median(deltas[:, 1]) / (0.15 * height), -1.0, 1.0))

                    for p0, p1 in zip(good_old[:36], good_new[:36]):
                        flow_vectors.append(
                            ((int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])))
                        )

        self._prev_gray = gray
        self._prev_pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=75, qualityLevel=0.03, minDistance=18, blockSize=7
        )
        return dx_norm, dy_norm, scale_delta, flow_vectors

    def render_hud(self, frame_bgr: np.ndarray, state: PerceptionState) -> np.ndarray:
        """Render NVIDIA Isaac / Omniverse inspired perception telemetry overlay."""
        out = frame_bgr.copy()
        h, w = out.shape[:2]
        green = (118, 255, 118)
        cyan = (255, 220, 60)
        amber = (60, 180, 255)

        # Optical flow vectors
        for p0, p1 in self._flow_vectors:
            if np.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1.5:
                cv2.arrowedLine(out, p0, p1, cyan, 1, cv2.LINE_AA, tipLength=0.3)

        # Motion trail
        pts = list(self._trail)
        for i in range(1, len(pts)):
            thickness = max(1, int(4 * (i / len(pts))))
            cv2.line(out, pts[i - 1], pts[i], green, thickness, cv2.LINE_AA)

        # Bounding box with futuristic corners
        bx, by, bw, bh = state.bbox
        if bw > 0 and bh > 0:
            cl = min(18, bw // 3, bh // 3)
            color = amber if state.grasp_active else green
            for (cx0, cy0, dx, dy) in [
                (bx, by, cl, cl),
                (bx + bw, by, -cl, cl),
                (bx, by + bh, cl, -cl),
                (bx + bw, by + bh, -cl, -cl),
            ]:
                cv2.line(out, (cx0, cy0), (cx0 + dx, cy0), color, 2, cv2.LINE_AA)
                cv2.line(out, (cx0, cy0), (cx0, cy0 + dy), color, 2, cv2.LINE_AA)

        # Target crosshair
        tx, ty = state.target_px
        ring_col = amber if state.grasp_active else green
        cv2.circle(out, (tx, ty), 16, ring_col, 2, cv2.LINE_AA)
        cv2.line(out, (tx - 24, ty), (tx - 8, ty), ring_col, 2, cv2.LINE_AA)
        cv2.line(out, (tx + 8, ty), (tx + 24, ty), ring_col, 2, cv2.LINE_AA)
        cv2.line(out, (tx, ty - 24), (tx, ty - 8), ring_col, 2, cv2.LINE_AA)
        cv2.line(out, (tx, ty + 8), (tx, ty + 24), ring_col, 2, cv2.LINE_AA)

        # Top telemetry bar
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, 46), (10, 14, 18), -1)
        cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

        nx, ny, nz = state.target_norm
        edx, edy, _ = state.ego_motion
        cv2.putText(
            out,
            f"VISION AI | TGT:({nx:+.2f},{ny:+.2f},{nz:.2f}) | EGO:({edx:+.2f},{edy:+.2f})",
            (10, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            green,
            1,
            cv2.LINE_AA,
        )
        grasp_txt = "GRASP: LOCKED" if state.grasp_active else "GRASP: OPEN"
        cv2.putText(
            out,
            f"FLOW_PTS:{state.flow_points_count:02d} | ENERGY:{state.motion_energy:.2f} | {grasp_txt}",
            (10, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            amber if state.grasp_active else cyan,
            1,
            cv2.LINE_AA,
        )
        return out
