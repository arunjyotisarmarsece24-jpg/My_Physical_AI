"""
Fully Online Mode: NVIDIA-Style Physical AI Web Studio (Flask + OpenCV + PyTorch).

Supports:
1. Browser Webcam (getUserMedia -> /api/process_frame) — works both locally AND
   remotely on Google Colab GPU via Colab's port proxy!
2. Local Server OpenCV Webcam (cv2.VideoCapture) -> MJPEG stream.
3. Synthetic Virtual Camera fallback (zero-hardware simulation anywhere).
"""

from __future__ import annotations

import argparse
import atexit
import base64
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
from flask import Flask, Response, jsonify, render_template, request
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from importlib import import_module
    _pkg = import_module("05_nvidia_style_physical_ai_studio")
    OpenCVPerceptionEngine = _pkg.OpenCVPerceptionEngine
    PerceptionState = _pkg.PerceptionState
    SyntheticCameraFeed = _pkg.SyntheticCameraFeed
    PhysicalAITwin = _pkg.PhysicalAITwin
    EmbodiedPolicyManager = _pkg.EmbodiedPolicyManager
    get_hardware_summary = import_module("05_nvidia_style_physical_ai_studio.neural_policy").get_hardware_summary
else:
    from .vision_perception import OpenCVPerceptionEngine, PerceptionState, SyntheticCameraFeed
    from .physics_twin import PhysicalAITwin
    from .neural_policy import EmbodiedPolicyManager, get_hardware_summary


class StudioRuntime:
    """Thread-safe shared state coordinating OpenCV vision, 3D twin, and PyTorch policy."""

    def __init__(self, use_server_camera: bool = False):
        self.lock = threading.Lock()
        self.perception_engine = OpenCVPerceptionEngine(mirror=True)
        self.twin = PhysicalAITwin()
        self.policy = EmbodiedPolicyManager()
        self.synth_cam = SyntheticCameraFeed(640, 480)
        self.hw_info = get_hardware_summary()

        self.camera_source = "SERVER_CAM" if use_server_camera else "VIRTUAL"
        self.manual_grasp = False
        self._cap: cv2.VideoCapture | None = None
        self._last_annotated_jpeg: bytes = b""
        self._last_perception = PerceptionState()
        self._last_twin_state = self.twin.get_state_dict()
        self._last_step_t = time.perf_counter()
        self.fps = 0.0
        self._running = True

        # Prime initial frame so /video_feed and /api/state are immediately populated
        _, frame = self.synth_cam.read()
        self.step_with_frame(frame)

    def _ensure_server_camera(self) -> cv2.VideoCapture | None:
        if self._cap is not None and self._cap.isOpened():
            return self._cap
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(0, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap = cap
            return cap
        return None

    def release_server_camera(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def step_with_frame(self, frame_bgr: np.ndarray, encode_annotated: bool = True) -> dict[str, Any]:
        with self.lock:
            now = time.perf_counter()
            dt = max(1e-3, min(0.08, now - self._last_step_t))
            self._last_step_t = now
            self.fps = round(0.85 * self.fps + 0.15 * (1.0 / dt), 1) if self.fps > 0 else round(1.0 / dt, 1)

            annotated, p_state = self.perception_engine.process(frame_bgr, draw_hud=True)
            if self.manual_grasp:
                p_state.grasp_active = True

            obs = self.twin.get_observation_vector()
            policy_act = None
            if self.twin.mode == "AUTONOMOUS" and self.policy.is_trained:
                policy_act = self.policy.predict_action(obs)

            twin_state = self.twin.step(p_state, dt=dt, policy_action=policy_act)

            # Record (obs, action) pair when recording demos in TELEOP
            if self.policy.recording and self.twin.mode == "TELEOP":
                act_5d = np.concatenate([self.twin.q, [self.twin.gripper]]).astype(np.float32)
                self.policy.record_step(obs, act_5d)

            self._last_perception = p_state
            self._last_twin_state = twin_state

            if encode_annotated:
                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    self._last_annotated_jpeg = buf.tobytes()

            return {
                "fps": self.fps,
                "camera_source": self.camera_source,
                "manual_grasp": self.manual_grasp,
                "hardware": self.hw_info,
                "perception": p_state.to_dict(),
                "twin": twin_state,
                "policy": self.policy.status_dict(),
            }

    def step_server_tick(self) -> dict[str, Any]:
        frame = None
        if self.camera_source == "SERVER_CAM":
            cap = self._ensure_server_camera()
            if cap is not None:
                ret, cam_frame = cap.read()
                if ret and cam_frame is not None:
                    frame = cam_frame
        if frame is None:
            _, frame = self.synth_cam.read()
        return self.step_with_frame(frame)

    def get_hud_data_url(self) -> str:
        with self.lock:
            if not self._last_annotated_jpeg:
                return ""
            hud_b64 = base64.b64encode(self._last_annotated_jpeg).decode("ascii")
            return f"data:image/jpeg;base64,{hud_b64}"

    def get_snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "fps": self.fps,
                "camera_source": self.camera_source,
                "manual_grasp": self.manual_grasp,
                "hardware": self.hw_info,
                "perception": self._last_perception.to_dict(),
                "twin": self._last_twin_state,
                "policy": self.policy.status_dict(),
            }


def create_app(use_server_camera: bool = False) -> Flask:
    template_dir = str(Path(__file__).resolve().parent / "templates")
    app = Flask(__name__, template_folder=template_dir)
    runtime = StudioRuntime(use_server_camera=use_server_camera)
    atexit.register(runtime.release_server_camera)
    app.config["STUDIO_RUNTIME"] = runtime

    @app.route("/")
    def index():
        return render_template("studio.html", hw=runtime.hw_info)

    @app.route("/api/state")
    def api_state():
        if runtime.camera_source in ("VIRTUAL", "SERVER_CAM"):
            state = runtime.step_server_tick()
        else:
            state = runtime.get_snapshot()
        if request.args.get("hud") == "1":
            state["hud_image"] = runtime.get_hud_data_url()
        return jsonify(state)

    @app.route("/api/process_frame", methods=["POST"])
    def api_process_frame():
        payload = request.get_json(silent=True) or {}
        img_b64 = payload.get("image", "")
        if not img_b64:
            return jsonify({"error": "Missing base64 image"}), 400
        if "," in img_b64:
            img_b64 = img_b64.split(",", 1)[1]
        raw = base64.b64decode(img_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Invalid image buffer"}), 400

        with runtime.lock:
            runtime.camera_source = "BROWSER_WEBCAM"
        state = runtime.step_with_frame(frame, encode_annotated=True)
        hud_b64 = base64.b64encode(runtime._last_annotated_jpeg).decode("ascii")
        state["hud_image"] = f"data:image/jpeg;base64,{hud_b64}"
        return jsonify(state)

    @app.route("/api/control", methods=["POST"])
    def api_control():
        data = request.get_json(silent=True) or {}
        with runtime.lock:
            if "mode" in data and data["mode"] in ("TELEOP", "AUTONOMOUS", "FREE_PHYSICS"):
                runtime.twin.mode = data["mode"]
            if "sync_camera_view" in data:
                runtime.twin.sync_camera_view = bool(data["sync_camera_view"])
            if "ego_force_coupling" in data:
                runtime.twin.ego_force_coupling = bool(data["ego_force_coupling"])
            if "manual_grasp" in data:
                runtime.manual_grasp = bool(data["manual_grasp"])
            if "camera_source" in data and data["camera_source"] in ("VIRTUAL", "SERVER_CAM", "BROWSER_WEBCAM"):
                runtime.camera_source = data["camera_source"]
                if runtime.camera_source != "SERVER_CAM":
                    runtime.release_server_camera()
            if data.get("action") == "reset":
                runtime.twin.reset_arena()
                runtime.perception_engine.reset()
            elif data.get("action") == "spawn_box":
                runtime.twin.spawn_box()
            elif data.get("action") == "toggle_record":
                runtime.policy.toggle_recording()
            elif data.get("action") == "clear_demos":
                runtime.policy.clear_demos()
            elif data.get("action") == "orbit":
                runtime.twin.cam_yaw = float(np.clip(runtime.twin.cam_yaw + float(data.get("dyaw", 0.0)), -1.8, 2.5))
                runtime.twin.cam_pitch = float(np.clip(runtime.twin.cam_pitch + float(data.get("dpitch", 0.0)), 0.1, 1.3))
            runtime._last_twin_state = runtime.twin.get_state_dict()
        return jsonify(runtime.get_snapshot())

    @app.route("/api/train", methods=["POST"])
    def api_train():
        data = request.get_json(silent=True) or {}
        epochs = int(data.get("epochs", 35))
        with runtime.lock:
            metrics = runtime.policy.train(twin=runtime.twin, epochs=max(5, min(200, epochs)))
        return jsonify({"status": "trained", "metrics": metrics, "policy": runtime.policy.status_dict()})

    @app.route("/video_feed")
    def video_feed():
        def generate():
            while runtime._running:
                if runtime.camera_source in ("VIRTUAL", "SERVER_CAM"):
                    runtime.step_server_tick()
                jpeg = runtime._last_annotated_jpeg
                if jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.033)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="NVIDIA-Style Online Physical AI Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 on Colab/LAN)")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--server-camera", action="store_true", help="Start using local server cv2.VideoCapture(0)")
    args = parser.parse_args()

    app = create_app(use_server_camera=args.server_camera)
    print("=" * 72)
    print("AETHERTWIN // NVIDIA-STYLE ONLINE PHYSICAL AI STUDIO")
    print(f"Open in browser: http://{args.host}:{args.port}")
    print(f"Compute Device : {app.config['STUDIO_RUNTIME'].hw_info}")
    print("=" * 72)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
