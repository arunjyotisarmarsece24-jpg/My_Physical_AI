"""
Desktop OpenCV Cockpit for NVIDIA-Style Physical AI Vision Twin.

Runs a dual-pane real-time OpenCV window:
  Left : Live Webcam + Optical-Flow Perception HUD
  Right: Real-Time 3D Articulated Robot & Physics Arena Digital Twin

Keyboard Controls:
  [M] Cycle Mode (TELEOP -> AUTONOMOUS -> FREE_PHYSICS)
  [R] Toggle Demonstration Recording
  [T] Train PyTorch Embodied Policy (CUDA/CPU)
  [C] Toggle Camera-Synced 3D Viewpoint
  [B] Spawn New Physics Cube
  [SPACE] Hold/Release Gripper
  [S] Reset Arena
  [Q] Quit
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from importlib import import_module
    _pkg = import_module("05_nvidia_style_physical_ai_studio")
    OpenCVPerceptionEngine = _pkg.OpenCVPerceptionEngine
    SyntheticCameraFeed = _pkg.SyntheticCameraFeed
    PhysicalAITwin = _pkg.PhysicalAITwin
    EmbodiedPolicyManager = _pkg.EmbodiedPolicyManager
    get_hardware_summary = import_module("05_nvidia_style_physical_ai_studio.neural_policy").get_hardware_summary
else:
    from .vision_perception import OpenCVPerceptionEngine, SyntheticCameraFeed
    from .physics_twin import PhysicalAITwin
    from .neural_policy import EmbodiedPolicyManager, get_hardware_summary


def run_desktop_studio(camera_id: int = 0, headless: bool = False, frames: int = 90, virtual: bool = False) -> dict:
    perception = OpenCVPerceptionEngine(mirror=True)
    twin = PhysicalAITwin()
    policy = EmbodiedPolicyManager()
    hw = get_hardware_summary()

    cap = None
    synth = SyntheticCameraFeed(640, 480)
    if not virtual:
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(camera_id, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print("[WARN] Physical camera unavailable; switching to Synthetic Virtual Camera.")
            cap = None

    print("=" * 70)
    print("AETHERTWIN // DESKTOP OPENCV PHYSICAL AI COCKPIT")
    print(f"Hardware: {hw['device']} | {hw['gpu_name']}")
    print("Keys: [M] Mode | [R] Record | [T] Train | [C] Cam-Sync | [B] Box | [Q] Quit")
    print("=" * 70)

    modes = ["TELEOP", "AUTONOMOUS", "FREE_PHYSICS"]
    mode_idx = 0
    manual_grasp = False
    last_t = time.perf_counter()
    processed = 0
    last_state = {}

    try:
        while True:
            if cap is not None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    _, frame = synth.read()
            else:
                _, frame = synth.read()

            now = time.perf_counter()
            dt = max(1e-3, min(0.08, now - last_t))
            last_t = now

            hud_frame, p_state = perception.process(frame, draw_hud=True)
            if manual_grasp:
                p_state.grasp_active = True

            obs = twin.get_observation_vector()
            policy_act = None
            if twin.mode == "AUTONOMOUS":
                if not policy.is_trained:
                    policy.train(twin=twin, epochs=25)
                policy_act = policy.predict_action(obs)

            last_state = twin.step(p_state, dt=dt, policy_action=policy_act)
            if policy.recording and twin.mode == "TELEOP":
                policy.record_step(obs, np.concatenate([twin.q, [twin.gripper]]).astype(np.float32))

            twin_view = twin.render_3d_scene(640, 480)
            hud_resized = cv2.resize(hud_frame, (640, 480))
            combined = np.hstack([hud_resized, twin_view])

            # Bottom status strip
            cv2.rectangle(combined, (0, 454), (1280, 480), (10, 14, 18), -1)
            cv2.putText(
                combined,
                f"DEV:{hw['device']} | DEMOS:{len(policy.demo_obs)} | REC:{policy.recording} | TRAINED:{policy.is_trained} | [M]Mode [R]Rec [T]Train [C]Sync [B]Box [Q]Quit",
                (12, 472),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (180, 230, 200),
                1,
                cv2.LINE_AA,
            )

            processed += 1
            if headless:
                if processed >= frames:
                    break
                continue

            cv2.imshow("AetherTwin // NVIDIA-Style Physical AI Studio", combined)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                mode_idx = (mode_idx + 1) % len(modes)
                twin.mode = modes[mode_idx]
            elif key == ord("r"):
                policy.toggle_recording()
            elif key == ord("t"):
                metrics = policy.train(twin=twin, epochs=30)
                print(f"[TRAIN] {metrics}")
            elif key == ord("c"):
                twin.sync_camera_view = not twin.sync_camera_view
            elif key == ord("b"):
                twin.spawn_box()
            elif key == ord(" "):
                manual_grasp = not manual_grasp
            elif key == ord("s"):
                twin.reset_arena()
                perception.reset()
    finally:
        if cap is not None:
            cap.release()
        if not headless:
            cv2.destroyAllWindows()

    return {"frames": processed, "final_state": last_state}


def main() -> None:
    parser = argparse.ArgumentParser(description="Desktop OpenCV Physical AI Studio")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--virtual", action="store_true", help="Force synthetic virtual camera")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument("--frames", type=int, default=90, help="Frames in headless mode")
    args = parser.parse_args()
    res = run_desktop_studio(camera_id=args.camera, headless=args.headless, frames=args.frames, virtual=args.virtual)
    print(f"Completed {res['frames']} frames | Final EE: {res['final_state'].get('ee_pos')}")


if __name__ == "__main__":
    main()
