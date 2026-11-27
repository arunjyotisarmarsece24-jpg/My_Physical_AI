"""Automated verification tests for Module 05: NVIDIA-Style Physical AI Studio."""

from __future__ import annotations

import base64
from importlib import import_module
from pathlib import Path
import sys

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

studio = import_module("05_nvidia_style_physical_ai_studio")
app_online_mod = import_module("05_nvidia_style_physical_ai_studio.app_online")
app_desktop_mod = import_module("05_nvidia_style_physical_ai_studio.app_desktop")


def test_opencv_perception_and_egomotion():
    engine = studio.OpenCVPerceptionEngine(mirror=False)
    synth = studio.SyntheticCameraFeed(320, 240)

    states = []
    for _ in range(12):
        ok, frame = synth.read()
        assert ok and frame.shape == (240, 320, 3)
        hud, st = engine.process(frame, draw_hud=True)
        assert hud.shape == (240, 320, 3)
        states.append(st)

    assert any(st.flow_points_count > 0 for st in states)
    assert all(-1.0 <= v <= 1.0 for v in states[-1].target_norm[:2])


def test_physics_twin_kinematics_ik_and_camera_sync():
    twin = studio.PhysicalAITwin()
    initial_yaw = twin.cam_yaw
    initial_box_x = twin.boxes[0].pos[0]

    # Drive twin with strong ego-motion + target
    p_state = studio.PerceptionState(
        target_norm=(0.45, 0.3, 0.7),
        ego_motion=(0.8, -0.4, 0.2),
        grasp_active=False,
        confidence=0.95,
    )
    for _ in range(25):
        out = twin.step(p_state, dt=0.03)

    assert out["camera_view"]["yaw"] != initial_yaw
    assert twin.boxes[0].pos[0] != initial_box_x
    rendered = twin.render_3d_scene(320, 240)
    assert rendered.shape == (240, 320, 3)


def test_neural_policy_train_and_inference(tmp_path: Path):
    twin = studio.PhysicalAITwin()
    ckpt_file = tmp_path / "test_policy.pt"
    policy = studio.EmbodiedPolicyManager(checkpoint_path=ckpt_file)

    added = policy.seed_synthetic_demonstrations(twin, episodes=3, steps_per_ep=20)
    assert added == 60
    metrics = policy.train(twin=twin, epochs=10, batch_size=16)
    assert metrics["samples"] == 60
    assert ckpt_file.exists()

    obs = twin.get_observation_vector()
    act = policy.predict_action(obs)
    assert act.shape == (5,)

    # Verify reload
    reloaded = studio.EmbodiedPolicyManager(checkpoint_path=ckpt_file)
    assert reloaded.is_trained
    act2 = reloaded.predict_action(obs)
    assert act2.shape == (5,)


def test_online_flask_studio_endpoints():
    app = app_online_mod.create_app(use_server_camera=False)
    client = app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"AetherTwin" in r_home.data

    r_state = client.get("/api/state?hud=1")
    assert r_state.status_code == 200
    data = r_state.get_json()
    assert "twin" in data and "perception" in data and "policy" in data
    assert data["hud_image"].startswith("data:image/jpeg;base64,")

    # Process synthetic frame via /api/process_frame (Browser Webcam path)
    _, frame = studio.SyntheticCameraFeed(320, 240).read()
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    r_proc = client.post("/api/process_frame", json={"image": f"data:image/jpeg;base64,{b64}"})
    assert r_proc.status_code == 200
    proc_data = r_proc.get_json()
    assert proc_data["camera_source"] == "BROWSER_WEBCAM"
    assert proc_data["hud_image"].startswith("data:image/jpeg;base64,")

    # Spawn box & train via API
    r_ctrl = client.post("/api/control", json={"action": "spawn_box", "mode": "TELEOP"})
    assert r_ctrl.status_code == 200
    assert len(r_ctrl.get_json()["twin"]["boxes"]) == 4

    r_train = client.post("/api/train", json={"epochs": 8})
    assert r_train.status_code == 200
    assert r_train.get_json()["policy"]["is_trained"] is True


def test_desktop_headless_run():
    res = app_desktop_mod.run_desktop_studio(headless=True, frames=15, virtual=True)
    assert res["frames"] == 15
    assert "ee_pos" in res["final_state"]
