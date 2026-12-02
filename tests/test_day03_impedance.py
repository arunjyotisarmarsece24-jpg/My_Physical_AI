"""Tests for Day 03 Operational-Space Cartesian Impedance Control in MuJoCo."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DAY3_FILE = (
    REPO_ROOT
    / "daily_practice"
    / "day_03_cartesian_impedance"
    / "cartesian_impedance_mujoco.py"
)


def _load_day3():
    spec = importlib.util.spec_from_file_location("cartesian_impedance_mujoco", DAY3_FILE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_free_space_tracking_and_nullspace_orthogonality() -> None:
    mod = _load_day3()
    res = mod.run_free_space_tracking(duration=2.5)
    assert res["rms_steady_mm"] < 5.0
    assert res["max_null_leak"] < 1e-4


def test_compliant_wall_contact_beats_stiff_force_spike() -> None:
    mod = _load_day3()
    compliant = mod.run_wall_contact_benchmark(kp_val=250.0, duration=2.5)
    stiff = mod.run_wall_contact_benchmark(kp_val=4000.0, duration=2.5)
    assert compliant["peak_force_N"] > 5.0  # Made real physical contact
    assert compliant["peak_force_N"] < 0.65 * stiff["peak_force_N"]
    assert compliant["steady_force_N"] < 0.25 * stiff["steady_force_N"]
    assert compliant["steady_force_N"] < 45.0


def test_external_impulse_rejection() -> None:
    mod = _load_day3()
    imp = mod.run_impulse_recovery(duration=2.0)
    assert imp["peak_deflection_mm"] > 5.0
    assert imp["final_err_mm"] < 1.5
