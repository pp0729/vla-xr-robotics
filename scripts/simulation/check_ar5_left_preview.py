"""Bounded offline preview checks with synthetic PICO and synthetic or recorded jointPos."""
import json
import time
from unittest.mock import patch

import numpy as np

from preview_ar5_left import Preview, load_scene


def check_sdk_seed(scene):
    """Two recorded static jointPos values, synthetic left hand, real B FK/IK."""
    # Operator's jointPos sample archived in the 20261125T025005Z flange check.
    first_q = np.array([0.6019027024444898, 1.042570042486476, -0.0005256281043489392,
                        0.9424303385463128, -2.205097382585609e-05,
                        -0.5533023161848868, 2.7803401780427248e-05])
    # A different successful read in the previous live preview, file/line below.
    latest_q = np.array([0.6019027024444898, 1.042570042486476, -0.0005261074733451535,
                         0.9424303385463128, -0.00002157160482964183,
                         -0.5533023161848868, 0.00002828277077664151])
    preview = Preview(scene, seed_mode="sdk-joints")
    tick = 0
    origin = np.array([-0.18, 1.20, 0.15])
    start = time.monotonic_ns()

    def sample(grip, xyz, q, *, good=True):
        nonlocal tick
        tick += 1
        now = start + tick * 100_000_000
        stamp = tick * 100_000_000
        t = now * 1e-9
        arm = {"ok": good, "q_rad": q.tolist(), "t_start_s": t, "joint_t_s": t, "t_end_s": t}
        if not good:
            arm["error"] = "injected operationState failure after valid jointPos"
        pose = [*xyz, 0.0, 0.0, 0.0, 1.0] if xyz is not None else None
        row = preview.frame({"timestamp_ns": stamp, "left": {"grip": grip, "pose": pose}},
                            {"before_ns": stamp, "after_ns": stamp}, arm, now)
        assert row["hardware_target_valid"] is False
        np.testing.assert_array_equal(row["measured_q_rad"], q)
        return row

    def fk(q):
        full = scene.initial.copy()
        full[:7] = q
        return scene.flange_at("left", full).copy()

    def takeover(q, hand):
        row = sample(1, hand, q)
        assert row["status"] == "takeover" and row["model_target_valid"], row
        for key in ("model_seed_q_rad", "model_goal_q_rad"):
            np.testing.assert_array_equal(row[key], q)
        for key in ("model_goal_step_rad", "first_goal_minus_seed_rad"):
            np.testing.assert_array_equal(row[key], np.zeros(7))
        np.testing.assert_allclose(row["tcp_target_world"], fk(q), rtol=0, atol=1e-12)
        flange_T_tcp = np.eye(4)
        flange_T_tcp[2, 3] = .125
        np.testing.assert_allclose(row["model_flange_T_tcp"], flange_T_tcp, rtol=0, atol=1e-12)
        np.testing.assert_allclose(row["takeover_model_flange_world"] @ flange_T_tcp,
                                   row["takeover_model_tcp_world"], rtol=0, atol=1e-12)
        return row

    assert sample(0, None, first_q)["status"] == "released"
    first = takeover(first_q, origin)
    anchor = first["tcp_target_world"][:3, 3].copy()
    still = sample(1, origin, latest_q)
    np.testing.assert_array_equal(still["model_goal_q_rad"], first_q)
    np.testing.assert_array_equal(still["model_goal_step_rad"], np.zeros(7))

    previous = first_q.copy()
    lift = []
    for dy_mm in (5, 10, 15, 20):
        hand = origin + [0, dy_mm / 1000, 0]
        # Later reads can differ; the IK must use the previous accepted
        # model target throughout this grip, not overwrite it with SDK angles.
        with patch.object(preview.ik, "solve", wraps=preview.ik.solve) as solve:
            row = sample(1, hand, latest_q)
            solve.assert_called_once()
            np.testing.assert_array_equal(solve.call_args.args[1][:7], previous)
        assert row["status"] == "following" and row["model_target_valid"], row
        goal = row["model_goal_q_rad"]
        np.testing.assert_allclose(row["model_goal_step_rad"], goal - previous, rtol=0, atol=1e-14)
        raw_delta = (row["tcp_raw_world"][:3, 3] - anchor) * 1000
        np.testing.assert_allclose(raw_delta, [0, 0, dy_mm * 0.5], rtol=0, atol=1e-8)
        target_delta = (row["tcp_target_world"][:3, 3] - anchor) * 1000
        fk_delta = (fk(goal)[:3, 3] - anchor) * 1000
        assert np.linalg.norm(target_delta - fk_delta) <= scene.config["ik_position_tolerance_m"] * 1000
        lift.append({"cycle": tick, "hand_up_mm": dy_mm, "target_z_mm": round(float(target_delta[2]), 6),
                     "model_fk_z_mm": round(float(fk_delta[2]), 6),
                     "model_goal_step_rad": np.round(row["model_goal_step_rad"], 9).tolist()})
        previous = goal.copy()

    assert lift[-1]["model_fk_z_mm"] > 5
    # Regression: with the B reset posture as null-space reference, the first
    # 5 mm hand step moved J5 by 0.732 rad on precisely this fixture.
    assert np.max(np.abs(lift[0]["model_goal_step_rad"])) < 0.1
    released = sample(0, None, first_q)
    assert not released["model_target_valid"] and released["model_goal_q_rad"] is None
    assert np.max(abs(previous - latest_q)) > 1e-4
    assert np.any(first_q != latest_q)
    resumed = takeover(latest_q, origin + [0.24, -0.12, 0.19])
    assert sample(0, None, first_q)["status"] == "released"
    failed = sample(1, origin, first_q, good=False)
    assert not failed["model_target_valid"] and failed["model_goal_q_rad"] is None
    assert not sample(1, origin, first_q)["model_target_valid"]
    sample(0, None, first_q)
    outside = first_q.copy()
    outside[0] = scene.upper[0] + 0.01
    rejected = sample(1, origin, outside)
    assert rejected["status"] == "sdk_seed_outside_model_limits" and rejected["model_goal_q_rad"] is None
    return {"hand": "synthetic, 10 Hz", "first_q_source": "check_20261125T025005Z/result.json",
            "regrip_q_source": "logs/ar5_left_preview/20261125T032928_731607Z/samples.jsonl:180",
            "first_seed_q_rad": first_q.tolist(), "first_goal_minus_seed_rad": first["first_goal_minus_seed_rad"].tolist(),
            "lift": lift, "released_status": released["status"], "regrip_q_rad": latest_q.tolist(),
            "prior_goal_vs_regrip_read_max_rad": float(np.max(abs(previous - latest_q))),
            "regrip_goal_minus_seed_rad": resumed["first_goal_minus_seed_rad"].tolist(),
            "invalid_arm_status": failed["status"]}



def main():
    scene = load_scene()
    preview = Preview(scene)
    initial = np.asarray(scene.initial, dtype=float).copy()
    initial_tcp = scene.flange_at("left", initial)
    # Deliberately distinct from B's model seed. These are synthetic SDK readings.
    measured = np.array([0.11, -0.22, 0.33, 0.94, -0.25, 0.16, -0.07])
    origin = np.array([-0.18, 1.20, 0.15])
    higher = origin + np.array([0.0, 0.030, 0.0])
    moved_while_released = origin + np.array([0.25, -0.15, 0.23])
    tick = 0
    start = time.monotonic_ns()
    evidence = {}

    def frame(grip, xyz, *, state_ok=True):
        nonlocal tick
        tick += 1
        now = start + tick * 10_000_000
        stamp = 1_000_000_000 + tick * 10_000_000
        point = None if xyz is None else [*xyz, 0.0, 0.0, 0.0, 1.0]
        sample = {"timestamp_ns": stamp, "left": {"grip": grip, "trigger": 0.0, "pose": point}}
        window = {"before_ns": stamp, "after_ns": stamp, "window_ns": 0, "atomic": False}
        t = now * 1e-9
        arm = ({"ok": True, "q_rad": measured.tolist(), "t_start_s": t,
                "joint_t_s": t, "t_end_s": t} if state_ok
               else {"ok": False, "error": "synthetic jointPos read failed"})
        row = preview.frame(sample, window, arm, now)
        assert row["hardware_target_valid"] is False, row
        if state_ok:
            np.testing.assert_allclose(row["measured_q_rad"], measured, atol=0, rtol=0)
        return row

    def valid(row):
        assert row["model_target_valid"] and row["model_goal_q_rad"] is not None, row
        q = np.asarray(row["model_goal_q_rad"], dtype=float)
        assert q.shape == (7,) and np.isfinite(q).all(), row
        return q

    def invalid(row):
        assert not row["model_target_valid"] and row["model_goal_q_rad"] is None, row
        return row["status"]

    def pose(row, field="tcp_target_world"):
        m = np.asarray(row[field], dtype=float)
        assert m.shape == (4, 4) and np.isfinite(m).all(), row
        return m

    def tcp_for(q):
        full = initial.copy()
        full[:7] = q
        return scene.flange_at("left", full)

    evidence["initial_release"] = invalid(frame(0.0, None))
    first = frame(1.0, origin)
    first_q = valid(first)
    np.testing.assert_allclose(pose(first), initial_tcp, atol=1e-8, rtol=0)
    assert np.max(abs(first_q - measured)) > 0.1, first
    for _ in range(4):
        still = frame(1.0, origin)
        valid(still)
    static_error = float(np.linalg.norm(pose(still)[:3, 3] - initial_tcp[:3, 3]))
    assert static_error < 1e-8, static_error
    evidence["static_target_drift_mm"] = round(static_error * 1000, 6)

    # Expected direction chosen independently: SDK +Y is station +Z, unaffected by yaw.
    for _ in range(21):
        movement = frame(1.0, higher)
        last_q = valid(movement)
    delta_raw = pose(movement, "tcp_raw_world")[:3, 3] - initial_tcp[:3, 3]
    np.testing.assert_allclose(delta_raw, [0.0, 0.0, 0.015], atol=1e-8, rtol=0)
    filtered = pose(movement)
    fk = tcp_for(last_q)
    error = float(np.linalg.norm(fk[:3, 3] - filtered[:3, 3]))
    assert error <= scene.config["ik_position_tolerance_m"] + 1e-8, error
    assert fk[2, 3] - initial_tcp[2, 3] > 0.009, fk
    assert np.max(abs(last_q - first_q)) > 1e-4, last_q
    evidence.update(sdk_up_mm=30, raw_target_delta_mm=(delta_raw * 1000).round(5).tolist(),
                    preview_target_delta_mm=((filtered[:3, 3] - initial_tcp[:3, 3]) * 1000).round(5).tolist(),
                    ik_fk_delta_mm=((fk[:3, 3] - initial_tcp[:3, 3]) * 1000).round(5).tolist(),
                    ik_fk_position_error_mm=round(error * 1000, 5))

    evidence["release"] = invalid(frame(0.0, None))
    invalid(frame(0.0, None))
    resumed = frame(1.0, moved_while_released)
    valid(resumed)
    np.testing.assert_allclose(pose(resumed), fk, atol=1e-8, rtol=0)
    evidence["regrip_jump_mm"] = round(float(np.linalg.norm(pose(resumed)[:3, 3] - fk[:3, 3])) * 1000, 6)

    evidence["query_failure"] = invalid(frame(1.0, moved_while_released, state_ok=False))
    invalid(frame(1.0, moved_while_released))
    invalid(frame(0.0, None))
    valid(frame(1.0, origin))
    evidence["query_recovery"] = "valid after release and new grip"
    # Inject an explicit solver failure; movement above used the actual Placo solver.
    with patch.object(preview.ik, "solve", return_value=(None, {"status": "ik_not_converged",
                                                                "side": "left"})) as solver:
        failed = frame(1.0, higher)
        solver.assert_called_once()
    evidence["injected_ik_failure"] = invalid(failed)
    print(json.dumps({"offline_check": "PASS", "source": "synthetic PICO; model mode uses synthetic state, sdk-joints uses recorded state",
                      "frames": tick, "evidence": evidence, "sdk_joints": check_sdk_seed(scene)}, allow_nan=False))


if __name__ == "__main__":
    main()
