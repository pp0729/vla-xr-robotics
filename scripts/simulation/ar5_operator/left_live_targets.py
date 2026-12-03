"""Run the formal B left-hand target calculation using measured joint feedback.

The caller owns a dedicated DualOperator and supplies a fresh, held sample and
one SDK readback. This adapter only uses FK and the PICO target stage; it never
advances physics, computes actuator ctrl, or connects to the arm.
"""
import math

import mujoco
import numpy as np
from .controller import GripperTakeover


class LeftTargets:
    def __init__(self, controller):
        self.controller = controller
        self.scene = controller.scene
        if (not controller.vendor_sim
                or self.scene.scene_path.parent.name != "operator_pick_omni_camera_b"
                or not self.scene.mapping.verified
                or not self.scene.config["sim_gravity_feedforward"]):
            raise ValueError("expected the calibrated formal B PICO target path")
        if controller.arm["left"].reference is not None:
            raise ValueError("left target calculation already has an active reference")
        self.flange_name = self.scene.config["left_robot_name"] + "_flan_link"
        self.first = True

    def update(self, sample, arm_state, now_ns):
        ctl, scene = self.controller, self.scene
        if ctl.fault is not None:
            raise ValueError(f"formal B controller is faulted: {ctl.fault}")
        raw = sample["left"]
        grip, trigger = raw["grip"], raw["trigger"]
        if not (math.isfinite(grip) and scene.config["grip_threshold"] < grip <= 1.0
                and math.isfinite(trigger) and 0 <= trigger <= 1.0):
            raise ValueError("valid held left grip and finite trigger required")
        fresh, new, reason = ctl._fresh_sample(sample, now_ns)
        if not fresh or not new:
            raise ValueError(reason or "expected a new PICO sample")

        measured = np.asarray(arm_state["q"], dtype=float)
        if (measured.shape != (7,) or not np.isfinite(measured).all()
                or np.any(measured < scene.lower[:7]) or np.any(measured > scene.upper[:7])):
            raise ValueError("invalid measured left joints for B FK (rad)")
        full = scene.arm_qpos()
        full[:7] = measured
        # Only this process's local kinematic model is updated. The B TCP and
        # flange below are FK estimates under the SDK-to-model joint hypothesis.
        scene.set_arm_on_data(scene.data, full)
        mujoco.mj_kinematics(scene.model, scene.data)
        model_tcp = scene.flange("left")
        flange = scene.data.body(self.flange_name)
        model_flange = np.eye(4)
        model_flange[:3, 3] = flange.xpos
        model_flange[:3, :3] = flange.xmat.reshape(3, 3)

        state = ctl.arm["left"]
        seed = full.copy()
        if self.first:
            ctl.ik["left"].set_seed(seed)
            ctl.ik["left"].set_posture_reference(seed)
            # The caller has already observed release before this first grip.
            state.require_release = False
            ctl.gripper_takeover["left"] = GripperTakeover()
        else:
            seed[:7] = state.goal_q
        previous_seed = seed[:7].copy()  # _update_hand updates plan_q on acceptance.
        previous_ik_info = state.ik_info
        ctl._pico_active = True
        ctl._pico_input_now_ns = now_ns
        ctl._update_hand("left", raw["pose"], True, seed)
        if state.mode not in ("takeover", "following"):
            raise ValueError(f"left target {state.mode}: {state.limit_reason}; IK={state.ik_info}")
        ctl._update_gripper("left", trigger)
        gripper = ctl.gripper_goal["left"]
        poses = (state.raw_requested_pose, state.requested_pose, state.constrained_pose)
        if (any(p is None or p.shape != (4, 4) or not np.isfinite(p).all() for p in poses)
                or state.goal_q is None or not np.isfinite(state.goal_q).all()
                or ctl.gripper_takeover["left"].mode != "active" or not math.isfinite(gripper)):
            raise ValueError("invalid formal B left-arm or gripper target")
        if self.first:
            ik = {"status": "seed_fk_matches", "solve_performed": False}
        elif state.ik_info is previous_ik_info:
            ik = {"status": "unchanged_accepted_target", "solve_performed": False}
        else:
            ik = dict(state.ik_info, solve_performed=True)
        result = {
            "first": self.first, "mode": state.mode,
            "ik": ik,
            "raw_tcp": poses[0].tolist(), "requested_tcp": poses[1].tolist(),
            "accepted_tcp": poses[2].tolist(), "goal_q": state.goal_q.tolist(),
            "grip_goal": float(gripper), "model_seed_q_rad": previous_seed.tolist(),
            "model_flange_world": model_flange.tolist(), "model_tcp_world": model_tcp.tolist(),
        }
        self.first = False
        return result
