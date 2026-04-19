#!/usr/bin/env python3
"""Closed-loop VLA inference on the Piper arm with live camera display.

Differences vs test_robot_move.py:
  - Always grabs/display frames every control tick (no UI stutter).
  - Uses latest frames for inference (reduces stale buffered frames).
"""

import time

import cv2
import numpy as np
from piper_sdk import C_PiperInterface_V2

from openpi_client import image_tools
from openpi_client import websocket_client_policy

# ── Configuration ────────────────────────────────────────────────────────────
CAN_PORT      = "can_follower"
POLICY_HOST   = "localhost"
POLICY_PORT   = 8000

CAMERA_FRONT  = "/dev/video10"
CAMERA_WRIST  = "/dev/video6"

#TASK          = "Grab the bottle and put it into the box"
#TASK = "Put the paper balls into the box to clean up the table"
#TASK = "Take the brown coffee bottle and put it in the hand"
# How many actions from each 20-step chunk to execute before re-inferring.
#TASK = "Grab the bottle and put it in the hand"
#TASK = "Grab the bottle with the white cap on the left and put it into the box at the center."
TASK = "Pick up the bottle and place it into the cardboard box"
ACTIONS_TO_EXECUTE = 20

CONTROL_HZ  = 20
CONTROL_DT  = 1.0 / CONTROL_HZ

# SDK unit: joint angles are sent/received as millidegrees (0.001°)
# Value matches lerobot/motors/piper/piper.py joint_factor = 1000*180/3.14
JOINT_FACTOR    = 57324.840764  # millidegrees ↔ radians

# Gripper: GripperCtrl() expects micrometres; training data uses metres.
GRIPPER_FACTOR  = 1_000_000     # metres ↔ micrometres
GRIPPER_MIN_M   = 0.0
GRIPPER_MAX_M   = 0.08

# Auto-stop heuristic (optional)
AUTO_STOP_ENABLED = True
# Resting state observed (radians + metres)
REST_STATE = np.array(
    [-0.056, 0.0, 0.0, -0.009, 0.342, 0.0, 0.00021],
    dtype=np.float32,
)
REST_STATE_EPS = np.array(
    [0.01, 0.01, 0.01, 0.01, 0.35, 0.02, 0.0003],
    dtype=np.float32,
)
REST_STEPS_REQUIRED = 25  # ~1.25s at 20Hz

# Camera buffering control
GRAB_FLUSHES = 2  # number of grab() calls to drop older buffered frames


# ── Robot helpers ─────────────────────────────────────────────────────────────

def read_state(piper) -> np.ndarray:
    """Return current arm state as a (7,) float32 array matching training data units."""
    arm     = piper.GetArmJointMsgs()
    gripper = piper.GetArmGripperMsgs()

    js = arm.joint_state
    raw_joints = np.array(
        [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6],
        dtype=np.float64,
    )
    raw_gripper = float(gripper.gripper_state.grippers_angle)

    joints_rad = raw_joints / JOINT_FACTOR
    gripper_m  = raw_gripper / GRIPPER_FACTOR
    return np.append(joints_rad, gripper_m).astype(np.float32)


def send_command(piper, target_joints_rad: np.ndarray, gripper_m: float) -> None:
    """Send an absolute joint position + gripper command to the robot."""
    j = [round(float(a) * JOINT_FACTOR) for a in target_joints_rad]
    g = abs(round(np.clip(gripper_m, GRIPPER_MIN_M, GRIPPER_MAX_M) * GRIPPER_FACTOR))

    piper.MotionCtrl_2(0x01, 0x01, 50, 0x00)
    piper.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])
    piper.GripperCtrl(g, 500, 0x01, 0)


# ── Camera helpers ────────────────────────────────────────────────────────────

def capture_latest_images(front_cap, wrist_cap):
    """Grab the latest 224×224 RGB frame from each camera and the raw BGR frames.

    Returns (front_img, wrist_img, front_bgr, wrist_bgr) or (None, None, None, None).
    """
    # Flush buffered frames
    for _ in range(GRAB_FLUSHES):
        front_cap.grab()
        wrist_cap.grab()

    ret_f, frame_f = front_cap.retrieve()
    ret_w, frame_w = wrist_cap.retrieve()
    if not ret_f or not ret_w:
        return None, None, None, None

    front_rgb = cv2.cvtColor(frame_f, cv2.COLOR_BGR2RGB)
    wrist_rgb = cv2.cvtColor(frame_w, cv2.COLOR_BGR2RGB)

    front_img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(front_rgb, 224, 224)
    )
    wrist_img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(wrist_rgb, 224, 224)
    )
    return front_img, wrist_img, frame_f, frame_w


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Connecting to Piper …")
    piper = C_PiperInterface_V2(CAN_PORT)
    piper.ConnectPort()
    while not piper.EnablePiper():
        time.sleep(0.01)
    print("Piper enabled.")

    piper.GripperCtrl(0, 1000, 0x01, 0)
    time.sleep(1.0)

    front_cap = cv2.VideoCapture(CAMERA_FRONT)
    wrist_cap = cv2.VideoCapture(CAMERA_WRIST)

    if not front_cap.isOpened():
        raise RuntimeError(f"Cannot open front camera at {CAMERA_FRONT}")
    if not wrist_cap.isOpened():
        raise RuntimeError(f"Cannot open wrist camera at {CAMERA_WRIST}")

    # Reduce driver buffering if supported
    front_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    wrist_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print(f"Connecting to policy server at {POLICY_HOST}:{POLICY_PORT} …")
    client = websocket_client_policy.WebsocketClientPolicy(
        host=POLICY_HOST, port=POLICY_PORT
    )

    input(
        f"\nReady.  Task: '{TASK}'\n"
        "WARNING: the robot will move.  Press Enter to start …\n"
    )

    step         = 0
    last_chunk   = None
    action_index = 0
    pred_times   = []
    stable_steps = 0
    last_action  = None
    last_state   = None

    while True:
        t0 = time.perf_counter()

        # Always capture latest frames and display
        front_img, wrist_img, front_bgr, wrist_bgr = capture_latest_images(front_cap, wrist_cap)
        if front_img is None:
            print(f"Step {step:3d}: camera read failed, skipping.")
            time.sleep(CONTROL_DT)
            continue

        cv2.imshow("Front camera", front_bgr)
        cv2.imshow("Wrist camera", wrist_bgr)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Quit requested.")
            break

        # ── Branch A: run inference (chunk exhausted or first iteration) ──────
        if last_chunk is None or action_index >= min(ACTIONS_TO_EXECUTE, len(last_chunk)):
            state = read_state(piper)

            obs = {
                "images": {"front": front_img, "wrist": wrist_img},
                "state": state,
                "prompt": TASK,
            }

            t_pred = time.perf_counter()
            result = client.infer(obs)
            t_pred = time.perf_counter() - t_pred

            pred_times = (pred_times + [t_pred])[-10:]

            last_chunk   = np.array(result["actions"])  # (20, 7)
            action_index = 0

            print(
                f"\nStep {step:3d} | infer {t_pred:.3f}s "
                f"(avg {np.mean(pred_times):.3f}s) | "
                f"will execute {min(ACTIONS_TO_EXECUTE, len(last_chunk))} actions"
            )
            print(f"  chunk[0] = {np.round(last_chunk[0], 6)}")
            print(f"  current state = {np.round(state, 6)}")

        # ── Branch B: send next cached action ────────────────────────────────
        else:
            action = last_chunk[action_index]
            send_command(piper, action[:6], float(action[6]))

            action_index += 1
            step += 1

        if AUTO_STOP_ENABLED:
            # Check current state against the observed rest state
            last_state = read_state(piper)
            # state_delta = np.abs(last_state - REST_STATE)
            is_resting = np.all(last_state <= REST_STATE_EPS)
            print(stable_steps)

            if is_resting:
                stable_steps += 1
            else:
                stable_steps = 0

            if stable_steps >= REST_STEPS_REQUIRED and step > 250:
                print("Auto-stop: reached rest state.")
                break

        # ── Maintain CONTROL_HZ ───────────────────────────────────────────────
        elapsed   = time.perf_counter() - t0
        remaining = CONTROL_DT - elapsed
        if remaining > 0:
            time.sleep(remaining)

        

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
