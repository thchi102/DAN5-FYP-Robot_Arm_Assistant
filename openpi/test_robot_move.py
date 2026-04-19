#!/usr/bin/env python3
"""Closed-loop VLA inference on the Piper arm with live camera display.

Differences vs test_robot_move.py:
  - Always grabs/display frames every control tick (no UI stutter).
  - Uses latest frames for inference (reduces stale buffered frames).
"""

import argparse
import threading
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

CAMERA_FRONT  = "/dev/video12"
CAMERA_WRIST  = "/dev/video6"

#TASK          = "Grab the bottle and put it into the box"
#TASK = "Put the paper balls into the box to clean up the table"
#TASK = "Take the brown coffee bottle and put it in the hand"
# How many actions from each 20-step chunk to execute before re-inferring.
#TASK = "Pick up the brown coffee bottle with the white cap located in the left of the table and place it into the open human hand."
#TASK = "Pick up the cup and put it into the box."
#TASK = "Take the brown coffee bottle and put it in the hand"
#TASK = "Bring me the brown coffee bottle."
#TASK = "Pick up the blue oreo and put it in the hand."
#TASK = "Put the red screwdriver into my hand."
TASK = "Put the paper balls into the box to clean the table."
#TASK = "Take the blue Oreo and put it in the hand."
#TASK = "Pick up the blue package of Oreo cookies lying in the right of the white table and place it into the open human hand on the left." # GOOD 
ACTIONS_TO_EXECUTE = 32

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

# Annotation grid overlay on front camera
GRID_ROWS = 3
GRID_COLS = 3
GRID_TOP_LEFT = (310, 310)      # (x, y) start position of the grid in the front camera window
GRID_SIZE = (600, 360)         # (width, height) of the full grid in pixels
GRID_COLOR = (0, 255, 0)       # BGR green
GRID_THICKNESS = 5             # line thickness in pixels
RECORDING_PREFIX = "combined_camera_record"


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

class ThreadedCamera:
    """Continuously read the latest frame in a background thread."""

    def __init__(self, src, name="Camera"):
        self.name = name
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.ret = False
        self.frame = None
        self.running = True

        if self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.ret = True
                self.frame = frame.copy()

        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = True
                    self.frame = frame.copy()
            else:
                time.sleep(0.01)

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        with self.lock:
            if self.frame is None:
                return self.ret, None
            return self.ret, self.frame.copy()

    def get(self, prop_id):
        return self.cap.get(prop_id)

    def set(self, prop_id, value):
        return self.cap.set(prop_id, value)

    def release(self):
        self.running = False
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()

def capture_latest_images(front_cap, wrist_cap):
    """Grab the latest 224×224 RGB frame from each camera and the raw BGR frames.

    Returns (front_img, wrist_img, front_bgr, wrist_bgr) or (None, None, None, None).
    """
    ret_f, frame_f = front_cap.read()
    ret_w, frame_w = wrist_cap.read()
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


def draw_annotation_grid(frame: np.ndarray) -> np.ndarray:
    """Draw a configurable annotation grid on the front camera frame."""
    display = frame.copy()
    frame_h, frame_w = display.shape[:2]

    start_x, start_y = GRID_TOP_LEFT
    grid_w, grid_h = GRID_SIZE

    start_x = max(0, min(start_x, frame_w - 1))
    start_y = max(0, min(start_y, frame_h - 1))
    end_x = max(start_x + 1, min(start_x + grid_w, frame_w))
    end_y = max(start_y + 1, min(start_y + grid_h, frame_h))

    cv2.rectangle(display, (start_x, start_y), (end_x, end_y), GRID_COLOR, GRID_THICKNESS)

    cell_w = (end_x - start_x) / GRID_COLS
    cell_h = (end_y - start_y) / GRID_ROWS

    for i in range(1, GRID_COLS):
        x = int(round(start_x + i * cell_w))
        cv2.line(display, (x, start_y), (x, end_y), GRID_COLOR, GRID_THICKNESS)

    for i in range(1, GRID_ROWS):
        y = int(round(start_y + i * cell_h))
        cv2.line(display, (start_x, y), (end_x, y), GRID_COLOR, GRID_THICKNESS)

    return display


def build_recording_frame(front_frame: np.ndarray, wrist_frame: np.ndarray) -> np.ndarray:
    """Combine front and wrist frames into one side-by-side video frame."""
    front_h = front_frame.shape[0]
    wrist_h, wrist_w = wrist_frame.shape[:2]

    if wrist_h != front_h:
        resized_wrist_w = int(wrist_w * (front_h / wrist_h)) if wrist_h > 0 else wrist_w
        wrist_frame = cv2.resize(wrist_frame, (resized_wrist_w, front_h))

    return np.hstack((front_frame, wrist_frame))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Closed-loop VLA inference on the Piper arm.")
    parser.add_argument("--record", choices=["true", "false"], default="false", help="Record and output as a video (true/false)")
    args = parser.parse_args()
    
    is_recording = args.record.lower() == "true"

    print("Connecting to Piper …")
    piper = C_PiperInterface_V2(CAN_PORT)
    piper.ConnectPort()
    while not piper.EnablePiper():
        time.sleep(0.01)
    print("Piper enabled.")

    piper.GripperCtrl(0, 1000, 0x01, 0)
    time.sleep(1.0)

    front_cap = ThreadedCamera(CAMERA_FRONT, name="Front camera")
    wrist_cap = ThreadedCamera(CAMERA_WRIST, name="Wrist camera")

    if not front_cap.isOpened():
        raise RuntimeError(f"Cannot open front camera at {CAMERA_FRONT}")
    if not wrist_cap.isOpened():
        raise RuntimeError(f"Cannot open wrist camera at {CAMERA_WRIST}")

    video_out = None
    
    import signal
    import sys
    def signal_handler(sig, frame):
        print('\nCtrl+C detected! Saving video...')
        if video_out is not None:
            video_out.release()
            print("Video recording saved.")
        front_cap.release()
        wrist_cap.release()
        cv2.destroyAllWindows()
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)

    if is_recording:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        h_f = int(front_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w_f = int(front_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        w_w = int(wrist_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_w = int(wrist_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        new_w_w = int(w_w * (h_f / h_w)) if h_w > 0 else w_w
        out_width = w_f + new_w_w
        out_height = h_f
        
        output_path = f"{RECORDING_PREFIX}_{timestamp}.mp4"
        video_out = cv2.VideoWriter(output_path, fourcc, CONTROL_HZ, (out_width, out_height))
        print(f"Recording combined front+wrist video to {output_path}")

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

        front_display = draw_annotation_grid(front_bgr)
        cv2.imshow("Front camera", front_display)
        cv2.imshow("Wrist camera", wrist_bgr)

        if is_recording and video_out is not None:
            combined = build_recording_frame(front_display, wrist_bgr)
            video_out.write(combined)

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

    if video_out is not None:
        video_out.release()
        print("Video recording saved.")

    front_cap.release()
    wrist_cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
