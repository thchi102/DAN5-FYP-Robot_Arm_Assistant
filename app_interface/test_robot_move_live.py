#!/usr/bin/env python3
"""Closed-loop VLA inference on the Piper arm with live camera display.

Differences vs test_robot_move.py:
  - Always grabs/display frames every control tick (no UI stutter).
  - Uses latest frames for inference (reduces stale buffered frames).
"""

import time
import threading

import cv2
import numpy as np
from piper_sdk import C_PiperInterface_V2

from openpi_client import image_tools
from openpi_client import websocket_client_policy


class ThreadedCamera:
    """Continuouslyreads frames in a background thread to prevent buffer lag."""
    def __init__(self, src, name="Camera"):
        self.name = name
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.ret = False
        self.frame = None
        self.timestamp = 0.0
        if self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.ret = ret
                self.frame = frame.copy()
                self.timestamp = time.time()
        self.running = True
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            ts = time.time()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame.copy()
                    self.timestamp = ts
            else:
                time.sleep(0.01)

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        with self.lock:
            return self.ret, (self.frame.copy() if self.frame is not None else None), self.timestamp

    def release(self):
        self.running = False
        # Wait for the thread to cleanly exit its read loop before releasing the underling C++ object
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        try:
            self.cap.release()
        except Exception:
            pass


class RobotVLAController:
    """Closed-loop VLA inference on the Piper arm with live camera display."""

    def __init__(
        self,
        can_port="can_follower",
        policy_host="localhost",
        policy_port=8000,
        camera_front="/dev/video12",
        camera_wrist="/dev/video6",
        control_hz=20,
        actions_to_execute=20,
        max_steps=1000,
    ):
        self.can_port = can_port
        self.policy_host = policy_host
        self.policy_port = policy_port
        self.camera_front = camera_front
        self.camera_wrist = camera_wrist

        self.actions_to_execute = actions_to_execute
        self.control_hz = control_hz
        self.control_dt = 1.0 / self.control_hz
        self.max_steps = max_steps

        # SDK unit: joint angles are sent/received as millidegrees (0.001°)
        self.joint_factor = 57324.840764  # millidegrees ↔ radians

        # Gripper: GripperCtrl() expects micrometres; training data uses metres.
        self.gripper_factor = 1_000_000  # metres ↔ micrometres
        self.gripper_min_m = 0.0
        self.gripper_max_m = 0.08

        # Auto-stop heuristic
        self.auto_stop_enabled = True
        self.rest_state_eps = np.array(
            [0.01, 0.01, 0.01, 0.01, 0.35, 0.02, 0.0003], dtype=np.float32
        )
        self.rest_steps_required = 25  # ~1.25s at 20Hz

        # Camera buffering control
        self.grab_flushes = 10

    # ── Robot helpers ─────────────────────────────────────────────────────────────

    def read_state(self, piper) -> np.ndarray:
        """Return current arm state as a (7,) float32 array matching training data units."""
        arm = piper.GetArmJointMsgs()
        gripper = piper.GetArmGripperMsgs()

        js = arm.joint_state
        raw_joints = np.array(
            [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6],
            dtype=np.float64,
        )
        raw_gripper = float(gripper.gripper_state.grippers_angle)

        joints_rad = raw_joints / self.joint_factor
        gripper_m = raw_gripper / self.gripper_factor
        return np.append(joints_rad, gripper_m).astype(np.float32)

    def send_command(self, piper, target_joints_rad: np.ndarray, gripper_m: float) -> None:
        """Send an absolute joint position + gripper command to the robot."""
        j = [round(float(a) * self.joint_factor) for a in target_joints_rad]
        g = abs(round(np.clip(gripper_m, self.gripper_min_m, self.gripper_max_m) * self.gripper_factor))

        piper.MotionCtrl_2(0x01, 0x01, 50, 0x00)
        piper.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])
        piper.GripperCtrl(g, 500, 0x01, 0)

    # ── Camera helpers ────────────────────────────────────────────────────────────

    def capture_latest_images(self, front_cap, wrist_cap):
        """Grab the latest 224×224 RGB frame from each camera and the raw BGR frames."""
        ret_f, frame_f, ts_f = front_cap.read()
        ret_w, frame_w, ts_w = wrist_cap.read()

        if not ret_f or not ret_w:
            return None, None, None, None

        sys_ts = time.time()
        print(f"[Camera] Sys TS: {sys_ts:.3f} | Front TS: {ts_f:.3f}, Wrist TS: {ts_w:.3f} | diff (F-sys): {sys_ts - ts_f:.3f}s, diff (W-sys): {sys_ts - ts_w:.3f}s")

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

    def execute_task(self, task: str, existing_piper=None):
        """Execute a VLA task through the websocket policy server."""
        if existing_piper is not None:
            piper = existing_piper
            print("Using existing Piper connection.")
        else:
            print("Connecting to Piper …")
            piper = C_PiperInterface_V2(self.can_port)
            piper.ConnectPort()
            while not piper.EnablePiper():
                time.sleep(0.01)
            print("Piper enabled.")

        piper.GripperCtrl(0, 1000, 0x01, 0)
        time.sleep(1.0)

        front_cap = ThreadedCamera(self.camera_front)
        wrist_cap = ThreadedCamera(self.camera_wrist)

        if not front_cap.isOpened():
            raise RuntimeError(f"Cannot open front camera at {self.camera_front}")
        if not wrist_cap.isOpened():
            raise RuntimeError(f"Cannot open wrist camera at {self.camera_wrist}")

        print(f"Connecting to policy server at {self.policy_host}:{self.policy_port} …")
        client = websocket_client_policy.WebsocketClientPolicy(
            host=self.policy_host, port=self.policy_port
        )

        print(f"\nReady. Task: '{task}'")
        print("Starting execution...\n")

        step = 0
        last_chunk = None
        action_index = 0
        pred_times = []
        stable_steps = 0
        last_action = None
        last_state = None

        while step < self.max_steps:  # safety max steps
            t0 = time.perf_counter()

            # Always capture latest frames and display
            front_img, wrist_img, front_bgr, wrist_bgr = self.capture_latest_images(front_cap, wrist_cap)
            if front_img is None:
                print(f"Step {step:3d}: camera read failed, skipping.")
                time.sleep(self.control_dt)
                continue

            cv2.imshow("Front camera", front_bgr)
            cv2.imshow("Wrist camera", wrist_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Quit requested.")
                break

            # ── Branch A: run inference (chunk exhausted or first iteration) ──────
            if last_chunk is None or action_index >= min(self.actions_to_execute, len(last_chunk)):
                state = self.read_state(piper)

                obs = {
                    "images": {"front": front_img, "wrist": wrist_img},
                    "state": state,
                    "prompt": task,
                }

                t_pred = time.perf_counter()
                result = client.infer(obs)
                t_pred = time.perf_counter() - t_pred

                pred_times = (pred_times + [t_pred])[-10:]

                last_chunk = np.array(result["actions"])  # (20, 7)
                action_index = 0

                print(
                    f"\nStep {step:3d} | infer {t_pred:.3f}s "
                    f"(avg {np.mean(pred_times):.3f}s) | "
                    f"will execute {min(self.actions_to_execute, len(last_chunk))} actions"
                )
                print(f"  chunk[0] = {np.round(last_chunk[0], 6)}")
                print(f"  current state = {np.round(state, 6)}")

            # ── Branch B: send next cached action ────────────────────────────────
            else:
                action = last_chunk[action_index]
                self.send_command(piper, action[:6], float(action[6]))

                action_index += 1
                step += 1

            if self.auto_stop_enabled:
                # Check current state against the observed rest state
                last_state = self.read_state(piper)
                is_resting = np.all(last_state <= self.rest_state_eps)
                
                if is_resting:
                    stable_steps += 1
                else:
                    stable_steps = 0

                if stable_steps >= self.rest_steps_required and step > 250:
                    print("Auto-stop: reached rest state.")
                    break

            # ── Maintain CONTROL_HZ ───────────────────────────────────────────────
            elapsed = time.perf_counter() - t0
            remaining = self.control_dt - elapsed
            if remaining > 0:
                time.sleep(remaining)

        cv2.destroyAllWindows()
        front_cap.release()
        wrist_cap.release()


if __name__ == "__main__":
    TASK = "Pick up the bottle and place it into the cardboard box"
    controller = RobotVLAController()
    # To run without requiring enter press (since it's meant to be class-driven now),
    # the execute_task function proceeds directly. 
    # Warning logic moved if needed, or caller handles it.
    controller.execute_task(TASK)
