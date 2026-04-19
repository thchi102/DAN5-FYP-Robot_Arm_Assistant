#!/usr/bin/env python3
"""Closed-loop VLA with simulation-gate before real robot execution.

Flow per action chunk:
1) Infer action chunk from VLA
2) Send chunk to simulation socket server (Gazebo)
3) Wait for user approval
4) If approved, execute chunk on real robot arm
"""

import argparse
import json
import socket
import threading
import time

import cv2
import numpy as np
from piper_sdk import C_PiperInterface_V2

from openpi_client import image_tools
from openpi_client import websocket_client_policy

# ── Configuration ────────────────────────────────────────────────────────────
CAN_PORT = "can_follower"
POLICY_HOST = "localhost"
POLICY_PORT = 8000

SIM_SERVER_HOST = "127.0.0.1"
SIM_SERVER_PORT = 8080

CAMERA_FRONT = "/dev/video12"
CAMERA_WRIST = "/dev/video6"

TASK = "Put the paper balls into the box to clean the table."
STEPS_PER_SIM_DEFAULT = 128

CONTROL_HZ = 20
CONTROL_DT = 1.0 / CONTROL_HZ

JOINT_FACTOR = 57324.840764
GRIPPER_FACTOR = 1_000_000
GRIPPER_MIN_M = 0.0
GRIPPER_MAX_M = 0.08

AUTO_STOP_ENABLED = True
REST_STATE_EPS = np.array(
    [0.01, 0.01, 0.01, 0.01, 0.35, 0.02, 0.0003], dtype=np.float32
)
REST_STEPS_REQUIRED = 25


def read_state(piper) -> np.ndarray:
    arm = piper.GetArmJointMsgs()
    gripper = piper.GetArmGripperMsgs()

    js = arm.joint_state
    raw_joints = np.array(
        [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6],
        dtype=np.float64,
    )
    raw_gripper = float(gripper.gripper_state.grippers_angle)

    joints_rad = raw_joints / JOINT_FACTOR
    gripper_m = raw_gripper / GRIPPER_FACTOR
    return np.append(joints_rad, gripper_m).astype(np.float32)


def send_command(piper, target_joints_rad: np.ndarray, gripper_m: float) -> None:
    j = [round(float(a) * JOINT_FACTOR) for a in target_joints_rad]
    g = abs(round(np.clip(gripper_m, GRIPPER_MIN_M, GRIPPER_MAX_M) * GRIPPER_FACTOR))

    piper.MotionCtrl_2(0x01, 0x01, 50, 0x00)
    piper.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])
    piper.GripperCtrl(g, 500, 0x01, 0)


class ThreadedCamera:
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

    def release(self):
        self.running = False
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


class LivePreview:
    """Continuously renders camera frames in OpenCV windows."""

    def __init__(self, front_cap: ThreadedCamera, wrist_cap: ThreadedCamera):
        self.front_cap = front_cap
        self.wrist_cap = wrist_cap
        self.running = True
        self.quit_requested = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ret_f, frame_f = self.front_cap.read()
            ret_w, frame_w = self.wrist_cap.read()

            if ret_f and frame_f is not None:
                cv2.imshow("Front camera", frame_f)
            if ret_w and frame_w is not None:
                cv2.imshow("Wrist camera", frame_w)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self.quit_requested = True
                self.running = False
                break

            time.sleep(0.005)

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


def capture_latest_images(front_cap, wrist_cap):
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


def send_chunk_to_sim_server(
    actions: np.ndarray,
    host: str,
    port: int,
    per_step_sleep_s: float = 0.1,
    timeout_s: float = 300.0,
) -> tuple[bool, str]:
    payload = {
        "type": "joint_sequence",
        "positions": np.asarray(actions, dtype=np.float64).tolist(),
        "sleep_s": float(per_step_sleep_s),
    }

    try:
        with socket.create_connection((host, port), timeout=5.0) as sock:
            sock.settimeout(timeout_s)
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            reply = sock.recv(1024).decode("utf-8", errors="replace").strip()
        return reply.lower().startswith("success"), reply
    except Exception as exc:
        return False, f"error: {exc}"


def main():
    parser = argparse.ArgumentParser(description="VLA with simulation gate before real execution")
    parser.add_argument("--task", default=TASK, help="Natural-language task prompt")
    parser.add_argument("--sim-host", default=SIM_SERVER_HOST, help="Simulation server host")
    parser.add_argument("--sim-port", type=int, default=SIM_SERVER_PORT, help="Simulation server port")
    parser.add_argument(
        "--steps-per-sim",
        type=int,
        default=STEPS_PER_SIM_DEFAULT,
        help="How many action steps to simulate/approve as one chunk",
    )
    parser.add_argument("--auto-approve", action="store_true", help="Skip prompt and auto execute real robot after simulation")
    args = parser.parse_args()

    print("Connecting to Piper (real arm) …")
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

    preview = LivePreview(front_cap, wrist_cap)

    print(f"Connecting to policy server at {POLICY_HOST}:{POLICY_PORT} …")
    client = websocket_client_policy.WebsocketClientPolicy(host=POLICY_HOST, port=POLICY_PORT)

    input(
        f"\nReady. Task: '{args.task}'\n"
        "Flow: infer -> simulate in Gazebo -> approve -> real robot. Press Enter to start …\n"
    )

    step = 0
    pred_times = []
    stable_steps = 0

    try:
        while True:
            t0 = time.perf_counter()

            if preview.quit_requested:
                print("Quit requested.")
                break

            front_img, wrist_img, front_bgr, wrist_bgr = capture_latest_images(front_cap, wrist_cap)
            if front_img is None:
                print(f"Step {step:3d}: camera read failed, skipping.")
                time.sleep(CONTROL_DT)
                continue

            state = read_state(piper)
            obs = {
                "images": {"front": front_img, "wrist": wrist_img},
                "state": state,
                "prompt": args.task,
            }

            t_pred = time.perf_counter()
            result = client.infer(obs)
            t_pred = time.perf_counter() - t_pred
            pred_times = (pred_times + [t_pred])[-10:]

            chunk = np.array(result["actions"], dtype=np.float64)
            exec_chunk = chunk[: min(max(1, args.steps_per_sim), len(chunk))]

            print(
                f"\nStep {step:3d} | infer {t_pred:.3f}s "
                f"(avg {np.mean(pred_times):.3f}s) | chunk={len(exec_chunk)}"
            )
            print(f"  chunk[0] = {np.round(exec_chunk[0], 6)}")
            print("Simulating chunk in Gazebo …")

            sim_ok, sim_reply = send_chunk_to_sim_server(
                exec_chunk,
                host=args.sim_host,
                port=args.sim_port,
                per_step_sleep_s=0.1,
            )
            if not sim_ok:
                print(f"Simulation failed: {sim_reply}")
                user = input("Enter 'r' to retry, 'q' to quit, or anything else to continue next inference: ").strip().lower()
                if user == "q":
                    break
                continue

            print(f"Simulation complete: {sim_reply}")

            if not args.auto_approve:
                user = input("Press Enter to execute this chunk on REAL robot, 's' to skip, 'q' to quit: ").strip().lower()
                if user == "q":
                    break
                if user == "s":
                    continue

            for action in exec_chunk:
                send_command(piper, action[:6], float(action[6]))
                step += 1

                if AUTO_STOP_ENABLED:
                    last_state = read_state(piper)
                    is_resting = np.all(last_state <= REST_STATE_EPS)
                    stable_steps = stable_steps + 1 if is_resting else 0
                    if stable_steps >= REST_STEPS_REQUIRED and step > 250:
                        print("Auto-stop: reached rest state.")
                        raise KeyboardInterrupt

                elapsed = time.perf_counter() - t0
                remaining = CONTROL_DT - elapsed
                if remaining > 0:
                    time.sleep(remaining)
                t0 = time.perf_counter()

    except KeyboardInterrupt:
        print("Stopping loop …")
    finally:
        preview.stop()
        front_cap.release()
        wrist_cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
