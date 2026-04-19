"""
combined_server.py
==================
Unified TCP server that routes requests to either:
  1. Predefined movement playback  — if a matching <name>.json exists
  2. Closed-loop VLA inference     — if the request starts with "vla:" or no JSON is found

Protocol (port 8082, plain TCP):
  - "<movement_name>"            → play back <movement_name>.json
  - "vla:<instruction>"          → run VLA closed-loop for <instruction>
  - "<anything without .json>"   → also routed to VLA as a natural-language instruction

Dependencies:
  - piper_sdk      (Piper arm SDK)
  - openpi_client  (VLA WebSocket client, from openpi/packages/openpi-client)
  - numpy

Run order:
  1. Start the VLA model server:  python openpi/scripts/serve_policy.py --port 8000 ...
  2. Start this combined server:  python combined_server.py
"""

import json
import logging
import os
import socket
import time

import cv2
import numpy as np
from test_robot_move_live import RobotVLAController

# ─── Piper arm SDK ────────────────────────────────────────────────────────────
from piper_sdk import C_PiperInterface

# ─── VLA WebSocket client (openpi) ───────────────────────────────────────────
# Make sure openpi/packages/openpi-client is installed or on PYTHONPATH
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8082

VLA_HOST = "localhost"   # Host where serve_policy.py is running
VLA_PORT = 8000          # Port where serve_policy.py is listening

# Number of closed-loop steps for a single VLA invocation
VLA_NUM_STEPS = 2000

# Action chunk: how many steps to execute from each VLA inference before re-querying
ACTION_CHUNK_EXECUTE = 24   # Matches live test: execute chunk actions before re-querying

CAMERA_FRONT  = "/dev/video12"
CAMERA_WRIST  = "/dev/video6"

# Cameras for VLA observations (same defaults used in test_robot_move_live.py)
# CAMERA_FRONT = os.getenv("CAMERA_FRONT", "/dev/video12")
# CAMERA_WRIST = os.getenv("CAMERA_WRIST", "/dev/video6")
GRAB_FLUSHES = 5  # Increased from 2 to clear more stale/incomplete buffer frames
CAMERA_WARMUP_SECONDS = float(os.getenv("CAMERA_WARMUP_SECONDS", "3.0"))  # Increased from 1.5 to 3.0
CAMERA_INIT_RETRIES = int(os.getenv("CAMERA_INIT_RETRIES", "10"))
CAMERA_INIT_RETRY_DELAY_S = float(os.getenv("CAMERA_INIT_RETRY_DELAY_S", "1.0"))

# Piper arm CAN interface name
PIPER_CAN = "can_follower"

# Unit conversion (aligned with test_robot_move_live.py)
JOINT_FACTOR = 57324.840764  # millidegrees ↔ radians
GRIPPER_FACTOR = 1_000_000   # metres ↔ micrometres
GRIPPER_MIN_M = 0.0
GRIPPER_MAX_M = 0.08

# Movement JSON files are looked up relative to this directory
MOVEMENT_DIR = os.path.dirname(os.path.abspath(__file__))

# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL RESOURCES (Stateful)
# ═══════════════════════════════════════════════════════════════════════════════
_front_cap: cv2.VideoCapture | None = None
_wrist_cap: cv2.VideoCapture | None = None


def get_cameras() -> tuple[cv2.VideoCapture | None, cv2.VideoCapture | None]:
    """Retrieve already initialized cameras or return None if failed."""
    global _front_cap, _wrist_cap
    return _front_cap, _wrist_cap


# ═══════════════════════════════════════════════════════════════════════════════
# PIPER ARM SETUP
# ═══════════════════════════════════════════════════════════════════════════════
logger.info("Initialising Piper arm...")
piper = C_PiperInterface(PIPER_CAN)
piper.ConnectPort()
piper.EnableArm(7)
time.sleep(3)
logger.info("Piper arm enabled.")


# ═══════════════════════════════════════════════════════════════════════════════
# VLA CLIENT  (lazy — connects on first use)
# ═══════════════════════════════════════════════════════════════════════════════
_vla_client: _websocket_client_policy.WebsocketClientPolicy | None = None


def get_vla_client() -> _websocket_client_policy.WebsocketClientPolicy:
    global _vla_client
    if _vla_client is None:
        logger.info(f"Connecting to VLA server ws://{VLA_HOST}:{VLA_PORT} ...")
        _vla_client = _websocket_client_policy.WebsocketClientPolicy(
            host=VLA_HOST, port=VLA_PORT
        )
        logger.info("VLA client connected.")
    return _vla_client


# ═══════════════════════════════════════════════════════════════════════════════
# UNIT CONVERSION  (radians ↔ Piper SDK units)
# ═══════════════════════════════════════════════════════════════════════════════
def rad_to_piper(rad: float) -> int:
    """Convert radians → Piper joint units (millidegrees)."""
    return int(round(float(rad) * JOINT_FACTOR))


def gripper_m_to_piper(gripper_m: float) -> int:
    """Convert gripper metres → Piper gripper units (micrometres)."""
    clipped = float(np.clip(gripper_m, GRIPPER_MIN_M, GRIPPER_MAX_M))
    return int(round(clipped * GRIPPER_FACTOR))


def piper_to_rad(piper_units: int) -> float:
    """Convert Piper joint units (millidegrees) → radians."""
    return float(piper_units) / JOINT_FACTOR


# ═══════════════════════════════════════════════════════════════════════════════
# JOINT STATE FEEDBACK
# ═══════════════════════════════════════════════════════════════════════════════
def _joint_value(value: object) -> int:
    """Return joint value whether SDK provides int or object with .joint_angle."""
    return int(getattr(value, "joint_angle", value))


def _gripper_value(value: object) -> int:
    """Return gripper value whether SDK provides int or object with .grippers_angle."""
    return int(getattr(value, "grippers_angle", value))


def get_joint_state() -> np.ndarray:
    """
    Read the current 7-DOF state [j1..j6, gripper] from the Piper arm.
    Falls back to zeros if the SDK call fails.
    """
    try:
        msg = piper.GetArmJointMsgs()
        js = msg.joint_state
        joints_raw = [
            _joint_value(js.joint_1),
            _joint_value(js.joint_2),
            _joint_value(js.joint_3),
            _joint_value(js.joint_4),
            _joint_value(js.joint_5),
            _joint_value(js.joint_6),
        ]
        joints_rad = np.array([piper_to_rad(v) for v in joints_raw], dtype=np.float64)

        gripper_msg = piper.GetArmGripperMsgs()
        # Gripper angle is in micrometres; normalise to metres (training format)
        gripper_um = _gripper_value(gripper_msg.gripper_state)
        gripper_m = gripper_um / GRIPPER_FACTOR
        return np.append(joints_rad, gripper_m)
    except Exception as exc:
        logger.warning(f"Joint state read failed ({exc}). Using zeros.")
        return np.zeros(7, dtype=np.float64)


# ═══════════════════════════════════════════════════════════════════════════════
# ARM COMMAND
# ═══════════════════════════════════════════════════════════════════════════════
def send_action(action: np.ndarray) -> None:
    """Send a 7-DOF action vector [j1..j6, gripper] to the Piper arm."""
    j1, j2, j3, j4, j5, j6 = (rad_to_piper(action[i]) for i in range(6))
    gripper = gripper_m_to_piper(float(action[6]))
    # SDK variants accept either 3 or 4 args
    try:
        piper.MotionCtrl_2(0x01, 0x01, 50, 0x00)  # joint mode, speed 50%
    except TypeError:
        piper.MotionCtrl_2(0x01, 0x01, 50)
    piper.JointCtrl(j1, j2, j3, j4, j5, j6)
    piper.GripperCtrl(abs(gripper), 500, 0x01, 0)


def init_cameras() -> tuple[cv2.VideoCapture | None, cv2.VideoCapture | None]:
    """
    Open and warm up front/wrist cameras globally.
    Should be called during server startup to avoid delay during first inference.
    """
    global _front_cap, _wrist_cap
    
    # Close existing if re-initializing
    if _front_cap: _front_cap.release()
    if _wrist_cap: _wrist_cap.release()

    _front_cap = None
    _wrist_cap = None

    front_cap = None
    wrist_cap = None

    for attempt in range(1, CAMERA_INIT_RETRIES + 1):
        front_cap = cv2.VideoCapture(CAMERA_FRONT)
        wrist_cap = cv2.VideoCapture(CAMERA_WRIST)

        if front_cap.isOpened() and wrist_cap.isOpened():
            logger.info(f"Both cameras opened on attempt {attempt}/{CAMERA_INIT_RETRIES}.")
            _front_cap = front_cap
            _wrist_cap = wrist_cap
            break

        logger.warning(
            f"Camera open attempt {attempt}/{CAMERA_INIT_RETRIES} failed "
            f"(front={CAMERA_FRONT}, wrist={CAMERA_WRIST})."
        )
        try:
            front_cap.release()
        except Exception: pass
        try:
            wrist_cap.release()
        except Exception: pass

        front_cap = None
        wrist_cap = None
        time.sleep(CAMERA_INIT_RETRY_DELAY_S)

    if _front_cap is None or _wrist_cap is None:
        logger.error(
            f"Failed to initialise both cameras after {CAMERA_INIT_RETRIES} attempts "
            f"(front={CAMERA_FRONT}, wrist={CAMERA_WRIST})."
        )
        return None, None

    # Reduce buffering if backend supports it
    _front_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    _wrist_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    logger.info(f"Warming up cameras for {CAMERA_WARMUP_SECONDS:.1f}s...")
    time.sleep(CAMERA_WARMUP_SECONDS)
    
    # Extensive pre-grab to ensure the decoder/pipeline is fully primed with data
    logger.info("Priming camera decoders...")
    for i in range(20):
        _front_cap.grab()
        _wrist_cap.grab()
        if i % 10 == 0:
            # Occasional read to actually clear the frame buffer fully
            _front_cap.read()
            _wrist_cap.read()

    return _front_cap, _wrist_cap


def capture_latest_images(
    front_cap: cv2.VideoCapture,
    wrist_cap: cv2.VideoCapture,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Capture latest RGB 224×224 images for front/wrist cameras."""
    for _ in range(GRAB_FLUSHES):
        front_cap.grab()
        wrist_cap.grab()

    ret_f, frame_f = front_cap.retrieve()
    ret_w, frame_w = wrist_cap.retrieve()
    if not ret_f or not ret_w:
        return None, None

    front_rgb = cv2.cvtColor(frame_f, cv2.COLOR_BGR2RGB)
    wrist_rgb = cv2.cvtColor(frame_w, cv2.COLOR_BGR2RGB)

    front_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(front_rgb, 224, 224))
    wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_rgb, 224, 224))
    return front_img, wrist_img


# ═══════════════════════════════════════════════════════════════════════════════
# HANDLER 1 — PREDEFINED MOVEMENT
# ═══════════════════════════════════════════════════════════════════════════════
def execute_movement(name: str) -> bool:
    """
    Load <name>.json and replay the stored joint sequence on the Piper arm.
    Each entry is a list of 7 floats in radians.
    """
    path = os.path.join(MOVEMENT_DIR, f"{name}.json")
    if not os.path.exists(path):
        logger.error(f"Movement file not found: {path}")
        return False
    try:
        with open(path) as f:
            sequence = json.load(f)
    except Exception as exc:
        logger.error(f"Failed to load {path}: {exc}")
        return False

    logger.info(f"▶ Playing '{name}' ({len(sequence)} steps)")
    for positions in sequence:
        action = np.array(positions, dtype=np.float64)
        # Pad / trim to exactly 7 values
        if len(action) < 7:
            action = np.pad(action, (0, 7 - len(action)))
        action = action[:7]
        send_action(action)
        time.sleep(0.1)   # 10 Hz playback to match recording rate

    logger.info(f"✓ Movement '{name}' completed")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# HANDLER 2 — CLOSED-LOOP VLA INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════
def execute_vla(instruction: str, num_steps: int = VLA_NUM_STEPS) -> bool:
    """
    Run the VLA model in a closed loop:
      for each step:
        1. Capture camera frame
        2. Read current joint state
        3. Query VLA server with {state, images, prompt}
        4. Execute the returned action chunk on the Piper arm

    The VLA server must be running (serve_policy.py) and loaded with the
    Piper-fine-tuned pi0 checkpoint.

    Observation format expected by PiperInputs (piper_policy.py):
      {
        "state": np.ndarray[7]          — [j1..j6, gripper] in radians
        "images": {
          "front": np.ndarray[224,224,3] uint8 RGB,
          "wrist": np.ndarray[224,224,3] uint8 RGB,
        },
        "prompt": str
      }

    Action format returned by PiperOutputs:
      { "actions": np.ndarray[action_horizon, 7] }  — absolute joint positions in radians
    """
    logger.info(f"🤖 Starting VLA inference | instruction='{instruction}' | steps={num_steps}")
    try:
        client = get_vla_client()
    except Exception as exc:
        logger.error(f"Cannot connect to VLA server: {exc}")
        return False

    # step         = 0
    # last_chunk   = None
    # action_index = 0
    # pred_times   = []
    # stable_steps = 0
    # last_action  = None
    # last_state   = None

    # while step < num_steps:
    #     t0 = time.perf_counter()

    #     # Always capture latest frames and display
    #     front_img, wrist_img, front_bgr, wrist_bgr = test_robot_move_live.capture_latest_images(_front_cap, _wrist_cap)
    #     if front_img is None:
    #         print(f"Step {step:3d}: camera read failed, skipping.")
    #         time.sleep(test_robot_move_live.CONTROL_DT)
    #         continue

    #     cv2.imshow("Front camera", front_bgr)
    #     cv2.imshow("Wrist camera", wrist_bgr)
    #     if cv2.waitKey(1) & 0xFF == ord("q"):
    #         print("Quit requested.")
    #         break

    #     # ── Branch A: run inference (chunk exhausted or first iteration) ──────
    #     if last_chunk is None or action_index >= min(test_robot_move_live.ACTIONS_TO_EXECUTE, len(last_chunk)):
    #         state = test_robot_move_live.read_state(piper)

    #         obs = {
    #             "images": {"front": front_img, "wrist": wrist_img},
    #             "state": state,
    #             "prompt": instruction,
    #         }

    #         t_pred = time.perf_counter()
    #         result = client.infer(obs)
    #         t_pred = time.perf_counter() - t_pred

    #         pred_times = (pred_times + [t_pred])[-10:]

    #         last_chunk   = np.array(result["actions"])  # (20, 7)
    #         action_index = 0

    #         print(
    #             f"\nStep {step:3d} | infer {t_pred:.3f}s "
    #             f"(avg {np.mean(pred_times):.3f}s) | "
    #             f"will execute {min(test_robot_move_live.ACTIONS_TO_EXECUTE, len(last_chunk))} actions"
    #         )
    #         print(f"  chunk[0] = {np.round(last_chunk[0], 6)}")
    #         print(f"  current state = {np.round(state, 6)}")

    #     # ── Branch B: send next cached action ────────────────────────────────
    #     else:
    #         action = last_chunk[action_index]
    #         test_robot_move_live.send_command(piper, action[:6], float(action[6]))

    #         action_index += 1
    #         step += 1

    #     if test_robot_move_live.AUTO_STOP_ENABLED:
    #         # Check current state against the observed rest state
    #         last_state = test_robot_move_live.read_state(piper)
    #         is_resting = np.all(last_state <= test_robot_move_live.REST_STATE_EPS)

    #         if is_resting:
    #             stable_steps += 1
    #         else:
    #             stable_steps = 0

    #         if stable_steps >= test_robot_move_live.REST_STEPS_REQUIRED and step > 250:
    #             logger.info("Auto-stop: reached rest state.")
    #             break

    #     # ── Maintain CONTROL_HZ ───────────────────────────────────────────────
    #     elapsed   = time.perf_counter() - t0
    #     remaining = test_robot_move_live.CONTROL_DT - elapsed
    #     if remaining > 0:
    #         time.sleep(remaining)

        

    # cv2.destroyAllWindows()
    controller = RobotVLAController(
        camera_front=CAMERA_FRONT,
        camera_wrist=CAMERA_WRIST,
        actions_to_execute=20
    )

    # Run the inference loop by passing the instruction and the existing global piper instance
    controller.execute_task(task=instruction, existing_piper=piper)

    logger.info("✓ VLA inference completed")
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# REQUEST ROUTER
# ═══════════════════════════════════════════════════════════════════════════════
def route_request(data: str) -> bool:
    """
    Route a request string to the appropriate handler:
      "vla:<instruction>"     → VLA closed-loop inference
      "<movement_name>"       → predefined JSON playback (if file exists)
      "<free-form text>"      → VLA inference (fallback)
    """
    if data.startswith("vla:"):
        instruction = data[4:].strip()
        return execute_vla(instruction)

    movement_path = os.path.join(MOVEMENT_DIR, f"{data}.json")
    if os.path.exists(movement_path):
        return execute_movement(data)

    # Treat as a natural-language instruction for the VLA model
    logger.info(f"No JSON found for '{data}' — routing to VLA inference")
    return execute_vla(data)


# ═══════════════════════════════════════════════════════════════════════════════
# TCP SOCKET SERVER
# ═══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((SERVER_HOST, SERVER_PORT))
    server_socket.listen(5)
    logger.info(f"Combined server listening on {SERVER_HOST}:{SERVER_PORT}")
    logger.info("  → '<movement_name>'    play predefined JSON sequence")
    logger.info("  → 'vla:<instruction>'  closed-loop VLA inference")

    try:
        while True:
            client_socket, client_address = server_socket.accept()
            logger.info(f"Connection from {client_address}")
            try:
                data = client_socket.recv(1024).decode().strip()
                logger.info(f"Received: '{data}'")
                if data:
                    success = route_request(data)
                    client_socket.send(b"success" if success else b"failed")
                else:
                    client_socket.send(b"empty request")
            except Exception as exc:
                logger.error(f"Error handling client: {exc}")
                try:
                    client_socket.send(b"error")
                except Exception:
                    pass
            finally:
                client_socket.close()
                logger.info("Connection closed, waiting for next client…")

    except KeyboardInterrupt:
        logger.info("Shutting down…")
    finally:
        piper.DisableArm(7)
        server_socket.close()
        logger.info("Server stopped.")


if __name__ == "__main__":
    main()
