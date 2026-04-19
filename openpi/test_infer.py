from openpi_client import image_tools
from openpi_client import websocket_client_policy
import cv2
import numpy as np

# Initialize the policy client.
client = websocket_client_policy.WebsocketClientPolicy(host="localhost", port=8000)

steps = 10

# Open cameras using device paths.
front = cv2.VideoCapture("/dev/video2")
wrist = cv2.VideoCapture("/dev/video9")

if not front.isOpened():
    raise RuntimeError("Cannot open front camera at /dev/video2")
if not wrist.isOpened():
    raise RuntimeError("Cannot open wrist camera at /dev/video9")

# Flush a few frames so the camera sensor stabilises before use.
for _ in range(5):
    front.read()
    wrist.read()

dummy_state = np.zeros(7, dtype=np.float32)  # 6 joints + 1 gripper
task_instruction = "pick up the yellow cube and place it in the box"

for step in range(steps):
    # Read frames from cameras.
    ret_front, front_frame = front.read()
    ret_wrist, wrist_frame = wrist.read()

    if not ret_front or not ret_wrist:
        print(f"Step {step}: Failed to read from camera, skipping.")
        continue

    # OpenCV reads BGR, convert to RGB.
    front_img = cv2.cvtColor(front_frame, cv2.COLOR_BGR2RGB)
    wrist_img = cv2.cvtColor(wrist_frame, cv2.COLOR_BGR2RGB)

    # Build observation dict with keys matching PiperInputs.
    observation = {
        "images": {
            "front": image_tools.convert_to_uint8(
                image_tools.resize_with_pad(front_img, 224, 224)
            ),
            "wrist": image_tools.convert_to_uint8(
                image_tools.resize_with_pad(wrist_img, 224, 224)
            ),
        },
        "state": dummy_state,
        "prompt": task_instruction,
    }

    # Run inference and print the action chunk.
    result = client.infer(observation)
    action_chunk = np.array(result["actions"])

    print(f"\n--- Step {step} ---")
    print(f"Action chunk shape: {action_chunk.shape}")
    print(f"Action chunk:\n{action_chunk}")

# Clean up.
front.release()
wrist.release()
print("\nDone.")