# import socket
# import json
# import time
# import os
# import rclpy
# from rclpy.node import Node
# from sensor_msgs.msg import JointState
# import numpy as np
# # Initialize ROS2
# rclpy.init()
# node = Node('piper_arm_server')
# publisher = node.create_publisher(JointState, 'follower_joint_ctrl_single', 10)
# def execute_movement(movement_name):
#     filename = f"{movement_name}.json"
#     if not os.path.exists(filename):
#         print(f"Unknown movement file: {filename}")
#         return False
#     try:
#         with open(filename, 'r') as f:
#             sequence = json.load(f)
#     except Exception as e:
#         print(f"Error loading movement file {filename}: {e}")
#         return False
#     print(f"Executing movement: {movement_name} with {len(sequence)} steps")
#     joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper']
#     for positions in sequence:
#         msg = JointState()
#         msg.header.stamp = node.get_clock().now().to_msg()
#         msg.name = joint_names
#         # Ensure positions is a numpy array for processing
#         joint_positions = np.array(positions)
#         # Clip or pad data length to match joint_names length (7)
#         if len(joint_positions) < len(joint_names):
#             joint_positions = np.pad(joint_positions, (0, len(joint_names) - len(joint_positions)), 'constant')
#         elif len(joint_positions) > len(joint_names):
#             joint_positions = joint_positions[:len(joint_names)]
#         msg.position = joint_positions.tolist()
#         publisher.publish(msg)
#         # Publish rate: 10Hz (0.1s) to match replay.py
#         time.sleep(0.1) 
#     return True
# # Create a socket
# server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
# server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
# # Bind to all interfaces on port 8082
# server_socket.bind(('0.0.0.0', 8082))
# # Listen for incoming connections
# server_socket.listen(5)
# print("Server listening on port 8082...")
# # Keep the server running
# try:
#     while True:
#         # Accept a connection
#         client_socket, client_address = server_socket.accept()
#         print(f"Connection from {client_address}")
#         try:
#             # Receive data
#             data = client_socket.recv(1024).decode().strip()
#             print(f"Received: {data}")
#             if data:
#                 # Execute the movement
#                 if execute_movement(data):
#                     client_socket.send("success".encode())
#                 else:
#                     client_socket.send("unknown movement".encode())
#             else:
#                  client_socket.send("empty request".encode())
#         except Exception as e:
#             print(f"Error handling client: {e}")
#         finally:
#             # Close client connection
#             client_socket.close()
#             print("Connection closed, waiting for next client...")
# except KeyboardInterrupt:
#     print("\nServer shutting down...")
#     node.destroy_node()
#     rclpy.shutdown()
#     server_socket.close()

import socket
import json
import time
import os
import numpy as np
from piper_sdk import C_PiperInterface

# Initialize Piper arm
piper = C_PiperInterface("can_follower")
piper.ConnectPort()
piper.EnableArm(7)  # Enable all joints + gripper
time.sleep(3)  # Wait for arm to be ready
print("Piper arm enabled (waited 3s).")

# Verify arm is enabled
enable_flag = False
timeout = 5
start_time = time.time()
while not enable_flag and time.time() - start_time < timeout:
    try:
        arm_status = piper.GetArmLowSpdInfoMsgs()
        foc = arm_status.motor_1.foc_status
        # Try to find the correct attribute
        # Common alternatives: foc_status, status, enable_flag
        attrs = [a for a in dir(foc) if not a.startswith('_')]
        print(f"FOC_Status attributes: {attrs}")
        # Check if any status attribute equals 1
        for attr in attrs:
            val = getattr(foc, attr)
            print(f"  {attr} = {val}")
        enable_flag = True  # Break after printing, then fix accordingly
    except Exception as e:
        print(f"Error checking status: {e}")
    time.sleep(0.1)

if enable_flag:
    print("Piper arm enabled successfully.")
else:
    print("Warning: Piper arm may not be fully enabled.")


def rad_to_piper(rad_value):
    """Convert radians to Piper arm units (0.001 degree)."""
    degrees = np.degrees(rad_value)
    return int(degrees * 1000)


def gripper_rad_to_piper(rad_value):
    """Convert gripper radian value to Piper gripper units (0.001 mm, range 0~70000)."""
    # Map gripper value: adjust this based on your recorded data range
    # Typical gripper range: 0 (closed) to 70000 (fully open) in 0.001mm
    # If your recordings use radians, map accordingly
    gripper_um = int(abs(rad_value) * 70000 / 0.07)  # Adjust divisor to your data
    return max(0, min(70000, gripper_um))


def execute_movement(movement_name):
    filename = f"{movement_name}.json"
    if not os.path.exists(filename):
        print(f"Unknown movement file: {filename}")
        return False

    try:
        with open(filename, 'r') as f:
            sequence = json.load(f)
    except Exception as e:
        print(f"Error loading movement file {filename}: {e}")
        return False

    print(f"Executing movement: {movement_name} with {len(sequence)} steps")

    for positions in sequence:
        joint_positions = np.array(positions)

        # Pad or clip to 7 values (6 joints + 1 gripper)
        if len(joint_positions) < 7:
            joint_positions = np.pad(joint_positions, (0, 7 - len(joint_positions)), 'constant')
        elif len(joint_positions) > 7:
            joint_positions = joint_positions[:7]

        # Convert joint angles from radians to Piper units (0.001 degree)
        j1 = rad_to_piper(joint_positions[0])
        j2 = rad_to_piper(joint_positions[1])
        j3 = rad_to_piper(joint_positions[2])
        j4 = rad_to_piper(joint_positions[3])
        j5 = rad_to_piper(joint_positions[4])
        j6 = rad_to_piper(joint_positions[5])
        gripper = gripper_rad_to_piper(joint_positions[6])

        # Send joint command to the arm
        piper.MotionCtrl_2(0x01, 0x01, 50)  # Joint motion mode, speed factor
        piper.JointCtrl(j1, j2, j3, j4, j5, j6)
        piper.GripperCtrl(abs(gripper), 1000, 0x01, 0)  # position, speed, enable, zero

        # Publish rate: 10Hz to match original
        time.sleep(0.1)

    return True


# Create a socket
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

# Bind to all interfaces on port 8082
server_socket.bind(('0.0.0.0', 8082))

# Listen for incoming connections
server_socket.listen(5)
print("Server listening on port 8082...")

# Keep the server running
try:
    while True:
        client_socket, client_address = server_socket.accept()
        print(f"Connection from {client_address}")

        try:
            data = client_socket.recv(1024).decode().strip()
            print(f"Received: {data}")

            if data:
                if execute_movement(data):
                    client_socket.send("success".encode())
                else:
                    client_socket.send("unknown movement".encode())
            else:
                client_socket.send("empty request".encode())

        except Exception as e:
            print(f"Error handling client: {e}")
        finally:
            client_socket.close()
            print("Connection closed, waiting for next client...")

except KeyboardInterrupt:
    print("\nServer shutting down...")
    piper.DisableArm(7)
    server_socket.close()
