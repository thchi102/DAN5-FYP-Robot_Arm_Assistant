import socket
import json
import time
import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import numpy as np
# Initialize ROS2
rclpy.init()
node = Node('piper_arm_server')
publisher = node.create_publisher(JointState, 'follower_joint_ctrl_single', 10)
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
    joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper']
    for positions in sequence:
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = joint_names
        # Ensure positions is a numpy array for processing
        joint_positions = np.array(positions)
        # Clip or pad data length to match joint_names length (7)
        if len(joint_positions) < len(joint_names):
            joint_positions = np.pad(joint_positions, (0, len(joint_names) - len(joint_positions)), 'constant')
        elif len(joint_positions) > len(joint_names):
            joint_positions = joint_positions[:len(joint_names)]
        msg.position = joint_positions.tolist()
        publisher.publish(msg)
        # Publish rate: 10Hz (0.1s) to match replay.py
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
        # Accept a connection
        client_socket, client_address = server_socket.accept()
        print(f"Connection from {client_address}")
        try:
            # Receive data
            data = client_socket.recv(1024).decode().strip()
            print(f"Received: {data}")
            if data:
                # Execute the movement
                if execute_movement(data):
                    client_socket.send("success".encode())
                else:
                    client_socket.send("unknown movement".encode())
            else:
                 client_socket.send("empty request".encode())
        except Exception as e:
            print(f"Error handling client: {e}")
        finally:
            # Close client connection
            client_socket.close()
            print("Connection closed, waiting for next client...")
except KeyboardInterrupt:
    print("\nServer shutting down...")
    node.destroy_node()
    rclpy.shutdown()
    server_socket.close()
