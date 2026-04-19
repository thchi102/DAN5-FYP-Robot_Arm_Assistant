import socket
import json
import time
import os
import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

# Initialize ROS2
rclpy.init()
node = Node('piper_arm_server')
arm_publisher = node.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
gripper_publisher = node.create_publisher(JointTrajectory, '/gripper_controller/joint_trajectory', 10)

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
        # Arm message
        arm_msg = JointTrajectory()
        arm_msg.joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']

        arm_point = JointTrajectoryPoint()
        try:
             # Take first 6 joints for arm
             arm_point.positions = [float(p) for p in positions[:6]]
             arm_point.time_from_start = Duration(sec=1, nanosec=0)
             arm_msg.points = [arm_point]

             print(f"Publishing arm: {arm_point.positions}")
             arm_publisher.publish(arm_msg)
        except Exception as e:
             print(f"Error preparing/publishing arm message: {e}")

        # Gripper message (if 7th joint exists)
        if len(positions) >= 7:
            gripper_msg = JointTrajectory()
            gripper_msg.joint_names = ['joint7']

            gripper_point = JointTrajectoryPoint()
            try:
                 gripper_point.positions = [float(positions[6])]
                 gripper_point.time_from_start = Duration(sec=1, nanosec=0)
                 gripper_msg.points = [gripper_point]

                 print(f"Publishing gripper: {gripper_point.positions}")
                 gripper_publisher.publish(gripper_msg)
            except Exception as e:
                 print(f"Error preparing/publishing gripper message: {e}")


        # Wait for the movement to complete (1 second as per command)
        time.sleep(0.1)
        
    return True


def execute_joint_sequence(sequence, step_duration_sec=0.1):
    """Execute a provided list of joint states directly on Gazebo arm controllers."""
    if not isinstance(sequence, list) or len(sequence) == 0:
        print("Empty or invalid joint sequence payload")
        return False

    print(f"Executing direct joint sequence with {len(sequence)} steps")

    for positions in sequence:
        if not isinstance(positions, (list, tuple)):
            print(f"Invalid positions entry: {positions}")
            continue

        # Arm message
        arm_msg = JointTrajectory()
        arm_msg.joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']

        arm_point = JointTrajectoryPoint()
        try:
            arm_point.positions = [float(p) for p in positions[:6]]
            arm_point.time_from_start = Duration(sec=1, nanosec=0)
            arm_msg.points = [arm_point]
            arm_publisher.publish(arm_msg)
        except Exception as e:
            print(f"Error preparing/publishing arm message: {e}")

        # Gripper message
        if len(positions) >= 7:
            gripper_msg = JointTrajectory()
            gripper_msg.joint_names = ['joint7']

            gripper_point = JointTrajectoryPoint()
            try:
                gripper_point.positions = [float(positions[6])]
                gripper_point.time_from_start = Duration(sec=1, nanosec=0)
                gripper_msg.points = [gripper_point]
                gripper_publisher.publish(gripper_msg)
            except Exception as e:
                print(f"Error preparing/publishing gripper message: {e}")

        time.sleep(step_duration_sec)

    return True

# Create a socket
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

# Bind to all interfaces on port 8088
server_socket.bind(('0.0.0.0', 8080))


# Listen for incoming connections
server_socket.listen(5)
print("Server listening on port 8080...")

# Keep the server running
try:
    while True:
        # Accept a connection
        client_socket, client_address = server_socket.accept()
        print(f"Connection from {client_address}")
        
        try:
            # Receive data (newline-delimited for JSON payloads)
            chunks = []
            while True:
                chunk = client_socket.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
                if b"\n" in chunk:
                    break
            data = b"".join(chunks).decode(errors="replace").strip()
            print(f"Received: {data}")
            
            if data:
                handled = False

                # New mode: direct joint sequence payload
                try:
                    payload = json.loads(data)
                    if isinstance(payload, dict) and payload.get("type") == "joint_sequence":
                        positions = payload.get("positions", [])
                        sleep_s = float(payload.get("sleep_s", 0.1))
                        ok = execute_joint_sequence(positions, step_duration_sec=sleep_s)
                        client_socket.send(("success" if ok else "failed").encode())
                        handled = True
                except json.JSONDecodeError:
                    pass
                except Exception as e:
                    print(f"Error executing joint sequence payload: {e}")
                    client_socket.send("failed".encode())
                    handled = True

                if not handled:
                    # Legacy mode: execute predefined movement file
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