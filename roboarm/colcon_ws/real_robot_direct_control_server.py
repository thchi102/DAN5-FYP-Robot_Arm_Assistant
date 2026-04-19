import socket
import json
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import numpy as np

def main():
    # Initialize ROS2
    rclpy.init()
    node = Node('piper_real_direct_control_server')
    # Topic for real robot (based on roboarm/colcon_ws/server.py)
    publisher = node.create_publisher(JointState, 'follower_joint_ctrl_single', 10)

    def publish_joints(positions):
        print(f"Executing movement on Real Robot with positions: {positions}")

        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        # Joint names as per existing server.py
        msg.name = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper']

        # Ensure positions is a numpy array for processing
        joint_positions = np.array(positions)

        # Clip or pad data length to match joint_names length (7)
        if len(joint_positions) < len(msg.name):
            print(f"Padding positions from {len(joint_positions)} to 7")
            joint_positions = np.pad(joint_positions, (0, len(msg.name) - len(joint_positions)), 'constant')
        elif len(joint_positions) > len(msg.name):
             print(f"Clipping positions from {len(joint_positions)} to 7")
             joint_positions = joint_positions[:len(msg.name)]

        msg.position = joint_positions.tolist()

        try:
            print(f"Publishing to follower_joint_ctrl_single: {msg.position}")
            publisher.publish(msg)
            return True
        except Exception as e:
            print(f"Error publishing: {e}")
            return False

    # Create a socket
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    # Bind to all interfaces on port 8083 (Real Robot)
    port = 8083
    try:
        server_socket.bind(('0.0.0.0', port))
    except Exception as e:
        print(f"Binding failed: {e}")
        return

    server_socket.listen(5)
    print(f"Real Robot Direct Control Server listening on port {port}...")

    try:
        while True:
            # Check for ROS ok
            if not rclpy.ok():
                break

            client_socket, client_address = server_socket.accept()
            print(f"Connection from {client_address}")

            try:
                # Receive data - expect a JSON list of floats
                data = client_socket.recv(4096).decode().strip()
                print(f"Received: {data}")

                if data:
                    try:
                        positions = json.loads(data)
                        if isinstance(positions, list) and len(positions) >= 6:
                             # Process single pose
                             if publish_joints(positions):
                                 client_socket.send("success".encode())
                             else:
                                 client_socket.send("failed to publish".encode())
                        else:
                            client_socket.send("invalid data format".encode())
                    except json.JSONDecodeError:
                         client_socket.send("invalid json".encode())
                else:
                     client_socket.send("empty request".encode())

            except Exception as e:
                print(f"Error handling client: {e}")
            finally:
                client_socket.close()
                print("Connection closed, waiting for next client...")

    except KeyboardInterrupt:
        print("\nServer shutting down...")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        server_socket.close()

if __name__ == '__main__':
    main()

