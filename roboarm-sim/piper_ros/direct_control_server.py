import socket
import json
import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

def main():
    # Initialize ROS2
    rclpy.init()
    node = Node('piper_direct_control_server')
    arm_publisher = node.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
    gripper_publisher = node.create_publisher(JointTrajectory, '/gripper_controller/joint_trajectory', 10)

    def publish_joints(positions):
        print(f"Executing movement with positions: {positions}")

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
                return False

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
                    return False

        return True

    # Create a socket
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    # Bind to all interfaces on port 8082
    port = 8082
    try:
        server_socket.bind(('0.0.0.0', port))
    except Exception as e:
        print(f"Binding failed: {e}")
        return

    server_socket.listen(5)
    print(f"Direct Control Server listening on port {port}...")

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

