import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import json
import numpy as np


class JointStateReplayer(Node):
    def __init__(self, filename='joint_states_data.json'):
        super().__init__('joint_state_replayer')
        self.publisher_ = self.create_publisher(JointState, 'follower_joint_ctrl_single', 10)
        self.joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper']

        # Load joint states data from file
        self.joint_states_data = self.load_data_from_json(filename)

        self.index = 0
        self.timer_period = 0.1  # seconds
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

    def load_data_from_json(self, filename):
        with open(filename, 'r') as f:
            data = np.array(json.load(f))
        self.get_logger().info(f'Decoded {len(data)} joint states from {filename}')
        return data

    def timer_callback(self):
        if self.index >= len(self.joint_states_data):
            self.get_logger().info('Finished replaying all joint states.')
            self.timer.cancel()
            return

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        # Clip or pad data length to match joint_names length
        joint_positions = self.joint_states_data[self.index]
        if len(joint_positions) < len(self.joint_names):
            joint_positions = np.pad(joint_positions, (0, len(self.joint_names) - len(joint_positions)), 'constant')
        elif len(joint_positions) > len(self.joint_names):
            joint_positions = joint_positions[:len(self.joint_names)]
        msg.position = joint_positions.tolist()

        self.publisher_.publish(msg)
        self.get_logger().info(f'Published joint positions [{self.index}]: {msg.position}')
        self.index += 1


def main(args=None):
    rclpy.init(args=args)
    node = JointStateReplayer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
