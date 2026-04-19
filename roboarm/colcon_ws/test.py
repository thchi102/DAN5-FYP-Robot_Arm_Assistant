import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

class JointStatePublisher(Node):
    def __init__(self):
        super().__init__('joint_state_publisher')
        # Set up publisher to the joint_states topic
        self.publisher_ = self.create_publisher(JointState, 'joint_ctrl_single', 10)
        timer_period = 0.1  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)
        # Example joint names, modify these to match your robot
        self.joint_names = [
            'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper',
        ]
        # Initial joint positions; update as needed
        self.positions = [-0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def timer_callback(self):
        # Example: Move joints arbitrarily, e.g., increment each by 0.01
        # self.positions = [pos + 0.01 for pos in self.positions]
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = self.positions
        # You can also set .velocity and .effort if needed
        self.publisher_.publish(msg)
        self.get_logger().info(f'Published: {msg.position}')

def main(args=None):
    rclpy.init(args=args)
    joint_publisher = JointStatePublisher()
    rclpy.spin(joint_publisher)
    joint_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
