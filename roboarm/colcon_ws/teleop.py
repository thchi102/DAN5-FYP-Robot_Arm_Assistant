import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

class JointStateRelay(Node):
    def __init__(self):
        super().__init__('joint_state_relay')

        # Publisher to your control topic
        self.publisher_ = self.create_publisher(JointState, 'follower_joint_ctrl_single', 10)

        # Subscriber to the joint feedback topic (change topic name as necessary)
        self.subscription = self.create_subscription(
            JointState,
            'leader_joint_states_feedback',  # example feedback topic; change if different
            self.joint_state_feedback_callback,
            10
        )
        self.subscription  # prevent unused variable warning

        # Initialize joint state storage
        self.joint_names = [
            'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper',
        ]
        self.positions = [0.0] * len(self.joint_names)  # init zero positions

        # Timer to publish at fixed rate
        timer_period = 0.1  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)

    def joint_state_feedback_callback(self, msg: JointState):
        # Update stored joint positions based on feedback
        # Align incoming joint names with your joint_names order and update positions array accordingly
        for i, joint in enumerate(self.joint_names):
            if joint in msg.name:
                idx = msg.name.index(joint)
                self.positions[i] = msg.position[idx]

        self.get_logger().info(f'Received feedback positions: {self.positions}')

    def timer_callback(self):
        # Publish the current joint positions (could modify positions before publishing)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = self.positions
        self.publisher_.publish(msg)
        self.get_logger().info(f'Published control positions: {msg.position}')


def main(args=None):
    rclpy.init(args=args)
    node = JointStateRelay()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
