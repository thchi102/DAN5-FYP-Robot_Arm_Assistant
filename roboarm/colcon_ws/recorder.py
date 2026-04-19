import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import json
import numpy as np

class JointStateRecorder(Node):
    def __init__(self):
        super().__init__('joint_state_recorder')
        self.subscription = self.create_subscription(
            JointState,
            '/follower_joint_ctrl_single',
            self.listener_callback,
            10)
        self.data_buffer = []
        self.filename = 'joint_states_data.json'

    def listener_callback(self, msg):
        # Store received JointState message positions
        data = list(msg.position)
        self.data_buffer.append(data)
        self.get_logger().info(f'Recorded joint positions: {data}')

    def save_data_to_json(self):
        # Save list of lists to json with each entry on a new line
        with open(self.filename, 'w') as f:
            f.write("[\n")
            for i, entry in enumerate(self.data_buffer):
                json.dump(entry, f)
                if i < len(self.data_buffer) - 1:
                    f.write(",\n")
                else:
                    f.write("\n")
            f.write("]")
        self.get_logger().info(f'Saved {len(self.data_buffer)} joint state entries to {self.filename}')

    def load_data_from_json(self):
        with open(self.filename, 'r') as f:
            data = json.load(f)
        self.get_logger().info(f'Decoded data from {self.filename}')
        return data

def main(args=None):
    rclpy.init(args=args)
    recorder = JointStateRecorder()
    try:
        rclpy.spin(recorder)
    except KeyboardInterrupt:
        recorder.save_data_to_json()
        loaded_data = recorder.load_data_from_json()
        print('Loaded data from saved JSON file:')
        print(loaded_data)
    finally:
        recorder.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
