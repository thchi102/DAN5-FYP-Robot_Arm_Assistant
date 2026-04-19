#!/usr/bin/env python3
"""
Robot Arm Episode Recorder using ROS and Orbbec Camera

This script records episodes of robot arm data by:
1. Subscribing to ROS topics for joint states (from follower_joint_states_single)
2. Capturing images from OrbbecCamera
3. Saving data in HDF5 format matching record_episodes_piper_fyp.py

Usage:
    python record_episode_ros.py --task demo --episode_len 500
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import h5py
import numpy as np
import cv2
import argparse
from tqdm import tqdm
from time import time, sleep
from PIL import Image
from io import BytesIO
import os
import sys
import threading
from collections import deque

# Try to import config, camera modules (may need path adjustment)
try:
    from config.config import TASK_CONFIG_FYP
    cfg = TASK_CONFIG_FYP
except ImportError:
    # Default config if not available
    cfg = {
        'cam_width': 640,
        'cam_height': 480,
        'episode_len': 500,
        'state_dim': 7,
        'action_dim': 7,
        'camera_names': ['camera_high'],
        'dataset_dir': './data'
    }
    print("Warning: Could not import config.config.TASK_CONFIG_FYP. Using defaults.")

# Try to import OrbbecCamera
try:
    sys.path.append(os.path.realpath(os.path.dirname(os.path.abspath(__file__)) + "/../../"))
    from tele_op.orbbec import OrbbecCamera, resize_img
    ORBBEC_AVAILABLE = True
except ImportError:
    print("Warning: Could not import tele_op.orbbec. Camera functionality disabled.")
    ORBBEC_AVAILABLE = False


def image_to_bytes(image):
    """Convert a PIL Image to bytes."""
    byte_io = BytesIO()
    image.save(byte_io, format='JPEG')
    byte_data = byte_io.getvalue()
    return byte_data


class EpisodeRecorder(Node):
    """ROS2 Node that records robot arm episodes with joint states and camera images"""
    
    def __init__(self, task='demo', episode_len=None, use_camera=True):
        super().__init__('episode_recorder')
        
        self.task = task
        self.episode_len = episode_len or cfg['episode_len']
        self.use_camera = use_camera and ORBBEC_AVAILABLE
        
        # Latest joint state data (thread-safe)
        self.latest_joint_state = None
        self.joint_state_lock = threading.Lock()
        
        # Subscriber for joint states
        self.joint_state_sub = self.create_subscription(
            JointState,
            'follower_joint_states_single',
            self.joint_state_callback,
            10
        )
        
        # Optionally subscribe to control commands for actions
        self.latest_joint_ctrl = None
        self.joint_ctrl_lock = threading.Lock()
        try:
            self.joint_ctrl_sub = self.create_subscription(
                JointState,
                'follower_joint_ctrl',
                self.joint_ctrl_callback,
                10
            )
        except:
            self.get_logger().warn('Could not subscribe to follower_joint_ctrl')
            self.joint_ctrl_sub = None
        
        # Initialize camera if available
        self.camera = None
        if self.use_camera:
            try:
                self.camera = OrbbecCamera()
                self.get_logger().info('OrbbecCamera initialized')
            except Exception as e:
                self.get_logger().error(f'Failed to initialize camera: {e}')
                self.use_camera = False
        
        # Data buffers
        self.obs_buffer = []
        self.action_buffer = []
        self.recording = False
        
        self.get_logger().info(f'Episode recorder initialized for task: {task}')
        self.get_logger().info(f'Episode length: {self.episode_len}')
        self.get_logger().info(f'Camera: {"enabled" if self.use_camera else "disabled"}')
    
    def joint_state_callback(self, msg):
        """Callback for joint state messages"""
        with self.joint_state_lock:
            # Extract 7 joint positions (joint1-6 + gripper)
            positions = list(msg.position) if len(msg.position) >= 7 else list(msg.position) + [0.0] * (7 - len(msg.position))
            self.latest_joint_state = np.array(positions[:7], dtype=np.float32)
    
    def joint_ctrl_callback(self, msg):
        """Callback for joint control messages (used for actions)"""
        with self.joint_ctrl_lock:
            positions = list(msg.position) if len(msg.position) >= 7 else list(msg.position) + [0.0] * (7 - len(msg.position))
            self.latest_joint_ctrl = np.array(positions[:7], dtype=np.float32)
    
    def get_latest_joint_state(self):
        """Thread-safe getter for latest joint state"""
        with self.joint_state_lock:
            return self.latest_joint_state.copy() if self.latest_joint_state is not None else None
    
    def get_latest_joint_ctrl(self):
        """Thread-safe getter for latest joint control"""
        with self.joint_ctrl_lock:
            return self.latest_joint_ctrl.copy() if self.latest_joint_ctrl is not None else None
    
    def capture_image(self):
        """Capture and process image from camera"""
        if not self.use_camera or self.camera is None:
            return None
        
        try:
            frame_data = self.camera.get_frame()
            if 'color' in frame_data:
                image = np.asarray(frame_data['color'], dtype=np.uint8)
                image = resize_img(image, (cfg['cam_width'], cfg['cam_height']))
                return image
        except Exception as e:
            self.get_logger().error(f'Error capturing image: {e}')
        return None
    
    def record_episode(self):
        """Record a single episode"""
        self.get_logger().info('Starting episode recording...')
        
        # Wait for initial joint state
        print("Waiting for joint state messages...")
        while self.get_latest_joint_state() is None:
            rclpy.spin_once(self, timeout_sec=0.1)
            sleep(0.1)
        
        print("Joint state received. Starting camera feed preview...")
        
        # Show camera preview and wait for user to start
        bg = np.zeros((cfg['cam_height'], cfg['cam_width'], 3), dtype=np.uint8)
        
        if self.use_camera:
            while True:
                image = self.capture_image()
                if image is not None:
                    img_2_show = cv2.putText(
                        image.copy(),
                        "Press ENTER to start recording, 'q' or ESC to exit.",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )
                    cv2.imshow('Camera Preview', img_2_show)
                    key = cv2.waitKey(33)
                    if key in [ord('q'), 27]:  # 'q' or ESC
                        print("Exiting...")
                        cv2.destroyAllWindows()
                        return None
                    elif key == 13:  # ENTER
                        print("Starting data collection...")
                        cv2.destroyAllWindows()
                        break
        else:
            print("Press ENTER to start recording, Ctrl+C to cancel...")
            input()
            print("Starting data collection...")
        
        # Clear buffers
        self.obs_buffer = []
        self.action_buffer = []
        
        # Record episode
        start_time = time()
        prev_qpos = None
        
        for i in tqdm(range(self.episode_len), desc="Recording episode"):
            loop_start = time()
            
            # Get joint state (observation)
            qpos = self.get_latest_joint_state()
            if qpos is None:
                self.get_logger().warn('No joint state available, skipping frame')
                sleep(0.01)
                rclpy.spin_once(self, timeout_sec=0.01)
                continue
            
            # Capture image
            image = None
            image_bytes = None
            if self.use_camera:
                image = self.capture_image()
                if image is not None:
                    # Display image during recording
                    cv2.imshow('Recording', image)
                    cv2.waitKey(1)
                    
                    # Convert to bytes
                    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    image_bytes = image_to_bytes(pil_image)
            
            # Store observation
            obs = {
                'qpos': qpos.copy(),
                'images': {}
            }
            
            # Store images for each camera name (using same image if single camera)
            if image_bytes is not None:
                for cam_name in cfg['camera_names']:
                    obs['images'][cam_name] = image_bytes
            
            # Get action: prefer control command, otherwise use next qpos
            # If we don't have control commands, we'll use the next qpos as action
            action = self.get_latest_joint_ctrl()
            
            # Store observation and action (action will be processed after recording)
            self.obs_buffer.append(obs)
            self.action_buffer.append(action if action is not None else qpos.copy())
            
            prev_qpos = qpos.copy()
            
            # Maintain approximately 30 FPS
            elapsed = time() - loop_start
            sleep_time = max(0, (1.0/30.0) - elapsed)
            if sleep_time > 0:
                sleep(sleep_time)
            
            # Process ROS callbacks
            rclpy.spin_once(self, timeout_sec=0.001)
        
        cv2.destroyAllWindows()
        
        # Process actions: if we didn't get control commands, use next qpos
        # This matches the format where action[t] represents the target/goal for step t
        processed_actions = []
        for i in range(len(self.action_buffer)):
            # If we have a valid control command, use it
            if self.action_buffer[i] is not None:
                processed_actions.append(self.action_buffer[i])
            else:
                # Otherwise, use next qpos (action[t] = qpos[t+1])
                if i < len(self.obs_buffer) - 1:
                    processed_actions.append(self.obs_buffer[i + 1]['qpos'])
                else:
                    # Last action is same as last qpos
                    processed_actions.append(self.obs_buffer[-1]['qpos'])
        
        self.get_logger().info(f'Episode recorded: {len(self.obs_buffer)} frames')
        return self.obs_buffer, processed_actions
    
    def save_episode(self, obs_buffer, action_buffer):
        """Save episode data to HDF5 file"""
        if not obs_buffer or not action_buffer:
            self.get_logger().error('No data to save')
            return None
        
        # Create data dictionary
        data_dict = {
            '/observations/qpos': [],
            '/action': [],
        }
        
        # Add image datasets
        for cam_name in cfg['camera_names']:
            data_dict[f'/observations/images/{cam_name}'] = []
        
        # Store data
        for obs, action in zip(obs_buffer, action_buffer):
            data_dict['/observations/qpos'].append(obs['qpos'])
            data_dict['/action'].append(action)
            
            # Store images (using np.fromstring like original, or np.frombuffer for newer numpy)
            for cam_name in cfg['camera_names']:
                if cam_name in obs['images'] and obs['images'][cam_name] is not None:
                    # Convert bytes to numpy array (use frombuffer instead of deprecated fromstring)
                    img_bytes = obs['images'][cam_name]
                    data_dict[f'/observations/images/{cam_name}'].append(np.frombuffer(img_bytes, dtype='uint8'))
                else:
                    # Create empty image if not available
                    data_dict[f'/observations/images/{cam_name}'].append(np.array([], dtype='uint8'))
        
        # Create data directory
        data_dir = os.path.join(cfg['dataset_dir'], self.task)
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        
        # Get episode index
        idx = len([name for name in os.listdir(data_dir) 
                  if os.path.isfile(os.path.join(data_dir, name)) and name.endswith('.hdf5')])
        dataset_path = os.path.join(data_dir, f'episode_{idx}')
        
        # Save to HDF5
        max_timesteps = len(data_dict['/observations/qpos'])
        self.get_logger().info(f'Saving episode to {dataset_path}.hdf5')
        
        with h5py.File(dataset_path + '.hdf5', 'w', rdcc_nbytes=1024 ** 2 * 2) as root:
            root.attrs['sim'] = False  # Real robot data (not simulation)
            root.attrs['task'] = self.task
            
            # Create groups and datasets (structure must match data_dict paths)
            obs = root.create_group('observations')
            image = obs.create_group('images')
            dt = h5py.special_dtype(vlen=np.dtype('uint8'))
            
            # Create image datasets
            for cam_name in cfg['camera_names']:
                _ = image.create_dataset(cam_name, (max_timesteps,), dtype=dt, chunks=(1,))
            
            # Create qpos and action datasets
            qpos = obs.create_dataset('qpos', (max_timesteps, cfg['state_dim']))
            action = root.create_dataset('action', (max_timesteps, cfg['action_dim']))
            
            # Write data (same approach as original - let h5py handle conversion)
            for name, array in data_dict.items():
                self.get_logger().info(f'Writing {name}: {len(array)} items')
                # Write directly - h5py will handle the conversion
                root[name][...] = array
        
        self.get_logger().info(f'Episode saved successfully: {dataset_path}.hdf5')
        return dataset_path + '.hdf5'


def main(args=None):
    parser = argparse.ArgumentParser(description='Record robot arm episodes using ROS')
    parser.add_argument('--task', type=str, default='demo', help='Task name')
    parser.add_argument('--episode_len', type=int, default=None, help='Episode length (frames)')
    parser.add_argument('--no_camera', action='store_true', help='Disable camera')
    args = parser.parse_args()
    
    rclpy.init(args=args)
    
    recorder = EpisodeRecorder(
        task=args.task,
        episode_len=args.episode_len,
        use_camera=not args.no_camera
    )
    
    try:
        # Record episode
        obs_buffer, action_buffer = recorder.record_episode()
        
        if obs_buffer and action_buffer:
            # Save episode
            recorder.save_episode(obs_buffer, action_buffer)
            print("Episode recording completed successfully!")
        else:
            print("Episode recording was cancelled or failed.")
            
    except KeyboardInterrupt:
        print("\nRecording interrupted by user")
    except Exception as e:
        print(f"Error during recording: {e}")
        import traceback
        traceback.print_exc()
    finally:
        recorder.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

