from config.config import TASK_CONFIG_FYP, ROBOT_PORTS
import os
import cv2
import numpy as np

import h5py
import argparse
from tqdm import tqdm
from time import sleep, time
from PIL import Image
from io import BytesIO
# from training.utils import pwm2pos, pwm2vel

# from robot import Robot

import sys
sys.path.append(os.path.realpath(os.path.dirname(os.path.abspath(__file__)) + "/../../"))
print(sys.path)
from tele_op.piper import Piper
from tele_op.orbbec import OrbbecCamera, resize_img


# parse the task name via command line
parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='demo')
parser.add_argument('--num_episodes', type=int, default=80)
args = parser.parse_args()
task = args.task
num_episodes = args.num_episodes

cfg = TASK_CONFIG_FYP


# def capture_image(cam):
#     # Capture a single frame
#     _, frame = cam.read()
#     # Generate a unique filename with the current date and time
#     image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     # Define your crop coordinates (top left corner and bottom right corner)
#     x1, y1 = 400, 0  # Example starting coordinates (top left of the crop rectangle)
#     x2, y2 = 1600, 900  # Example ending coordinates (bottom right of the crop rectangle)
#     # Crop the image
#     image = image[y1:y2, x1:x2]
#     # Resize the image
#     image = cv2.resize(image, (cfg['cam_width'], cfg['cam_height']), interpolation=cv2.INTER_AREA)

#     return image

DT = 0.033 # 30 FPS

def image_to_bytes(image):
    """Convert a PIL Image to bytes."""
    byte_io = BytesIO()
    image.save(byte_io, format='JPEG')
    byte_data = byte_io.getvalue()
    return byte_data

if __name__ == "__main__":
    # init camera
    orbbec = OrbbecCamera(enable_depth=False)
    piper_master = Piper(can_name='can_master', type='master')
    piper_slave = Piper(can_name='can_follower', type='slave')
    piper_slave.reset()
    
    max_pos_diff = piper_slave.joint_spd_limit * 0.4
    # max_pos_diff = piper_slave.joint_spd_limit
    # cam = cv2.VideoCapture(cfg['camera_port'])
    # # Check if the camera opened successfully
    # if not cam.isOpened():
    #     raise IOError("Cannot open camera")
    # init follower
    # follower = Robot(device_name=ROBOT_PORTS['follower'])
    # # init leader
    # leader = Robot(device_name=ROBOT_PORTS['leader'])
    # leader.set_trigger_torque()

    action_lagging = 5
    
    bgs = []
    
    bg = np.zeros((cfg['cam_height'], cfg['cam_width'], 3), dtype=np.uint8)
    
    for i in range(num_episodes + action_lagging):
        # bring the follower to the leader and start camera
        # for i in range(200):
        #     follower.set_goal_pos(leader.read_position())
        #     _ = capture_image(cam)
        # os.system('say "go"')
        print("start")
        # init buffers
        obs_replay = []
        action_replay = []
        
        image = orbbec.get_frame()['color']
        image = np.asarray(image, dtype=np.uint8)
        image = np.rot90(image, 2)
        # image = cv2.resize(image, (640, 480))
        image = resize_img(image, (cfg['cam_width'], cfg['cam_height']))
        
        if len(bgs) != 0:
            bgs_show = np.stack(bgs, axis=0)
            bgs_show = bgs_show.astype(np.int32)
            bgs_show = bgs_show - bgs_show[-1]
            bg = np.sum(np.stack(bgs, axis=0), axis=0)
            bg = np.add(bg, bgs_show[-1])
            
            bg = np.clip(bg, 0, 255).astype(np.uint8)
        
        print("Showing camera feed. Make sure the robot is in the starting position.")
        
        while True:
            image = orbbec.get_frame()['color']
            image = np.asarray(image, dtype=np.uint8)
            image = np.rot90(image, 2)
            # image = cv2.resize(image, (640, 480))
            image = resize_img(image, (cfg['cam_width'], cfg['cam_height']))
            img_2_show = cv2.addWeighted(image, 0.8, bg, 0.2, 0)
            img_2_show = cv2.putText(img_2_show, "Press ENTER to start data collection, 'q' or ESC to exit.", (10, 30), 
                                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow('frame', img_2_show)
            #print("Press ENTER to start data collection, 'q' or ESC to exit.")
            master_pos = piper_master.get_arm_control_pos()
            piper_slave.set_arm_pos(master_pos)
            key = cv2.waitKey(33)
            if key in [ord('q'), 27]:  # 'q' or ESC key
                print("Exiting...")
                exit()
            elif key == 13:  # ENTER key
                recording = True
                bgs.append(image)
                print("Starting data collection...")
                break
        
        for i in tqdm(range(cfg['episode_len'])):
            # observation
            # qpos = follower.read_position()
            time_fb = time()
            qpos = piper_slave.get_arm_pos()
            # qvel = follower.read_velocity()
            qvel = np.zeros(7)
            
            # image = capture_image(cam)
            image = orbbec.get_frame()['color']
            image = cv2.rotate(image, cv2.ROTATE_180)
            # image = cv2.resize(image, (640, 480))
            image = resize_img(image, (cfg['cam_width'], cfg['cam_height']))
            
            # while time() - time_fb < 0.01:
            #     pass
            # action = piper.get_arm_pos()
            
            cv2.imshow('frame', image)
            
            cv2.waitKey(1)
            
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            image_bytes = image_to_bytes(pil_image)
            obs = {
                'qpos': qpos,
                # 'qvel': pwm2vel(qvel),
                # 'qvel': qvel,
                'images': {cn : image_bytes for cn in cfg['camera_names']}
            }
            
            master_pos = piper_master.get_arm_control_pos()
            
            pos_diff = master_pos - qpos
            
            clamped_diff = np.clip(pos_diff[:6], -max_pos_diff, max_pos_diff)
            
            action = np.zeros(7, dtype=np.float32)
            action[:6] = qpos[:6] + clamped_diff[:6]
            
            action[6] = master_pos[6]  # directly set gripper angle
            
            piper_slave.set_arm_pos(action)

            obs_replay.append(obs)
            action_replay.append(action)

        # os.system('say "stop"')
        print("stop")
        
        action_replay = action_replay[action_lagging:]
        obs_replay = obs_replay[:cfg['episode_len']]
        
        # for i in range(cfg['episode_len']):
        #     action_replay.append(obs_replay[i + action_lagging]['qpos'])
            
        # obs_replay = obs_replay[:cfg['episode_len']]

        # disable torque
        #leader._disable_torque()
        #follower._disable_torque()

        # create a dictionary to store the data
        data_dict = {
            '/observations/qpos': [],
            # '/observations/qvel': [],
            '/action': [],
            # 'task': task
        }
        # there may be more than one camera
        for cam_name in cfg['camera_names']:
                data_dict[f'/observations/images/{cam_name}'] = []

        # store the observations and actions
        for o, a in zip(obs_replay, action_replay):
            data_dict['/observations/qpos'].append(o['qpos'])
            # data_dict['/observations/qvel'].append(o['qvel'])
            data_dict['/action'].append(a)
            # store the images
            for cam_name in cfg['camera_names']:
                data_dict[f'/observations/images/{cam_name}'].append(np.fromstring(o['images'][cam_name], dtype='uint8'))
        
        # for cam_name in cfg['camera_names']:
        #     data_dict[f'/observations/images/{cam_name}'] = np.array(data_dict[f'/observations/images/{cam_name}'])


        t0 = time()
        max_timesteps = len(data_dict['/observations/qpos'])
        # create data dir if it doesn't exist
        data_dir = os.path.join(cfg['dataset_dir'], task)
        if not os.path.exists(data_dir): os.makedirs(data_dir)
        # count number of files in the directory
        idx = len([name for name in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, name))])
        dataset_path = os.path.join(data_dir, f'episode_{idx}')
        # save the data
        with h5py.File(dataset_path + '.hdf5', 'w', rdcc_nbytes=1024 ** 2 * 2) as root:
            root.attrs['sim'] = True
            root.attrs['task'] = task
            obs = root.create_group('observations')
            image = obs.create_group('images')
            dt = h5py.special_dtype(vlen=np.dtype('uint8'))
            for cam_name in cfg['camera_names']:
                _ = image.create_dataset(cam_name, (max_timesteps,), dtype=dt, chunks=(1,))
            qpos = obs.create_dataset('qpos', (max_timesteps, cfg['state_dim']))
            # qvel = obs.create_dataset('qvel', (max_timesteps, cfg['state_dim']))
            # image = obs.create_dataset("image", (max_timesteps, 240, 320, 3), dtype='uint8', chunks=(1, 240, 320, 3))
            action = root.create_dataset('action', (max_timesteps, cfg['action_dim']))
            # task = root.create_dataset('task', data=data_dict['task'])
            
            for name, array in data_dict.items():
                print(name, len(array), type(array[0]))
                root[name][...] = array
    
    # leader._disable_torque()
    # follower._disable_torque()
