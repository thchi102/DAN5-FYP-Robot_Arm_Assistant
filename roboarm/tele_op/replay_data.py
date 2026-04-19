import os
import h5py
import mediapy as media
import matplotlib.pyplot as plt
import cv2
import numpy as np
import sys
import time
sys.path.append(os.path.realpath(os.path.dirname(os.path.abspath(__file__)) + "/../"))
print(sys.path)
from tele_op.piper import Piper
from tele_op.orbbec import OrbbecCamera, resize_img

def load_hdf5(dataset_path):
    if not os.path.isfile(dataset_path):
        print(f'Dataset does not exist at \n{dataset_path}\n')
        exit()

    with h5py.File(dataset_path, 'r') as root:
        qpos = root['/observations/qpos'][()]
        qvel = root['/observations/qvel'][()]
        image_dict = dict()
        for cam_name in root[f'/observations/images/'].keys():
            image_dict[cam_name] = root[f'/observations/images/{cam_name}'][()]
        action = root['/action'][()]

    return qpos, qvel, action, image_dict

# play cam video
# data_file = 'data/demo/episode_0.hdf5'
# data_file = '/home/ethenj/Real2Sim_System/policy_test/ACT/act_data/task2/episode_1.hdf5'
data_file = '/home/ethenj/Real2Sim_System/tele_op/data/pick_move_cube/episode_10.hdf5'
qpos, qvel, action, image_dict = load_hdf5(dataset_path=data_file)

orbbec = OrbbecCamera()

piper = Piper(can_name='can_slave', type='slave')
piper.reset()

# while True:
#     frame = orbbec.get_frame()
#     image = resize_img(frame['color'], (640, 480))
    
#     output = image.copy() // 2 + image_dict['front'][0] // 2
    
#     cv2.imshow('frame', output)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# action = np.asarray(action)

video_writer = cv2.VideoWriter('replay.mp4', cv2.VideoWriter_fourcc(*'MJPG'), 30, (640, 480))

for i in range(len(qpos)-5):
    frame = orbbec.get_frame()
    image = resize_img(frame['color'], (640, 480))
    
    bg = image_dict['front'][i]
    # bg = cv2.GaussianBlur(bg, (3, 3), 0)
    # bg = cv2.
    
    # output = image.copy() * 0.7 + bg * 0.3
    output = cv2.addWeighted(image, 0.7, bg, 0.3, 0)
    
    output = output.astype(np.uint8)
    
    video_writer.write(output)
    cv2.imshow('frame', output)
    
    time.sleep(0.03)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    piper.set_arm_pos(action[i])
    
    real_pose = piper.get_arm_pos()
    qpos_now = qpos[i]
    
    print(f"Step {i}, qpos{qpos_now}, target: {action[i]}, real: {real_pose}")
    
    error = real_pose - qpos_now
    
    print(f"error_deg {error * 180 / np.pi}")
    
video_writer.release()

# for cam_name, image_list in image_dict.items():
#     media.show_video(image_list, fps=30)