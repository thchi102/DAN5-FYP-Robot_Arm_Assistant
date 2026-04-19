#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
import h5py
import argparse
from tqdm import tqdm
from time import sleep

import sys
sys.path.append(os.path.realpath(os.path.dirname(os.path.abspath(__file__)) + "/../"))

from tele_op.piper import Piper
from tele_op.orbbec import OrbbecCamera, resize_img

parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='pick_move_cube', help='任务名称')
parser.add_argument('--num_episodes', type=int, default=50, help='采集的episode数量')
args = parser.parse_args()
task = args.task
num_episodes = args.num_episodes

# 配置参数
cfg = {
    'episode_len': 600,         # 每个episode采集的帧数
    'cam_width': 640,           # 相机图像宽度
    'cam_height': 480,          # 相机图像高度
    'camera_names': ['front'],  # 如果有多个相机，可列出名称
    'dataset_dir': '/home/ethenj/Real2Sim_System/tele_op/data',  # 数据保存根目录
    'state_dim': 7,
    'action_dim': 7
}
DT = 0.033  # 约30FPS

# Orbbec相机标定内参（原始分辨率为1920x1080）
orig_fx = 1123.143799
orig_fy = 1122.595825
orig_cx = 957.332397
orig_cy = 545.953857
# 根据当前分辨率调整
fx = orig_fx * (cfg['cam_width'] / 1920.0)
fy = orig_fy * (cfg['cam_height'] / 1080.0)
cx = orig_cx * (cfg['cam_width'] / 1920.0)
cy = orig_cy * (cfg['cam_height'] / 1080.0)
print(f"使用的相机内参 (fx, fy, cx, cy) = ({fx:.2f}, {fy:.2f}, {cx:.2f}, {cy:.2f})")

# 要保持点云输出尺寸一致，这里仍固定一个最大点数（例如1024*16）
pc_points = 1024*1

if __name__ == "__main__":
    orbbec = OrbbecCamera()  # Orbbec彩色+深度相机接口
    piper_master = Piper(can_name='can_master', type='master')
    piper_slave = Piper(can_name='can_slave', type='slave')
    piper_slave.reset()

    max_pos_diff = piper_slave.joint_spd_limit * 0.4
    action_lagging = 5  # 延迟补偿步数

    bgs = []
    cv2.namedWindow('frame', cv2.WINDOW_NORMAL)

    episode_index = 0
    while episode_index < num_episodes:
        print(f"\n==== Episode {episode_index} 采集准备 ====")
        while True:
            frame = orbbec.get_frame()
            if frame is None: continue
            color_img = np.asarray(frame['color'], dtype=np.uint8)
            color_img = resize_img(color_img, (cfg['cam_width'], cfg['cam_height']))

            if len(bgs) > 0:
                bgs_show = np.stack(bgs, axis=0).astype(np.int32)
                bgs_show = bgs_show - bgs_show[-1]
                bg_overlay = np.clip(np.sum(bgs_show, axis=0) + bgs_show[-1], 0, 255).astype(np.uint8)
                overlay = cv2.addWeighted(color_img, 0.8, bg_overlay, 0.2, 0)
            else:
                overlay = color_img.copy()

            cv2.putText(overlay, "Press ENTER to start, 'q' or ESC to exit.",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow('frame', overlay)

            # 主臂末端姿态同步到从臂
            master_pos = piper_master.get_arm_control_pos()
            piper_slave.set_arm_pos(master_pos)

            key = cv2.waitKey(33)
            if key in [ord('q'), 27]:
                print("退出程序")
                exit(0)
            elif key == 13:
                print("开始采集...")
                bgs.append(color_img)
                break

        # 延迟补偿步骤：让机械臂稳定
        for _ in range(action_lagging):
            qpos = piper_slave.get_arm_pos()
            master_pos = piper_master.get_arm_control_pos()
            diff = master_pos - qpos
            clamped = np.clip(diff[:6], -max_pos_diff, max_pos_diff)
            action_cmd = np.zeros(7, dtype=np.float32)
            action_cmd[:6] = qpos[:6] + clamped
            action_cmd[6] = master_pos[6]
            piper_slave.set_arm_pos(action_cmd)
            sleep(DT)

        obs_replay = []
        action_replay = []
        for t in tqdm(range(cfg['episode_len']), desc=f"Episode {episode_index} 采集中"):
            qpos = piper_slave.get_arm_pos()
            qvel = np.zeros(cfg['state_dim'], dtype=np.float32)

            frame = orbbec.get_frame()
            if frame is None: continue
            color_img = np.asarray(frame['color'], dtype=np.uint8)
            depth_img = np.asarray(frame['depth'], dtype=np.float32)  # 深度图（单位：毫米）

            color_img = resize_img(color_img, (cfg['cam_width'], cfg['cam_height']))
            depth_img = cv2.resize(depth_img, (cfg['cam_width'], cfg['cam_height']), interpolation=cv2.INTER_NEAREST)

            # 深度图转换到米
            depth_in_m = depth_img / 1000.0

            # 整个图像的点云，不再做裁剪
            ys, xs = np.nonzero(depth_in_m > 0)
            zs = depth_in_m[ys, xs]
            # 计算点云坐标（去除裁剪偏移）
            X = (xs - cx) * zs / fx
            Y = (ys - cy) * zs / fy
            Z = zs
            pts = np.stack([X, Y, Z], axis=1).astype(np.float32)

            # 如果点云点数多于 pc_points，截取前 pc_points；否则填充零
            num_pts = pts.shape[0]
            if num_pts >= pc_points:
                sampled_pts = pts[:pc_points]
            else:
                sampled_pts = np.zeros((pc_points, 3), dtype=np.float32)
                sampled_pts[:num_pts, :] = pts

            # 同步主臂动作到从臂
            master_pos = piper_master.get_arm_control_pos()
            diff = master_pos - qpos
            clamped = np.clip(diff[:6], -max_pos_diff, max_pos_diff)
            action_cmd = np.zeros(7, dtype=np.float32)
            action_cmd[:6] = qpos[:6] + clamped
            action_cmd[6] = master_pos[6]
            piper_slave.set_arm_pos(action_cmd)

            # 构建保存数据
            obs = {
                'qpos': qpos.copy(),
                'qvel': qvel.copy(),
                'images': {'front': color_img.copy()},
                'point_cloud': sampled_pts  # 这里存的是 [pc_points, 3] 形状
            }
            obs_replay.append(obs)
            action_replay.append(action_cmd.copy())

            cv2.imshow('frame', color_img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("提前退出采集")
                break

        print(f"Episode {episode_index} 采集结束")

        # 移除延迟补偿的数据帧
        if action_lagging > 0:
            action_replay = action_replay[action_lagging:]
            obs_replay = obs_replay[:len(action_replay)]

        # 保存到 HDF5
        data_dict = {
            '/observations/qpos': [],
            '/observations/qvel': [],
            '/action': [],
            '/observations/point_cloud': []  # 添加这一项
        }
        for cam_name in cfg['camera_names']:
            data_dict[f'/observations/images/{cam_name}'] = []

        for o, a in zip(obs_replay, action_replay):
            data_dict['/observations/qpos'].append(o['qpos'])
            data_dict['/observations/qvel'].append(o['qvel'])
            data_dict['/action'].append(a)
            data_dict['/observations/point_cloud'].append(o['point_cloud'])
            for cam_name in cfg['camera_names']:
                data_dict[f'/observations/images/{cam_name}'].append(o['images'][cam_name])

        data_dir = os.path.join(cfg['dataset_dir'], task)
        os.makedirs(data_dir, exist_ok=True)
        idx = len([name for name in os.listdir(data_dir) if name.endswith('.hdf5')])
        dataset_path = os.path.join(data_dir, f'episode_{idx}.hdf5')
        max_timesteps = len(data_dict['/observations/qpos'])

        with h5py.File(dataset_path, 'w') as root:
            root.attrs['sim'] = True
            obs_grp = root.create_group('observations')
            img_grp = obs_grp.create_group('images')
            for cam_name in cfg['camera_names']:
                img_grp.create_dataset(
                    cam_name,
                    (max_timesteps, cfg['cam_height'], cfg['cam_width'], 3),
                    dtype='uint8',
                    chunks=(1, cfg['cam_height'], cfg['cam_width'], 3)
                )
            obs_grp.create_dataset('qpos', (max_timesteps, cfg['state_dim']), dtype='float32')
            obs_grp.create_dataset('qvel', (max_timesteps, cfg['state_dim']), dtype='float32')
            # 为点云创建数据集
            obs_grp.create_dataset('point_cloud', (max_timesteps, pc_points, 3), dtype='float32')
            root.create_dataset('action', (max_timesteps, cfg['action_dim']), dtype='float32')

            # 将数据写入 HDF5
            root['/observations/qpos'][:] = data_dict['/observations/qpos']
            root['/observations/qvel'][:] = data_dict['/observations/qvel']
            root['/action'][:] = data_dict['/action']
            # 写入点云数据
            for i in range(max_timesteps):
                root['/observations/point_cloud'][i, :] = data_dict['/observations/point_cloud'][i]
            for cam_name in cfg['camera_names']:
                root[f'/observations/images/{cam_name}'][:] = data_dict[f'/observations/images/{cam_name}']

        print(f"Saved data: {dataset_path}")
        episode_index += 1

    cv2.destroyAllWindows()
    print("所有数据采集完成")