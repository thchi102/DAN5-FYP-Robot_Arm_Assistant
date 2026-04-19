import os
import h5py
import zarr
import numpy as np
import torch
import torchvision
import rich.progress
from termcolor import cprint

# 调用深拷贝
from copy import deepcopy

# 相机内参 (根据采集时分辨率设置)
orig_fx = 1123.143799
orig_fy = 1122.595825
orig_cx = 957.332397
orig_cy = 545.953857
# 采集时分辨率为 640x480 (在之前代码中有设置)
width, height = 640, 480
fx = orig_fx * (width / 1920.0)
fy = orig_fy * (height / 1080.0)
cx = orig_cx * (width / 1920.0)
cy = orig_cy * (height / 1080.0)

# HDF5 存放路径
expert_data_path = '/home/ethenj/Real2Sim_System/tele_op/data/pick_move'
# 输出 Zarr 存放路径
save_data_path = '/home/ethenj/Real2Sim_System/policy_test/3D-Diffusion-Policy/data/piper_pick_place.zarr'

# 准备保存目录
if os.path.exists(save_data_path):
    cprint(f'Data already exists at {save_data_path}, overwriting.', 'red')
    os.system(f'rm -rf {save_data_path}')
os.makedirs(save_data_path, exist_ok=True)

# 预处理图像到固定大小
def preprocess_image(image_tensor):
    '''
    将图像从 [H,W,3] 调整到 [84,84,3]。
    输入为 Torch tensor，输出 numpy array。
    '''
    # 确保为 float tensor
    if image_tensor.dtype != torch.float32:
        image_tensor = image_tensor.float()
    # 使用 torchvision 进行 resize
    image_tensor = image_tensor.permute(2, 0, 1)  # HWC -> CHW
    image_tensor = torchvision.transforms.functional.resize(image_tensor, (84, 84))
    image_tensor = image_tensor.permute(1, 2, 0)  # CHW -> HWC
    return image_tensor.cpu().numpy().astype(np.uint8)

# 点云裁剪 + 采样函数
def crop_and_sample_pointcloud(pts_np, color_img):
    '''
    输入:
        pts_np: [N,3] numpy array, 点云坐标 (单位米)
        color_img: [H,W,3] numpy array, 对应的彩色图
    返回:
        sampled_pts: [1024,6] numpy array, 下采样后带RGB的点云 (X,Y,Z,R,G,B)
    '''
    # 定义感兴趣区域 (单位米)，根据场景调整
    x_min, x_max = -0.35, 0.35
    y_min, y_max = -0.35, 0.35
    z_min, z_max = 0.0, 3.0
    
    # 过滤 ROI
    mask = (pts_np[:,0] > x_min) & (pts_np[:,0] < x_max) & \
           (pts_np[:,1] > y_min) & (pts_np[:,1] < y_max) & \
           (pts_np[:,2] > z_min) & (pts_np[:,2] < z_max)
    pts_roi = pts_np[mask]  # [M,3]
    M = pts_roi.shape[0]
    
    # 若 ROI 内没有点，返回全零点云
    num_points = 1024*2
    if M == 0:
        return np.zeros((num_points, 6), dtype=np.float32)
    
    # 对 ROI 点数量进行采样
    if M >= num_points:
        # 随机不放回采样
        idx = np.random.choice(M, num_points, replace=False)
        sampled_xyz = pts_roi[idx, :]  # [1024,3]
    else:
        # 点较少时复制一些点
        # 先复制现有所有
        idx1 = np.arange(M)
        # 再随机选取补充
        idx2 = np.random.choice(M, num_points - M, replace=True)
        sampled_idx = np.concatenate([idx1, idx2], axis=0)
        sampled_xyz = pts_roi[sampled_idx, :]  # [1024,3]
    
    # 对采样点求对应的像素坐标获取颜色
    # X = (u - cx) * Z / fx, => u = X*fx/Z + cx
    X = sampled_xyz[:, 0]; Y = sampled_xyz[:, 1]; Z = sampled_xyz[:, 2]
    u = (X * fx / Z + cx).round().astype(int)
    v = (Y * fy / Z + cy).round().astype(int)
    # 限定范围
    u = np.clip(u, 0, width - 1)
    v = np.clip(v, 0, height - 1)
    colors = color_img[v, u, :].astype(np.float32)  # [1024,3], RGB
    
    sampled_pts = np.concatenate([sampled_xyz, colors], axis=1)  # [1024,6]
    return sampled_pts

# 开始读取 HDF5 并转换
episode_files = sorted([
    fname for fname in os.listdir(expert_data_path) if fname.endswith('.hdf5')
])
cprint(f'Found {len(episode_files)} episode files.', 'green')

progress = rich.progress.Progress()
progress.start()

total_count = 0
img_list = []
pc_list = []
depth_list = []
state_list = []
action_list = []
episode_ends = []

global_task = progress.add_task("[cyan]Processing episodes...", total=len(episode_files))
for ep_file in episode_files:
    ep_path = os.path.join(expert_data_path, ep_file)
    with h5py.File(ep_path, 'r') as f:
        # 读取观测数据
        images = np.array(f['observations/images/front'])  # shape [T, H, W, 3]
        qpos = np.array(f['observations/qpos'])           # [T,7]
        actions = np.array(f['action'])                   # [T,7]
        point_clouds = np.array(f['observations/point_cloud'])  # [T, N, 3]

        T = images.shape[0]
        for t in range(T):
            total_count += 1
            color_img = images[t].astype(np.uint8)  # [H,W,3]
            state = qpos[t].astype(np.float32)      # [7]
            action = actions[t].astype(np.float32)  # [7]
            pts = point_clouds[t].astype(np.float32)  # [N,3]
            
            # 生成颜色点云并下采样
            sampled_pts = crop_and_sample_pointcloud(pts, color_img)  # [1024,6]
            
            
            
            # import open3d as o3d
            # import os

            # pcd = o3d.geometry.PointCloud()
            # # 只有 XYZ 坐标 (前三列)
            # pcd.points = o3d.utility.Vector3dVector(sampled_pts[:, :3])
            # # 颜色需要归一化到 [0,1]
            # colors = sampled_pts[:, 3:6] / 255.0
            # pcd.colors = o3d.utility.Vector3dVector(colors)

            # # 指定绝对路径保存目录
            # save_dir = '/home/ethenj/Real2Sim_System/tele_op/data/pointclouds'
            # os.makedirs(save_dir, exist_ok=True)

            # # 拼接文件名
            # ply_path = os.path.join(save_dir, 'output.ply')

            # # 保存点云到绝对路径
            # o3d.io.write_point_cloud(ply_path, pcd)
            # print(f"点云已保存到：{ply_path}")
            # exit(0)
            
            
            # 处理图像至 84x84
            color_torch = torch.from_numpy(color_img).float()  # [H,W,3]
            img_proc = preprocess_image(color_torch)           # [84,84,3]
            # 生成假深度图（全零）
            depth_img = np.zeros((height, width), dtype=np.float32)
            depth_torch = torch.from_numpy(depth_img).unsqueeze(-1)
            depth_proc = preprocess_image(depth_torch)         # [84,84,1]
            depth_proc = depth_proc.astype(np.float32).squeeze(-1)  # [84,84]
            
            img_list.append(img_proc)
            pc_list.append(sampled_pts.astype(np.float64))  # 存为 float64
            depth_list.append(depth_proc.astype(np.float64))
            state_list.append(state)
            action_list.append(action)
    
    episode_ends.append(total_count)
    progress.update(global_task, advance=1)

progress.stop()

# 保存到 Zarr 文件
zarr_root = zarr.group(save_data_path)
zarr_data = zarr_root.create_group('data')
zarr_meta = zarr_root.create_group('meta')

img_arrays = np.stack(img_list, axis=0)
# Zarr expects images with channels last
point_cloud_arrays = np.stack(pc_list, axis=0)
depth_arrays = np.stack(depth_list, axis=0)
action_arrays = np.stack(action_list, axis=0)
state_arrays = np.stack(state_list, axis=0)
episode_ends_array = np.array(episode_ends, dtype=np.int64)

compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
zarr_data.create_dataset('img', data=img_arrays, chunks=(100,84,84,3), dtype='uint8', compressor=compressor)
zarr_data.create_dataset('point_cloud', data=point_cloud_arrays, chunks=(100,1024,6), dtype='float64', compressor=compressor)
zarr_data.create_dataset('depth', data=depth_arrays, chunks=(100,84,84), dtype='float64', compressor=compressor)
zarr_data.create_dataset('action', data=action_arrays, chunks=(100,7), dtype='float32', compressor=compressor)
zarr_data.create_dataset('state', data=state_arrays, chunks=(100,7), dtype='float32', compressor=compressor)
zarr_meta.create_dataset('episode_ends', data=episode_ends_array, chunks=(100,), dtype='int64', compressor=compressor)

cprint(f'img shape: {img_arrays.shape}', 'green')
cprint(f'point_cloud shape: {point_cloud_arrays.shape}', 'green')
cprint(f'depth shape: {depth_arrays.shape}', 'green')
cprint(f'action shape: {action_arrays.shape}', 'green')
cprint(f'state shape: {state_arrays.shape}', 'green')
cprint(f'episode_ends shape: {episode_ends_array.shape}', 'green')
cprint(f'Total frames: {total_count}', 'green')
cprint(f'Saved zarr file to {save_data_path}', 'green')