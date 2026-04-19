import open3d as o3d
import numpy as np
import h5py
import os

# 请修改为你的HDF5文件路径
h5_path = '/home/ethenj/Real2Sim_System/tele_op/data/pick_move_2/episode_0.hdf5'
# 输出PLY文件的保存目录
save_dir = '/home/ethenj/Real2Sim_System/tele_op/data/pointclouds'
os.makedirs(save_dir, exist_ok=True)

# 打开HDF5文件
with h5py.File(h5_path, 'r') as f:
    # 读取点云数据集
    # 假设点云保存在 '/observations/point_cloud'
    point_clouds = np.array(f['/observations/point_cloud'][:])  # 形状 [T, N, 3]

# 遍历每一帧点云，保存为PLY
num_frames = point_clouds.shape[0]
for i in range(num_frames):
    pts = point_clouds[i]  # 第 i 帧的点云，形状 [N,3]
    # 创建Open3D点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    # 可选：给点云设置颜色（这里我们不设置颜色，则默认白色）
    # 如果你有颜色信息，可以设置 pcd.colors = open3d.utility.Vector3dVector(color_array)

    # 构造输出文件名，例如 'frame_0.ply'
    ply_path = os.path.join(save_dir, f'frame_{i}.ply')
    o3d.io.write_point_cloud(ply_path, pcd)
    print(f"Saved frame {i} point cloud to: {ply_path}")