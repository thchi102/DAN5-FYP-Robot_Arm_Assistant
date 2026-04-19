#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 HDF5 格式的演示数据（包含 qpos, action, point_cloud）转换为 Zarr 存储，以供 3D 扩散策略训练使用。
示例假设每个 HDF5 文件(i.e.一个episode)包含：
  /observations/qpos      (shape [T, state_dim], float32)
  /action                 (shape [T, action_dim], float32)
  /observations/point_cloud (shape [T, N, 3], float32)  # 每帧的点云数据
输出Zarr目录结构：
  save_dir/
    data/
      state       -> [T_total, state_dim]
      action      -> [T_total, action_dim]
      point_cloud -> [T_total, N, 3]
    meta/
      episode_ends -> [num_episodes] (每个episode结束在拼接数组中的索引位置)
"""
import os
import argparse
import numpy as np
import h5py
import zarr

def convert_hdf5_to_zarr(demo_dir, save_dir):
    # 查找所有 HDF5 文件
    hf_files = sorted([f for f in os.listdir(demo_dir) if f.endswith('.h5') or f.endswith('.hdf5')])
    if not hf_files:
        print(f"Error: 目录 {demo_dir} 中没有找到 HDF5 文件 (后缀 .h5 或 .hdf5)。")
        return

    # 如果目标目录已存在，删除重建
    if os.path.exists(save_dir):
        print(f"目录 {save_dir} 已存在，删除并重建...")
        import shutil
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    state_list = []
    action_list = []
    pc_list = []
    episode_ends = []
    total_len = 0

    for hf_name in hf_files:
        hf_path = os.path.join(demo_dir, hf_name)
        print(f"Processing {hf_path} ...")
        with h5py.File(hf_path, 'r') as hf:
            # 读取状态和动作
            if '/observations/qpos' in hf:
                states = hf['/observations/qpos'][:].astype(np.float32)  # shape [T, state_dim]
            else:
                raise KeyError(f"'observations/qpos' not found in {hf_path}")
            if '/action' in hf:
                actions = hf['/action'][:].astype(np.float32)           # shape [T, action_dim]
            else:
                raise KeyError(f"'action' not found in {hf_path}")

            # 读取点云数据
            # 假设点云数据保存在 '/observations/point_cloud'，形状 [T, N, 3]
            if '/observations/point_cloud' in hf:
                point_cloud = hf['/observations/point_cloud'][:]  # already float32 hopefully
                # 校验维度：T must match
                assert point_cloud.shape[0] == states.shape[0], \
                    f"点云帧数 {point_cloud.shape[0]} 与状态帧数 {states.shape[0]} 不一致"
            else:
                # 如果 HDF5 中没有 point_cloud，抛出异常或提示
                raise KeyError(f"'observations/point_cloud' not found in {hf_path}."
                               " DP3 需要点云数据来训练。请确保采集脚本中包含深度或点云信息。")

            # 累加到列表
            state_list.append(states)
            action_list.append(actions)
            pc_list.append(point_cloud)

            # 更新 episode_ends
            length = states.shape[0]
            total_len += length
            episode_ends.append(total_len)

    # 拼接所有轨迹数据
    all_states = np.concatenate(state_list, axis=0)    # shape [T_total, state_dim]
    all_actions = np.concatenate(action_list, axis=0)  # [T_total, action_dim]
    all_pcs = np.concatenate(pc_list, axis=0)          # [T_total, N, 3]
    episode_ends = np.array(episode_ends, dtype=np.int64)

    print("拼接完成，准备写入 Zarr：")
    print(f"  state (所有状态): shape={all_states.shape}, dtype={all_states.dtype}")
    print(f"  action: shape={all_actions.shape}, dtype={all_actions.dtype}")
    print(f"  point_cloud: shape={all_pcs.shape}, dtype={all_pcs.dtype}")
    print(f"  episode_ends: {episode_ends.tolist()}")

    # 创建 Zarr 存储容器
    zroot = zarr.open(save_dir, mode='w')
    zdata = zroot.create_group('data')
    zmeta = zroot.create_group('meta')

    # 压缩参数 (可根据需要调整)
    compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)

    # 设置数据块大小 (这里示例按 500 帧切块)
    chunk_frames = 500
    state_dim = all_states.shape[1]
    action_dim = all_actions.shape[1]
    # 每帧点云点数
    num_points = all_pcs.shape[1]
    state_chunks = (chunk_frames, state_dim)
    action_chunks = (chunk_frames, action_dim)
    pc_chunks = (chunk_frames, num_points, 3)

    # 写入 Zarr 数据集
    zdata.create_dataset('state', data=all_states, chunks=state_chunks,
                         dtype=all_states.dtype, compressor=compressor)
    zdata.create_dataset('action', data=all_actions, chunks=action_chunks,
                         dtype=all_actions.dtype, compressor=compressor)
    zdata.create_dataset('point_cloud', data=all_pcs, chunks=pc_chunks,
                         dtype=all_pcs.dtype, compressor=compressor)
    zmeta.create_dataset('episode_ends', data=episode_ends,
                         dtype='int64', compressor=compressor)

    print(f"Zarr 数据集已创建并保存到: {save_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert HDF5 dataset to Zarr for DP3 training")
    
    # 添加默认值
    parser.add_argument('--demo_dir', 
                        type=str, 
                        default='/home/ethenj/Real2Sim_System/tele_op/data/pick_move_2',
                        help="HDF5 文件所在目录 (每个 .h5 或 .hdf5 为一个 episode)")
    parser.add_argument('--save_dir', 
                        type=str, 
                        default='/home/ethenj/Real2Sim_System/policy_test/3D-Diffusion-Policy/data/piper_pick_place.zarr',
                        help="输出 Zarr 存储目录，将被创建或覆盖")
    
    args = parser.parse_args()
    
    # 打印使用的参数
    print(f"使用的参数:")
    print(f"  demo_dir: {args.demo_dir}")
    print(f"  save_dir: {args.save_dir}")
    print()
    
    convert_hdf5_to_zarr(args.demo_dir, args.save_dir)