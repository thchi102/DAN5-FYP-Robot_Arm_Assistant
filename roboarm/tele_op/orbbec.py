from pyorbbecsdk import *
from pyorbbecsdk import (
    Pipeline,
    Config,
    VideoStreamProfile,
    OBSensorType,
    VideoFrame,
    DepthFrame,
)
# from img_utils import save_depth_frame, save_color_frame, frame_to_bgr_image

import cv2
import numpy as np

from typing import Union, Any, Optional

import time

import torch


def frame_to_bgr_image(frame: VideoFrame) -> Union[Optional[np.array], Any]:
    width = frame.get_width()
    height = frame.get_height()
    color_format = frame.get_format()
    data = np.asanyarray(frame.get_data())
    image = np.zeros((height, width, 3), dtype=np.uint8)
    if color_format == OBFormat.RGB:
        image = np.resize(data, (height, width, 3))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif color_format == OBFormat.BGR:
        image = np.resize(data, (height, width, 3))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif color_format == OBFormat.YUYV:
        image = np.resize(data, (height, width, 2))
        image = cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUYV)
    elif color_format == OBFormat.MJPG:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    elif color_format == OBFormat.I420:
        image = i420_to_bgr(data, width, height)
        return image
    elif color_format == OBFormat.NV12:
        image = nv12_to_bgr(data, width, height)
        return image
    elif color_format == OBFormat.NV21:
        image = nv21_to_bgr(data, width, height)
        return image
    elif color_format == OBFormat.UYVY:
        image = np.resize(data, (height, width, 2))
        image = cv2.cvtColor(image, cv2.COLOR_YUV2BGR_UYVY)
    else:
        print("Unsupported color format: {}".format(color_format))
        return None
    return image

class OrbbecCamera:
    def __init__(self, enable_depth: bool = True):
        
        self.MIN_DEPTH = 20 # in mm
        self.MAX_DEPTH = 10000
        
        self.enable_depth = enable_depth
        self.pipeline = Pipeline()
        self.config = Config()
        self.profile_list = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)

        color_profile = self._select_video_profile(
            self.profile_list,
            candidates=[
                (1920, 1080, OBFormat.BGR, 30),
                (1920, 1080, OBFormat.MJPG, 30),
                (1920, 1080, OBFormat.RGB, 30),
                (1280, 720, OBFormat.BGR, 30),
                (1280, 720, OBFormat.MJPG, 30),
                (1280, 720, OBFormat.RGB, 30),
                (640, 480, OBFormat.BGR, 30),
                (640, 480, OBFormat.MJPG, 30),
                (640, 480, OBFormat.RGB, 30),
            ],
            stream_name="color",
        )
        self.config.enable_stream(color_profile)

        depth_profile = None
        if self.enable_depth:
            profile_list = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            depth_profile = self._select_video_profile(
                profile_list,
                candidates=[
                    (640, 576, OBFormat.Y16, 30),
                    (640, 480, OBFormat.Y16, 30),
                    (848, 480, OBFormat.Y16, 30),
                    (1280, 720, OBFormat.Y16, 30),
                    (320, 240, OBFormat.Y16, 30),
                ],
                stream_name="depth",
            )
            self.config.enable_stream(depth_profile)
        
        self.color_intrinsics = color_profile.as_video_stream_profile().get_intrinsic()
        self.color_distortion = color_profile.as_video_stream_profile().get_distortion()
        
        # depth_intrinsics = depth_profile.as_video_stream_profile().get_intrinsic()
        # depth_distortion = depth_profile.as_video_stream_profile().get_distortion()
        
        print("Color Intrinsics:", self.color_intrinsics)
        print("Color Distortion:", self.color_distortion)
        # Color Intrinsics: <OBCameraIntrinsic fx=1123.143799 fy=1122.595825 cx=957.332397 cy=545.953857 width=1920 height=1080>
        # Color Distortion: <OBCameraDistortion k1=0.071532 k2=-0.099753 k3=0.040696 k4=0.000000 k5=0.000000 k6=0.000000 p1=-0.000320 p2=-0.000253>
        
        self.color_intrinsics_matrix = np.array([
            [self.color_intrinsics.fx, 0, self.color_intrinsics.cx],
            [0, self.color_intrinsics.fy, self.color_intrinsics.cy],
            [0, 0, 1]
        ], dtype=np.float32)
        
        self.w2c = np.array([
            [-0.6766167, -0.73461259,-0.05034067,0.16524805],
            [ 0.56564765,-0.56232551,0.60318551,0.02791172],
            [-0.47141551,0.37965031,0.79601072,0.88813674],
            [ 0.,0.,0.,1.]
        ], dtype=np.float32)
        
        # rotate 180 degree around x axis
        R_flip = np.array([
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        self.w2c = self.w2c @ R_flip
        
        self.c2w = np.linalg.inv(self.w2c)
        
        # Y range 0.46 0.20
        # X range 0.54 0.32
        
        self.crop_range = np.array([
            [-0.30, 0.54],
            [-0.46, 0.20],
            [-0.1, 0.5]
        ])
        
        self.color_distortion_dict = {'k1': self.color_distortion.k1, 'k2': self.color_distortion.k2, 'k3': self.color_distortion.k3, 'k4': self.color_distortion.k4, 'k5': self.color_distortion.k5, 'k6': self.color_distortion.k6, 'p1': self.color_distortion.p1, 'p2': self.color_distortion.p2}

        if self.enable_depth:
            self.pipeline.enable_frame_sync()
        self.pipeline.start(self.config)

        self.align_filter = None
        if self.enable_depth:
            self.align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM) # type: ignore
        
        time.sleep(2)

    def _select_video_profile(self, profile_list, candidates, stream_name: str):
        for width, height, fmt, fps in candidates:
            try:
                profile = profile_list.get_video_stream_profile(width, height, fmt, fps)  # type: ignore
                print(f"Selected {stream_name} profile: {width}x{height} {fmt} {fps}fps")
                return profile
            except Exception:
                continue

        if hasattr(profile_list, "get_default_video_stream_profile"):
            try:
                profile = profile_list.get_default_video_stream_profile()  # type: ignore
                print(f"Selected default {stream_name} profile: {profile}")
                return profile
            except Exception:
                pass

        if hasattr(profile_list, "get_profile_count") and hasattr(profile_list, "get_profile"):
            try:
                count = profile_list.get_profile_count()  # type: ignore
                if count > 0:
                    profile = profile_list.get_profile(0)  # type: ignore
                    print(f"Selected first {stream_name} profile from list: {profile}")
                    return profile
            except Exception:
                pass

        raise RuntimeError(
            f"No compatible {stream_name} stream profile found. "
            "Please check available profiles in OrbbecViewer and update the candidates list."
        )
        
    def get_frame(self):
        while True:
            frames = self.pipeline.wait_for_frames(100)

            if not frames:
                continue
            if self.enable_depth and self.align_filter is not None:
                aligned = self.align_filter.process(frames)
                if not aligned:
                    print("No frames received or frames could not be aligned; using unaligned frames")
                    frameset = frames.as_frame_set()
                else:
                    frameset = aligned.as_frame_set()
            else:
                frameset = frames.as_frame_set()

            color_frame = frameset.get_color_frame()
            depth_frame = frameset.get_depth_frame() if self.enable_depth else None

            if color_frame is None:
                print("No color frame received")
                continue
            if self.enable_depth and depth_frame is None:
                print("No depth frame received")
                continue

            color_image = frame_to_bgr_image(color_frame)
            if color_image is None:
                print("Failed to convert frame to image")
                continue
            depth_data = None
            if self.enable_depth and depth_frame is not None:
                try:
                    depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(
                        (depth_frame.get_height(), depth_frame.get_width()))
                except ValueError:
                    print("Failed to reshape depth data")
                    continue
                depth_data = depth_data.astype(np.float32) * depth_frame.get_depth_scale()
            # color_path = os.path.join(image_path, f"color_{img_cnt}.png")
            # depth_path = os.path.join(depth_image_path, f"depth_{img_cnt}.png")
            color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            color_image = color_image.astype(np.uint8)
            
            if depth_data is not None:
                depth_data = np.where((depth_data > self.MIN_DEPTH) & (depth_data < self.MAX_DEPTH), depth_data, 0)
                depth_data = depth_data.astype(np.uint16)
            
            frame_dict = {'color': color_image, 'depth': depth_data}
            
            return frame_dict
        
def depth_to_pointcloud(rgb, depth, fx, fy, cx, cy, num_pts = 10000):
    H, W = depth.shape
    device = depth.device

    # 创建像素网格
    u = torch.arange(0, W, device=device).view(1, -1).expand(H, W)
    v = torch.arange(0, H, device=device).view(-1, 1).expand(H, W)

    # 计算三维坐标
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    # 拼接为点云 [N, 3]
    xyz = torch.stack((x, y, z), dim=2).reshape(-1, 3)

    # 获取颜色信息 [N, 3]
    rgb_flat = rgb.reshape(-1, 3)

    # 合并为彩色点云 [N, 6]
    pointcloud = torch.cat((xyz, rgb_flat), dim=1)
    
    # remove points with zero depth
    pointcloud = pointcloud[pointcloud[:, 2] > 0.01] # 过滤掉深度小于0.01的点
    pointcloud = pointcloud[pointcloud[:, 2] < 1.2]  # 过滤掉深度大于1.2的点
    
    sample_indices = torch.randperm(pointcloud.shape[0])[:num_pts]
    pointcloud = pointcloud[sample_indices]

    return pointcloud  # 每行是 [x, y, z, R, G, B]


def depth_to_pointcloud_batch(rgb, depth, fx, fy, cx, cy, num_pts=262144):
    """
    rgb:   (B, H, W, 3)
    depth: (B, H, W)
    fx, fy, cx, cy: float
    num_pts: int
    Return: (B, num_pts, 6)  # [x,y,z,r,g,b], 不足用0补齐
    """
    B, H, W = depth.shape
    # print(f"depth_to_pointcloud_batch: B={B}, H={H}, W={W}, num_pts={num_pts}")
    # print("depth_to_pointcloud_batch: fx, fy, cx, cy =", fx, fy, cx, cy)
    device = depth.device

    # 创建像素网格
    u = torch.arange(W, device=device).view(1, 1, W).expand(B, H, W)
    v = torch.arange(H, device=device).view(1, H, 1).expand(B, H, W)

    # 计算三维坐标
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    # [B, H, W, 3]
    xyz = torch.stack((x, y, z), dim=-1)
    rgb = rgb.float()  # 如果是uint8会自动转float

    # 展平成 [B, H*W, 3]
    xyz_flat = xyz.reshape(B, -1, 3)
    rgb_flat = rgb.reshape(B, -1, 3)

    # 合并 [B, H*W, 6]
    pc = torch.cat((xyz_flat, rgb_flat), dim=-1)

    # 有效点mask [B, H*W]
    mask = (xyz_flat[..., 2] > 0.01) & (xyz_flat[..., 2] < 1.2)  # [B, H*W]

    # 采样下标
    out_pc = torch.zeros(B, num_pts, 6, device=device)
    for b in range(B):
        valid = mask[b].nonzero(as_tuple=False).squeeze(1)  # 有效点的下标
        n_valid = valid.shape[0]
        if n_valid == 0:
            print("Warning: no valid points in batch", b)
            continue
        if n_valid >= num_pts:
            idx = torch.randperm(n_valid, device=device)[:num_pts]
            select_idx = valid[idx]
            out_pc[b, :] = pc[b, select_idx]
        else:
            # select_idx = torch.cat([
            #     valid,
            #     valid[torch.randint(0, n_valid, (num_pts - n_valid,), device=device)]
            # ])
            # 0 pad
            idx = torch.randperm(n_valid, device=device)
            select_idx = valid[idx]
            out_pc[b, :n_valid] = pc[b, select_idx]

    return out_pc

def depth_to_pointcloud_world_batch(rgb, depth, fx, fy, cx, cy, extrinsics, num_pts=262144, crop_range=None):
    
    B, H, W = depth.shape
    # print(f"depth_to_pointcloud_batch: B={B}, H={H}, W={W}, num_pts={num_pts}")
    # print("depth_to_pointcloud_batch: fx, fy, cx, cy =", fx, fy, cx, cy)
    device = depth.device

    # 创建像素网格
    u = torch.arange(W, device=device).view(1, 1, W).expand(B, H, W)
    v = torch.arange(H, device=device).view(1, H, 1).expand(B, H, W)

    # 计算三维坐标
    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    # [B, H, W, 3]
    xyz = torch.stack((x, y, z), dim=-1)
    rgb = rgb.float()  # 如果是uint8会自动转float

    # 展平成 [B, H*W, 3]
    xyz_flat = xyz.reshape(B, -1, 3)
    rgb_flat = rgb.reshape(B, -1, 3)

    # 合并 [B, H*W, 6]
    pc = torch.cat((xyz_flat, rgb_flat), dim=-1)
    
    if extrinsics.shape[0] != B:
        extrinsics = extrinsics.expand(B, -1, -1)
        
    # avioid for loop
    R = extrinsics[:, :3, :3]  # (B, 3, 3)
    T = extrinsics[:, :3, 3:]  # (B, 3, 1)
    xyz_world = R @ xyz_flat.permute(0, 2, 1) + T  # (B, 3, H*W)
    pc = torch.cat([xyz_world.permute(0, 2, 1), rgb_flat], dim=-1)  # (B, H*W, 6)

    # 有效点mask [B, H*W]
    # mask = (xyz_flat[..., 2] > 0.01) & (xyz_flat[..., 2] < 1.2)  # [B, H*W]
    if crop_range is not None:
        x_crop = crop_range[0]
        y_crop = crop_range[1]
        z_crop = crop_range[2]
        
        mask = (pc[:, :, 0] > x_crop[0]) & (pc[:, :, 0] < x_crop[1]) & \
        (pc[:, :, 1] > y_crop[0]) & (pc[:, :, 1] < y_crop[1]) & \
        (pc[:, :, 2] > z_crop[0]) & (pc[:, :, 2] < z_crop[1])


    # 采样下标
    out_pc = torch.zeros(B, num_pts, 6, device=device)
    for b in range(B):
        valid = mask[b].nonzero(as_tuple=False).squeeze(1)  # 有效点的下标
        n_valid = valid.shape[0]
        if n_valid == 0:
            print("Warning: no valid points in batch", b)
            continue
        if n_valid >= num_pts:
            idx = torch.randperm(n_valid, device=device)[:num_pts]
            select_idx = valid[idx]
            out_pc[b, :] = pc[b, select_idx]
        else:
            # select_idx = torch.cat([
            #     valid,
            #     valid[torch.randint(0, n_valid, (num_pts - n_valid,), device=device)]
            # ])
            # 0 pad
            idx = torch.randperm(n_valid, device=device)
            select_idx = valid[idx]
            out_pc[b, :n_valid] = pc[b, select_idx]

    
    # B = pc_batch.shape[0]
    # device = pc_batch.device
    # pc_world_batch = torch.zeros_like(pc_batch)
    

    
    # # avioid for loop
    # R = extrinsics[:, :3, :3]  # (B, 3, 3)
    # T = extrinsics[:, :3, 3:]  # (B, 3, 1)
    # xyz = pc_batch[:, :, :3].permute(0, 2, 1)  # (B, 3, num_pts)
    # rgb = pc_batch[:, :, 3:]  # (B, num_pts, 3)
    # # print("R shape:", R.shape)
    # # print("T shape:", T.shape)
    # # print("xyz shape:", xyz.shape)
    # xyz_world = torch.bmm(R, xyz) + T  # (B, 3, num_pts)
    # pc_world_batch = torch.cat([xyz_world.permute(0, 2, 1), rgb], dim=-1)  # (B, num_pts, 6)
    
    # if crop_range is not None:
    #     x_crop = crop_range[0]
    #     y_crop = crop_range[1]
    #     z_crop = crop_range[2]
        
    #     mask = (pc_world_batch[:, :, 0] > x_crop[0]) & (pc_world_batch[:, :, 0] < x_crop[1]) & \
    #     (pc_world_batch[:, :, 1] > y_crop[0]) & (pc_world_batch[:, :, 1] < y_crop[1]) & \
    #     (pc_world_batch[:, :, 2] > z_crop[0]) & (pc_world_batch[:, :, 2] < z_crop[1])
    
    #     pc_world_batch = pc_world_batch * mask.unsqueeze(-1)
    
    return out_pc

def resize_img(image, target_size, is_depth=False):
    target_width, target_height = target_size
    target_ratio = target_width / target_height
    if len(image.shape) == 2:
        image = image[:, :, np.newaxis]
    height, width, _ = image.shape
    current_ratio = width / height
    if current_ratio > target_ratio:
        # Image is wider than target ratio
        new_width = int(target_ratio * height)
        # print("new_width:", new_width)
        offset = (width - new_width) // 2
        cropped_image = image[:, offset:offset + new_width, :]
    else:
        # Image is taller than target ratio
        new_height = int(width / target_ratio)
        # print("new_height:", new_height)
        offset = (height - new_height) // 2
        cropped_image = image[offset:offset + new_height, :, :]
    if is_depth:
        interpolation=cv2.INTER_NEAREST
    else:
        interpolation=cv2.INTER_AREA
    resized_image = cv2.resize(cropped_image, (target_width, target_height), interpolation=interpolation)
    # resized_image = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)
    return resized_image

def resize_intrinsics(K, image_shape, target_size):
    """
    K: 原始内参矩阵 (3x3)
    image_shape: (height, width)
    target_size: (target_width, target_height)
    """
    import numpy as np
    
    width, height = image_shape
    target_width, target_height = target_size
    target_ratio = target_width / target_height
    current_ratio = width / height

    # 取出原始主点和焦距
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # 中心裁剪
    if current_ratio > target_ratio:
        # 裁剪宽
        new_width = int(target_ratio * height)
        offset = (width - new_width) // 2
        cx_new = cx - offset
        cy_new = cy
        w_crop, h_crop = new_width, height
    else:
        # 裁剪高
        new_height = int(width / target_ratio)
        offset = (height - new_height) // 2
        cx_new = cx
        cy_new = cy - offset
        w_crop, h_crop = width, new_height

    # 缩放
    scale_x = target_width / w_crop
    scale_y = target_height / h_crop

    fx_new = fx * scale_x
    fy_new = fy * scale_y
    cx_new = cx_new * scale_x
    cy_new = cy_new * scale_y

    K_new = np.array([
        [fx_new, 0,     cx_new],
        [0,     fy_new, cy_new],
        [0,     0,      1     ]
    ])
    return K_new



        