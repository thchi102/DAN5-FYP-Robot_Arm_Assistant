# ******************************************************************************
#  Copyright (c) 2024 Orbbec 3D Technology, Inc
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http:# www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
# ******************************************************************************

import os
import numpy as np

import open3d as o3d

from pyorbbecsdk import *

save_points_dir = os.path.join(os.getcwd(), "data", "point_clouds")
if not os.path.exists(save_points_dir):
    os.mkdir(save_points_dir)

def main():
    pipeline = Pipeline()
    config = Config()
    
    profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
   
    color_profile = profile_list.get_video_stream_profile(1920, 1080, OBFormat.BGR, 30)
    config.enable_stream(color_profile)
    profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    depth_profile = profile_list.get_video_stream_profile(640, 576, OBFormat.Y16, 30)
    config.enable_stream(depth_profile)

    pipeline.enable_frame_sync()
    pipeline.start(config)
    
    #camera_param = pipeline.get_camera_param()
    align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
    point_cloud_filter = PointCloudFilter()
    #point_cloud_filter.set_camera_param(camera_param)

    while True:
        frames = pipeline.wait_for_frames(100)
        if frames is None:
            continue
        
        depth_frame = frames.get_depth_frame()
        if depth_frame is None:
            continue
        
        color_frame = frames.get_color_frame()
        
        frame = align_filter.process(frames)
        #scale = depth_frame.get_depth_scale()
        #point_cloud_filter.set_position_data_scaled(scale)
        if frame is None:
            print("No aligned frame available.")
            continue

        point_format = OBFormat.RGB_POINT
        point_cloud_filter.set_create_point_format(point_format)
        point_cloud_frame = point_cloud_filter.process(frame)
        if point_cloud_frame is None:
            continue
        #save point cloud
        points = point_cloud_filter.calculate(point_cloud_frame)
        
        if points is None:
            print("No points in point cloud frame.")
            continue
        
        print(f"Point cloud size: {points.shape[0]} points")
        print(points.shape)

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(points[:, :3] / 1000.0)
        pc.colors = o3d.utility.Vector3dVector(points[:, 3:] / 255.0) 
        
        # Save the point cloud to a PLY file
        ply_file_path = os.path.join(save_points_dir, "point_cloud.ply")
        print(f"Saving point cloud to {ply_file_path}")
        o3d.io.write_point_cloud(ply_file_path, pc)
        
        # save_point_cloud_to_ply(os.path.join(save_points_dir, "point_cloud.ply"), point_cloud_frame)
        #save mesh to point cloud
        #save_point_cloud_to_ply(os.path.join(save_points_dir, "point_cloud.ply"), point_cloud_frame, False, True, 50)        
        break
    print("stop pipeline")
    pipeline.stop()


if __name__ == "__main__":
    main()