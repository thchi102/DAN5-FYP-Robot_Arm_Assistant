
from piper_sdk import *
import os

import cv2
import numpy as np

from pyorbbecsdk import *
from pyorbbecsdk import (
    Pipeline,
    Config,
    VideoStreamProfile,
    OBSensorType,
    VideoFrame,
    DepthFrame,
)
from img_utils import save_depth_frame, save_color_frame, frame_to_bgr_image

import time
import pickle

import threading

import copy

log_path = None
current_time_stamp = None

piper_data_list = []
piper_data_list_lock = threading.Lock()

current_image = None
current_image_lock = threading.Lock()

recording = False

def callback(piper: C_PiperInterface_V2):
    if not recording:
        return
    
    global piper_data_list, piper_data_list_lock, current_time_stamp, current_image, current_image_lock
    # print("FK:", piper.GetFK(mode="feedback"))
    # print("arm:", piper.GetArmJointMsgs())
    # print("end pose:", piper.GetArmEndPoseMsgs())
    # print("gripper:", piper.GetArmGripperMsgs())
    
    piper_data = {
        "FK": piper.GetFK(mode="feedback"),
        "arm": piper.GetArmJointMsgs(),
        "end_pose": piper.GetArmEndPoseMsgs(),
        "gripper": piper.GetArmGripperMsgs(),
    }
    piper_data = copy.deepcopy(piper_data) ## allocate new memory address for current piper_data
    # print("piper_data:", piper_data)
    timestamps = [piper_data["arm"].time_stamp,
                  piper_data["end_pose"].time_stamp,
                  piper_data["gripper"].time_stamp]
    current_time_stamp = max(timestamps)
    # print("current_time_stamp:", current_time_stamp)
    piper_data["timestamp"] = current_time_stamp
    with current_image_lock:
        piper_data["image_dir"] = current_image
        current_image = None
        # print("current_image:", piper_data["image_dir"])
    with piper_data_list_lock:
        piper_data_list.append(piper_data)
    
last_save_time = 0.0
def piper_data_save_thread():
    global piper_data_list, log_path, current_time_stamp, last_save_time
    last_save_time = time.time()
    while True:
        if not recording:
            time.sleep(0.1)
            continue
        
        if time.time() - last_save_time > 1.0:
            with piper_data_list_lock:
                local_piper_data_list = piper_data_list.copy()
                piper_data_list = []
            if len(local_piper_data_list) > 0:
                # save to file
                with open(log_path, "ab") as f:
                    pickle.dump(local_piper_data_list, f)
                print(f"Saved {len(local_piper_data_list)} piper data entries at {current_time_stamp}")
                if 'timestamp' in local_piper_data_list[-1]:
                    print(f"Current time stamp: {local_piper_data_list[-1]['timestamp']}")
            last_save_time += 1.0
        time.sleep(0.1)


MIN_DEPTH = 20  # 20mm
MAX_DEPTH = 10000  # 10000mm

    # 测试代码
if __name__ == "__main__":

    # setup piper
    piper = C_PiperInterface_V2(can_name='can0')
    piper.ConnectPort()
    
    orbbec_pipeline = Pipeline()
    config = Config()
    enable_sync = True

    profile_list = orbbec_pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
   
    color_profile = profile_list.get_video_stream_profile(1920, 1080, OBFormat.BGR, 30) # type: ignore
    config.enable_stream(color_profile)
    profile_list = orbbec_pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    depth_profile = profile_list.get_video_stream_profile(640, 576, OBFormat.Y16, 30) # type: ignore
    config.enable_stream(depth_profile)
    
    color_intrinsics = color_profile.as_video_stream_profile().get_intrinsic()
    color_distortion = color_profile.as_video_stream_profile().get_distortion()
    
    # depth_intrinsics = depth_profile.as_video_stream_profile().get_intrinsic()
    # depth_distortion = depth_profile.as_video_stream_profile().get_distortion()
    
    print("Color Intrinsics:", color_intrinsics)
    print("Color Distortion:", color_distortion)
    # Color Intrinsics: <OBCameraIntrinsic fx=1123.143799 fy=1122.595825 cx=957.332397 cy=545.953857 width=1920 height=1080>
    # Color Distortion: <OBCameraDistortion k1=0.071532 k2=-0.099753 k3=0.040696 k4=0.000000 k5=0.000000 k6=0.000000 p1=-0.000320 p2=-0.000253>
    
    color_intrinsics_matrix = np.array([
        [color_intrinsics.fx, 0, color_intrinsics.cx],
        [0, color_intrinsics.fy, color_intrinsics.cy],
        [0, 0, 1]
    ], dtype=np.float32)
    
    color_distortion_dict = {'k1': color_distortion.k1, 'k2': color_distortion.k2, 'k3': color_distortion.k3, 'k4': color_distortion.k4, 'k5': color_distortion.k5, 'k6': color_distortion.k6, 'p1': color_distortion.p1, 'p2': color_distortion.p2}

    orbbec_pipeline.enable_frame_sync()
    orbbec_pipeline.start(config)

    align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM) # type: ignore
    
    time.sleep(2)
    
    # start piper data save thread
    piper._data_refresh_callback = callback
    threading.Thread(target=piper_data_save_thread, daemon=True).start()
    
    # main loop (image capture and processing)

    
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    base_log_path = os.path.join(log_dir, time.strftime("%y-%m-%d-%H"))
    suffix = 0
    

    
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    while True:
        
        while True:
            cv2.imshow("", np.zeros((480, 640, 3), dtype=np.uint8))
            print("Press ENTER to start data collection, 'q' or ESC to exit.")
            key = cv2.waitKey(1000)
            if key in [ord('q'), 27]:  # 'q' or ESC key
                print("Exiting...")
                exit()
            elif key == 13:  # ENTER key
                recording = True
                print("Starting data collection...")
                break
        
        while True:
            log_path = base_log_path + '_' + str(suffix) + '.pkl'
            
            if not os.path.exists(log_path):
                print("log_path:", log_path)
                os.makedirs(base_log_path, exist_ok=True)
                img_cnt = 0
                current_image = None
                with piper_data_list_lock:
                    piper_data_list = [{"intrinsics":{"color_intrinsics": copy.deepcopy(color_intrinsics_matrix),
                                                                                        "color_distortion": copy.deepcopy(color_distortion_dict)}}]
                break
            
            suffix += 1
            
        # image_path = os.path.join(log_path, "images")
        # depth_image_path = os.path.join(log_path, "depths")
        # os.makedirs(image_path, exist_ok=True)
        # os.makedirs(depth_image_path, exist_ok=True)
        
        for _ in range(10):
            frames = orbbec_pipeline.wait_for_frames(100)
            
        counter = 0
        # time0 = 0
        time2 = 0
        while True:
            time0 = time.time_ns()
            if time.time() - last_save_time > 5.0:
                print("piper data save thread is not running...")
                print("piper data save thread is not running...")
                print("piper data save thread is not running...")
                
            frames = orbbec_pipeline.wait_for_frames(100)
            time1 = time.time_ns()
            time_diff = time1 - time0
            # print(f"Frame wait time: {time_diff / 1e6:.2f} ms")
            if not frames:
                continue
            frames = align_filter.process(frames)
            if not frames:
                print("No frames received or frames could not be aligned")
                continue
            frames  = frames.as_frame_set()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            # if not color_frame or not depth_frame:
                # continue
            if color_frame is None:
                print("No color frame received")
                continue
            if depth_frame is None:
                print("No depth frame received")
                continue

            color_image = frame_to_bgr_image(color_frame)
            if color_image is None:
                print("Failed to convert frame to image")
                continue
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
            time4 = time.time_ns()
            time_diff = time4 - time1
            # print(f"Frame processing time: {time_diff / 1e6:.2f} ms")
            
            # cv2.imwrite(color_path, color_image)
            # cv2.imwrite(depth_path, depth_data.astype(np.uint16))
            time3 = time.time_ns() 
            time_diff = time3 - time4
            # print(f"Image save time: {time_diff / 1e6:.2f} ms")
            
            ## visualization ##
            depth_data = np.where((depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH), depth_data, 0)
            depth_data = depth_data.astype(np.uint16)
            
            img_cnt += 1
            if img_cnt % 100 == 0:
                print(f"Captured {img_cnt} images")
                # print(f"Saved images: {color_path}, {depth_path}")
            with current_image_lock:
                # current_image = {
                #     "color": f"color_{img_cnt}.png",
                #     "depth": f"depth_{img_cnt}.png",
                # }
                current_image = {
                    "color": copy.deepcopy(color_image),
                    "depth": copy.deepcopy(depth_data)
                }
                
            depth_image = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX)
            depth_image = cv2.applyColorMap(depth_image.astype(np.uint8), cv2.COLORMAP_JET)
            depth_image = cv2.addWeighted(color_image, 0.5, depth_image, 0.5, 0)

            cv2.imshow("SyncAlignViewer", depth_image)
            # if cv2.waitKey(1) in [ord('q'), ESC_KEY]:
                # break
            key = cv2.waitKey(1)
            
            if key in [ord('q'), 27]:  # 'q' or ESC key
                exit()
                
            elif key == 13: # ENTER key
                print("Continuing to next epsoid ...")
                recording = False
                break
            
            time2_ = time.time_ns()
            
            time_diff = time2_ - time1
            # print(f"Post processing time: {time_diff / 1e6:.2f} ms")
            
            time_diff = time2_ - time2
            counter += 1
            print(f"Total processing time: {(time_diff) / 1e6:.2f} ms {counter} frames")
            time2 = time2_
            
        cv2.destroyAllWindows()
    
    
    