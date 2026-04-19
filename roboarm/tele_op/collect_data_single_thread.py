

import os

import cv2
import numpy as np

import time
import pickle

import threading

import copy

from orbbec import OrbbecCamera
from piper import Piper

log_path = None
current_time_stamp = None

piper_data_list = []
piper_data_list_lock = threading.Lock()

current_image = None
# current_image_lock = threading.Lock()

recording = False


# def callback(piper: C_PiperInterface_V2):
#     if not recording:
#         return
    
#     global piper_data_list, piper_data_list_lock, current_time_stamp, current_image, current_image_lock
#     # print("FK:", piper.GetFK(mode="feedback"))
#     # print("arm:", piper.GetArmJointMsgs())
#     # print("end pose:", piper.GetArmEndPoseMsgs())
#     # print("gripper:", piper.GetArmGripperMsgs())
    
#     piper_data = {
#         "FK": piper.GetFK(mode="feedback"),
#         "arm": piper.GetArmJointMsgs(),
#         "end_pose": piper.GetArmEndPoseMsgs(),
#         "gripper": piper.GetArmGripperMsgs(),
#     }
#     piper_data = copy.deepcopy(piper_data) ## allocate new memory address for current piper_data
#     # print("piper_data:", piper_data)
#     timestamps = [piper_data["arm"].time_stamp,
#                   piper_data["end_pose"].time_stamp,
#                   piper_data["gripper"].time_stamp]
#     current_time_stamp = max(timestamps)
#     # print("current_time_stamp:", current_time_stamp)
#     piper_data["timestamp"] = current_time_stamp
#     with current_image_lock:
#         piper_data["image_dir"] = current_image
#         current_image = None
#         # print("current_image:", piper_data["image_dir"])
#     with piper_data_list_lock:
#         piper_data_list.append(piper_data)
    
last_save_time = 0.0
def piper_data_save_thread():
    global piper_data_list, log_path, current_time_stamp, last_save_time
    last_save_time = time.time()
    while True:
        if not recording:
            time.sleep(0.1)
            last_save_time = time.time()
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

    orbbec = OrbbecCamera()
    piper = Piper()
    
    time.sleep(2)
    
    # start piper data save thread
    # piper._data_refresh_callback = callback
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
                    piper_data_list = [{"intrinsics":{"color_intrinsics": copy.deepcopy(orbbec.color_intrinsics_matrix),"color_distortion": copy.deepcopy(orbbec.color_distortion_dict)}}]
                break
            
            suffix += 1
            
        # image_path = os.path.join(log_path, "images")
        # depth_image_path = os.path.join(log_path, "depths")
        # os.makedirs(image_path, exist_ok=True)
        # os.makedirs(depth_image_path, exist_ok=True)
        
        for _ in range(10):
            frames = orbbec.get_frame()
            
        counter = 0
        # time0 = 0
        time2 = 0
        
        last_time_stamp = 0
        while True:
            piper_raw_data = piper.get_raw_data()
            arm_pose = piper.get_arm_pos()
            
            frames = orbbec.get_frame()
            
            current_image = {
                    "color": copy.deepcopy(frames['color']),
                    "depth": copy.deepcopy(frames['depth'])
                }
            piper_data = piper_raw_data
            current_time_stamp = piper_raw_data['arm'].time_stamp
            piper_data['arm_pose'] = arm_pose
            piper_data['image_dir'] = current_image
            piper_data["timestamp"] = current_time_stamp
            
            assert last_time_stamp != current_time_stamp, "piper data is not refreshing"
            last_time_stamp = current_time_stamp
            
            with piper_data_list_lock:
                piper_data_list.append(piper_data)
            
            img_cnt += 1
            if img_cnt % 100 == 0:
                print(f"Captured {img_cnt} images")
                # print(f"Saved images: {color_path}, {de
                # pth_path}")
                
            depth_image = cv2.normalize(frames['depth'], None, 0, 255, cv2.NORM_MINMAX)
            depth_image = cv2.applyColorMap(depth_image.astype(np.uint8), cv2.COLORMAP_JET)
            depth_image = cv2.addWeighted(frames['color'], 0.5, depth_image, 0.5, 0)

            cv2.imshow("SyncAlignViewer", depth_image)
            # if cv2.waitKey(1) in [ord('q'), ESC_KEY]:
                # break
            key = cv2.waitKey(1)
            
            if key in [ord('q'), 27]:  # 'q' or ESC key
                cv2.destroyAllWindows()
                exit()
                
            elif key == 13: # ENTER key
                print("Continuing to next epsoid ...")
                recording = False
                break
            
        cv2.destroyAllWindows()
    
    
    