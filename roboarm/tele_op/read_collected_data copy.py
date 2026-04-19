from piper_sdk import *
import os

import cv2
import numpy as np

import time
import pickle

# from piper_sdk.interface.piper_interface_v2 import ArmJoint
from piper_sdk.piper_msgs.msg_v2.feedback.arm_joint_feedback import ArmMsgJointFeedBack

data_dir = "/home/ethenj/Real2Sim_System/tele_op/data/25-07-23-20/25-07-23-20_0"

MIN_DEPTH = 20  # 20mm
MAX_DEPTH = 10000  # 10000mm

if __name__ == "__main__":
    # Example usage of uuid
    datas = []
    with open(os.path.join(data_dir, "piper_data.pkl"), "rb") as f:
        while True:
            try:
                datas.extend(pickle.load(f))
            except EOFError:
                break
    print(f"Loaded {len(datas)} data entries from piper_data.pkl")
    
    # while True:
    #     # print(f"Loaded data: {data}")
    #     # for item in data:
    #     for data in datas:
    #         # print(data.keys()) # dict_keys(['FK', 'arm', 'end_pose', 'gripper', 'timestamp', 'image_dir'])
    #         # print(f"{data['arm']}")
            
    #         # piper_data = {
    #         #     "FK": piper.GetFK(mode="feedback"),
    #         #     "arm": piper.GetArmJointMsgs(),
    #         #     "end_pose": piper.GetArmEndPoseMsgs(),
    #         #     "gripper": piper.GetArmGripperMsgs(),
    #         # }
            
    #         arm: C_PiperInterface_V2.ArmJoint = data["arm"]
    #         print()
    #         joint = arm.joint_state
    #         #print(f"Joint angles: {joint}")
    #         # for key, value in data.items():
    #         #     print(f"{key}: {value}")
    #         #     # time.sleep(0.1)
    #         #     if key == "image_dir" and value is not None:
    #         #         color_image_path = os.path.join(data_dir, "images", value["color"])
    #         #         depth_image_path = os.path.join(data_dir, "depths", value["depth"])
    #         #         color_image = cv2.imread(color_image_path)
    #         #         depth_data = cv2.imread(depth_image_path, cv2.IMREAD_UNCHANGED)
                    
    #         #         # Process depth data
    #         #         depth_data = depth_data.astype(np.float32)

    #         #         depth_data = np.where((depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH), depth_data, 0)
    #         #         depth_data = depth_data.astype(np.uint16)
    #         #         depth_image = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX)
    #         #         depth_image = cv2.applyColorMap(depth_image.astype(np.uint8), cv2.COLORMAP_JET)
    #         #         depth_image = cv2.addWeighted(color_image, 0.5, depth_image, 0.5, 0)
                    
    #         #         cv2.imshow("Depth Image", depth_image)
    #         #         cv2.waitKey(5)
                    
    #         time.sleep(0.01)
    
    piper = C_PiperInterface_V2("can0")
    piper.ConnectPort()
    piper.EnableArm(motor_num=0xFF, enable_flag=0x02)
    piper.EnableArm(motor_num=7, enable_flag=0x02)
    piper.MotionCtrl_2(0x01, 0x01, 100, 0x00)
    piper.GripperCtrl(0,1000,0x02, 0)
    piper.GripperCtrl(0,1000,0x01, 0)

    # 循环回放下载的每一帧关节
    
    last_cmd = np.zeros(6, dtype=np.float32)  # 用于存储上一个命令角度

    for i, data in enumerate(datas):

        # if i % 20 != 0:
        # time.sleep(0.005)
            # continue
        
        if 'arm' not in data or 'gripper' not in data:
            print(f"[Frame {i}] Missing arm or gripper data, skipping...")
            continue
        arm = data["arm"]
        gripper = data["gripper"]
        # arm.joint_state 的输出类似：
        #   Joint 1:-1404, -1.404
        #   Joint 2: 31219, 31.219
        #   ...
        # 我们要拿出“第二列”当作度数。
    
        lines = str(arm.joint_state).split('\n')
        # 第一行是 "ArmMsgJointFeedBack:"
        # 先跳过 lines[0]
        joint_deg = []  # 用来存储 6 个关节的角度(单位：0.001度)
        for j in range(1, len(lines)):
            line = lines[j].strip()
            parts = line.split(':')
            if len(parts) < 2:
                continue
            vals_str = parts[1].split(',')
            if len(vals_str) < 2:
                continue
            # vals_str[0] 关节角,单位0.001度
            angle_deg_str = vals_str[0].strip()
            try:
                angle_deg = float(angle_deg_str)
            except ValueError:
                angle_deg = 0.0
            joint_deg.append(angle_deg)

        if not joint_deg:
            # 如果解析失败就跳过
            continue

        # 打印查看
        #print(f"[Frame {i}] degrees={joint_deg}")
    
        fb_msgs: C_PiperInterface_V2.ArmJoint = piper.GetArmJointMsgs()
        
        current_state: ArmMsgJointFeedBack = fb_msgs.joint_state
        
        current_joint_deg = np.array([
            current_state.joint_1,
            current_state.joint_2,
            current_state.joint_3,
            current_state.joint_4,
            current_state.joint_5,
            current_state.joint_6
        ])
        current_joint_deg = current_joint_deg * 0.001
        
        error = np.abs(current_joint_deg - last_cmd)
        
        # 打印当前关节角度
        print(f"[Frame {i}] Current Joint Angles: {current_joint_deg}")
        print(f"[Frame {i}] Command Joint Angles: {last_cmd}")
        print(f"[Frame {i}] error: {error}")

        # 先做个防御检查
        if len(joint_deg) < 6:
            continue
        
        # piper.MotionCtrl_2(0x01, 0x01, 100, 0x00)
        # 把关节角(度) => 电机编码
        #  JointCtrl(j0, j1, j2, j3, j4, j5)
        j0 = round(joint_deg[0])
        j1 = round(joint_deg[1])
        j2 = round(joint_deg[2])
        j3 = round(joint_deg[3])
        j4 = round(joint_deg[4])
        j5 = round(joint_deg[5])
        print(f"[Frame {i}] Command Joint Angles (rounded): {j0}, {j1}, {j2}, {j3}, {j4}, {j5}")
        piper.JointCtrl(j0, j1, j2, j3, j4, j5)
        print(f"gripper angle: {gripper.gripper_state.grippers_angle}")
        piper.GripperCtrl(gripper_angle=abs(gripper.gripper_state.grippers_angle), gripper_effort=1000, gripper_code=0x01, set_zero=0)
        
        # self.grippers_angle = grippers_angle
        # self.grippers_effort = grippers_effort
        # self._status_code = status_code
        # self.foc_status = self.FOC_Status()
        
        last_cmd = np.array([j0, j1, j2, j3, j4, j5], dtype=np.float32) * 0.001 # 更新上一个命令角度



        # 稍微给机械臂一些执行时间
        time.sleep(0.01)

    print("Done. All frames have been played back.")
