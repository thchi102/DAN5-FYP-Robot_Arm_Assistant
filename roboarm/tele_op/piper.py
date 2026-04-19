from piper_sdk import *
import copy
# import torch
import time
import numpy as np
from piper_sdk.piper_msgs.msg_v2.transmit.arm_joint_ctrl import ArmMsgJointCtrl

class Piper:
    def __init__(self, can_name='can0', type='slave'):
        self.interface = C_PiperInterface_V2(can_name)
        self.interface.ConnectPort()
        # self.interface.DisconnectPort()
        # self.interface.ConnectPort(can_init=True, piper_init=True, start_thread=True)
        
        
        self.arm_type = type
        
        time.sleep(0.5)
        
        if self.arm_type == 'slave':
            self.joint_spd_limit = np.zeros(6, dtype=np.float32)
            allMotorAngleLimitMaxSpd = self.interface.GetAllMotorAngleLimitMaxSpd()
            
            for i in range(6):
                self.joint_spd_limit[i] = allMotorAngleLimitMaxSpd.all_motor_angle_limit_max_spd.motor[i+1].max_joint_spd * 0.001  # convert to rad/s
            self.joint_spd_limit[5] = 0.9
                
            print(f"Joint speed limit (rad/s): {self.joint_spd_limit}")
    # def init(self):
    #     self.interface.init()
    
    def reset(self):
        assert self.arm_type == 'slave', "Only slave arm can be reset"
        
        # self.interface.GripperCtrl(gripper_angle= 0, 
        #             gripper_effort= 1000, 
        #             gripper_code= 0x00, 
        #             set_zero=0)
        # time.sleep(1.5)
        # self.interface.GripperCtrl(gripper_angle= 0, 
        #             gripper_effort= 1000, 
        #             gripper_code= 0x00, 
        #             set_zero=0xAE)
        self.interface.EnableArm(motor_num=0xFF, enable_flag=0x02)
        time.sleep(0.001)
        self.interface.EnableArm(motor_num=7, enable_flag=0x02)
        time.sleep(0.001)
        self.interface.EnableArm(motor_num=0xFF, enable_flag=0x02)
        time.sleep(0.001)
        self.interface.EnableArm(motor_num=7, enable_flag=0x02)
        time.sleep(0.001)
        # self.interface.MotionCtrl_2(ctrl_mode=0x01, move_mode=0x01, move_spd_rate_ctrl=100, is_mit_mode=0x00, residence_time=0x00, installation_pos=0x00)
        self.interface.MotionCtrl_2(0x01,0x01,0,0,0,0x01)  
        time.sleep(0.001)

        self.interface.GripperCtrl(60 * 1000,1000,0x02, 0)
        time.sleep(0.001)
        self.interface.GripperCtrl(60 * 1000,1000,0x01, 0)
        time.sleep(0.001)

        # upbody_initpos = np.concatenate([qpos_init1])
        # self.upbody_comm.init_set_pos(upbody_initpos)
        # q_14d = upbody_initpos.copy()
            
        # body_action = np.zeros(6)
        
        # this is a must for eef pos alignment
        # arm_pos, arm_rot_quat = action_util.init_arm_pos, action_util.init_arm_quat
        # q_14d = self.arm_solver.ik(q_14d, arm_pos, arm_rot_quat)
        # self.upbody_comm.init_set_pos(q_14d)
        time.sleep(1)
        init_pos = np.array([0, 3, -3, 0, 0, 0, 60],dtype=np.float32)  # [j0, j1, j2, j3, j4, j5, gripper_angle]
        init_pos *= np.pi / 180.0  # convert degree to radian
        # init_pos[4] = 0.322
        print(f"Reset to init pos: {init_pos}")
        print(f"current pos: {self.get_arm_pos()}")
        self.set_arm_pos(init_pos)
        time.sleep(2)
        print("Robot reset!")
        
    def get_raw_data(self):
        raw_piper_data = {
            "FK": self.interface.GetFK(mode="feedback"),
            "arm": self.interface.GetArmJointMsgs(),
            "end_pose": self.interface.GetArmEndPoseMsgs(),
            "gripper": self.interface.GetArmGripperMsgs(),
            "ArmJointCtrl": self.interface.GetArmJointCtrl(),
            "ArmGripperCtrl": self.interface.GetArmGripperCtrl(),
        }
        raw_piper_data = copy.deepcopy(raw_piper_data)
        return raw_piper_data
    
    def get_raw_motor_pos(self):
        arm_motor_info_high_spd = self.interface.GetArmHighSpdInfoMsgs()
        gripper_motor_info_high_spd = self.interface.GetArmGripperMsgs()
        motor_pos = np.ascontiguousarray([arm_motor_info_high_spd.motor_1.pos, arm_motor_info_high_spd.motor_2.pos, arm_motor_info_high_spd.motor_3.pos, arm_motor_info_high_spd.motor_4.pos, arm_motor_info_high_spd.motor_5.pos, arm_motor_info_high_spd.motor_6.pos, gripper_motor_info_high_spd.gripper_state.grippers_angle], dtype=np.float32) * 0.001
        return motor_pos
    
    def get_arm_control_pos(self, mode = 'joint'):
        assert self.arm_type == 'master', "Only master arm has control feedback"
        if mode == "joint":
            arm = self.interface.GetArmJointCtrl()
            gripper = self.interface.GetArmGripperCtrl()
            
            arm_state: ArmMsgJointCtrl = arm.joint_ctrl
            gripper_state = gripper.gripper_ctrl
            
            current_pos = np.ascontiguousarray([arm_state.joint_1, arm_state.joint_2, arm_state.joint_3, arm_state.joint_4, arm_state.joint_5, arm_state.joint_6, gripper_state.grippers_angle], dtype=np.float32) * 0.001  
            
        elif mode == "fk":
            assert 0
            # end_pose = self.interface.GetArmEndPoseMsgs()
            # gripper = self.interface.GetArmGripperMsgs()
            
            # end_pose = end_pose.end_pose
            # gripper_state = gripper.gripper_state
            
            # current_pos = np.ascontiguousarray([
            #             end_pose.X_axis, end_pose.Y_axis, end_pose.Z_axis,
            #             end_pose.RX_axis, end_pose.RY_axis, end_pose.RZ_axis, gripper_state.grippers_angle], dtype=np.float32) * 0.001 
            
        print(f"current_pos: {current_pos}")
        
        current_pos *= np.pi / 180.0

        return current_pos
    
    def get_arm_pos(self, mode = 'joint'):
        assert self.arm_type == 'slave', "Only slave arm has position feedback"
        if mode == "joint":
            arm = self.interface.GetArmJointMsgs()
            gripper = self.interface.GetArmGripperMsgs()
            
            arm_state = arm.joint_state
            gripper_state = gripper.gripper_state
            
            current_pos = np.ascontiguousarray([arm_state.joint_1, arm_state.joint_2, arm_state.joint_3, arm_state.joint_4, arm_state.joint_5, arm_state.joint_6, gripper_state.grippers_angle], dtype=np.float32) * 0.001  
            
        elif mode == "fk":
            end_pose = self.interface.GetArmEndPoseMsgs()
            gripper = self.interface.GetArmGripperMsgs()
            
            end_pose = end_pose.end_pose
            gripper_state = gripper.gripper_state
            
            current_pos = np.ascontiguousarray([
                        end_pose.X_axis, end_pose.Y_axis, end_pose.Z_axis,
                        end_pose.RX_axis, end_pose.RY_axis, end_pose.RZ_axis, gripper_state.grippers_angle], dtype=np.float32) * 0.001 
            
        print(f"current_pos: {current_pos}")
        
        current_pos *= np.pi / 180.0

        return current_pos
    
    def set_arm_pos(self, pos, mode = 'joint'):
        assert self.arm_type == 'slave', "Only slave arm can be commanded"
        # print(f"target: {pos}")
        
        pos = copy.deepcopy(pos)
        
        pos *= 180.0 / np.pi  # convert radian to degree
        
        pos *= 1000.0

        pos0 = round(pos[0])
        pos1 = round(pos[1])
        pos2 = round(pos[2])
        pos3 = round(pos[3])
        pos4 = round(pos[4])
        pos5 = round(pos[5])
        
        pos6 = round(pos[6])
        
        if mode == "joint":
            self.interface.MotionCtrl_2(ctrl_mode=0x01, move_mode=0x01, move_spd_rate_ctrl=50, is_mit_mode=0x00)
            self.interface.JointCtrl(pos0, pos1, pos2, pos3, pos4, pos5)
        elif mode == "fk":
            self.interface.MotionCtrl_2(ctrl_mode=0x01, move_mode=0x00, move_spd_rate_ctrl=50, is_mit_mode=0x00)
            self.interface.EndPoseCtrl(X=pos0, Y=pos1, Z=pos2, RX=pos3, RY=pos4, RZ=pos5)
        self.interface.GripperCtrl(gripper_angle=abs(pos6), gripper_effort=500, gripper_code=0x01, set_zero=0)
        
        
# if __name__ == "__main__":
# import time
# from piper_sdk import *

# if __name__ == "__main__":
#     piper = C_PiperInterface_V2("can_slave")
#     piper.ConnectPort()
#     piper.GripperCtrl(0,1000,0x00, 0)
#     time.sleep(1.5)
#     piper.GripperCtrl(0,1000,0x00, 0xAE)
if __name__ == "__main__":
    # piper = Piper(can_name='can_slave', type='slave')
    # piper.reset()

    piper = Piper(can_name='can_master', type='master')
    piper.interface.MasterSlaveConfig(linkage_config=0xFA , feedback_offset=0, ctrl_offset=0, linkage_offset=0)

    # # piper.interface.GripperCtrl(gripper_angle= 0, 
    # #                 gripper_effort= 0, 
    # #                 gripper_code= 0, 
    # #                 set_zero=0xAE)
    # # piper.interface.SearchAllMotorMaxAngleSpd()
    # # for i in range(1, 7):
    # #     piper.interface.JointMaxAccConfig(motor_num=i, max_joint_acc=200)
    # # print(piper.interface.GetCurrentMotorMaxAccLimit())
    # while True:
    #     current_pos = piper.get_arm_pos(mode='joint')
    #     print(f"current_pos: {current_pos}")
    #     target_pos = np.array([0, 3, -3, 0, 30, 0, 60], dtype=np.float32)* np.pi / 180.0  # convert degree to radian  # [j0, j1, j2, j3, j4, j5, gripper_angle]
    #     piper.set_arm_pos(target_pos, mode='joint')
    #     time.sleep(1)
    #     target_pos = np.array([0, 13, -13, 0, 10, 0, 30], dtype=np.float32)* np.pi / 180.0  # convert degree to radian
    #     piper.set_arm_pos(target_pos, mode='joint')
    #     time.sleep(1)