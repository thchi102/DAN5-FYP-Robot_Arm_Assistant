# Steps to start the piper
1. 
```bash
# master
ros2 run piper piper_single_ctrl --ros-args -p can_port:=can1 -p auto_enable:=false -p gripper_exist:=true -p gripper_val_mutiple:=2

# slave
ros2 run piper piper_single_ctrl --ros-args -p can_port:=can0 -p auto_enable:=false -p gripper_exist:=true -p gripper_val_mutiple:=2
```
Enable the arm.  
2. 
```bash
ros2 service call /enable_srv piper_msgs/srv/Enable enable_request:\ true

ros2 service call /enable_srv piper_msgs/srv/Enable enable_request:\ false\
```
Allow sending command to the arm.   
3. 
```bash
ros2 topic pub /enable_flag std_msgs/msg/Bool data:\ true\ 
 ```
# test.py
The arm joint angles should all go to 0 deg.  
```bash
python3 test.py.
```

# Visualize arm
```bash
ros2 run piper piper_read_slave_joint --ros-args -p can_port:=can0 -p gripper_exist:=true
ros2 launch piper_description  display_urdf_follow.launch.py
```

# Activate
## Master
```bash
bash /home/piper_ros/can_activate.sh can1 1000000 "1-6:1.0"
```
## Slave
```bash
bash /home/piper_ros/can_activate.sh can0 1000000 "1-5:1.0"
```
```bash
ros2 service call /follower_enable_srv piper_msgs/srv/Enable enable_request:\ true\
```
```bash
ros2 topic pub /follower_enable_flag std_msgs/msg/Bool data:\ true\ 
```