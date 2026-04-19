FROM ghcr.io/sloretz/ros:humble-simulation

ARG USERNAME=piper
ARG USER_UID=1000
ARG USER_GID=$USER_UID
ARG DEBIAN_FRONTEND=noninteractive
WORKDIR /home

# Install any additional dependencies you might need (e.g., development tools)
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages required for ROS2 development (e.g., colcon)
RUN pip3 install -U \
    colcon-common-extensions \
    vcstool \
    rosdep \
    && rm -rf /root/.cache/pip

RUN apt-get update && apt-get upgrade -y

RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    iproute2 \
    can-utils \
    ethtool \
    ros-humble-ros2-control \
    ros-humble-ros2-controllers \
    ros-humble-controller-manager \
    gazebo \
    ros-humble-gazebo-ros-pkgs \
    ros-humble-gazebo-ros2-control 

# piper packages
RUN pip install python-can \
    scipy \
    piper_sdk \
    numpy 
    
RUN apt-get install -y ros-humble-xacro

# install gazebo simulator

# RUN apt-get update && apt-get install -y \
#     gazebo \
#     ros-humble-gazebo-ros-pkgs \
#     ros-humble-gazebo-ros2-control

# -y
WORKDIR /home
# RUN git clone https://github.com/agilexrobotics/piper_sdk.git

RUN git clone https://github.com/agilexrobotics/piper_ros.git
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
