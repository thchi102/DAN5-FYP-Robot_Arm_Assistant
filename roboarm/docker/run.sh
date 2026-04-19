#!/usr/bin/env bash

XAUTH=/tmp/.docker.xauth
if [ ! -f $XAUTH ]
then
    xauth_list=$(xauth nlist $DISPLAY)
    xauth_list=$(sed -e 's/^..../ffff/' <<< "$xauth_list")
    if [ ! -z "$xauth_list" ]
    then
        echo "$xauth_list" | xauth -f $XAUTH nmerge -
    else
        touch $XAUTH
    fi
    chmod a+r $XAUTH
fi

current_dir=$(pwd)
piper_path=$(dirname "$current_dir")
colcon_ws="colcon_ws"
colcon_ws_path="${piper_path}/${colcon_ws}"
echo "Colcon workspace path: $colcon_ws_path"

# Specific for NVIDIA drivers, required for OpenGL >= 3.3
docker run -p 8082:8082 -it \
    --rm \
    --name piper \
    -e DISPLAY=$DISPLAY \
    -e QT_X11_NO_MITSHM=1 \
    -v "$XAUTH:$XAUTH" \
    -v "/tmp/.X11-unix:/tmp/.X11-unix" \
    -v "/etc/localtime:/etc/localtime:ro" \
    -v "$HOME/.Xauthority":/root/.Xauthority:rw \
    -v "/dev/input:/dev/input" \
    -v "/dev/bus/usb:/dev/bus/usb" \
    -v /run/udev:/run/udev:ro \
    -v /dev/dri:/dev/dri \
    --privileged \
    --network=host \
    --security-opt seccomp=unconfined \
    --mount type=bind,source=$colcon_ws_path,target=/home/piper/colcon_ws \
    piper:latest

# --network host allow to find can devices