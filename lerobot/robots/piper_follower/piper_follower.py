#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import time
from functools import cached_property
from typing import Any

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.motors.piper.piper import PiperMotorsBus, PiperMotorsBusConfig
from lerobot.processor import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError

from ..robot import Robot
from .config_piper_follower import PiperFollowerRobotConfig 

logger = logging.getLogger(__name__)

JOINT_FACTOR  = 57324.840764   # same as bus.joint_factor: millideg → rad
GRIPPER_FACTOR = 1_000_000 


def get_motor_names(arm: dict[str, Any]) -> list[str]:
    return [motor for arm_key, bus in arm.items() for motor in bus.motors]


class PiperFollowerRobot(Robot):
    """
    Piper follower robot implementation using CAN bus communication.
    """

    config_class = PiperFollowerRobotConfig
    name = "piper_follower"
    
    def __init__(self, config: PiperFollowerRobotConfig):
        super().__init__(config)
        self.config = config
        self.bus = PiperMotorsBus(
            PiperMotorsBusConfig(
                can_name="can_follower",
                motors={
                    "joint_1": (1, "agilex_piper"),
                    "joint_2": (2, "agilex_piper"),
                    "joint_3": (3, "agilex_piper"),
                    "joint_4": (4, "agilex_piper"),
                    "joint_5": (5, "agilex_piper"),
                    "joint_6": (6, "agilex_piper"),
                    "gripper": (7, "agilex_piper"),
                }
            )
        )
        self.logs = {}
        self._is_connected = False
        self._is_calibrated = False
        self.cameras = make_cameras_from_configs(config.cameras)

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.bus.motors}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected and all(cam.is_connected for cam in self.cameras.values())

    @check_if_already_connected
    def connect(self) -> None:
        """Connect piper and cameras"""
        self.bus.connect(enable=True)
        logger.info("piper follower connected")

        # connect cameras
        for name in self.cameras:
            self.cameras[name].connect()
            logger.info(f"camera {name} connected")

        logger.info("All connected")
        self._is_connected = True

        self.calibrate()

    @property
    def is_calibrated(self) -> bool:
        return self.bus.is_calibrated

    def calibrate(self) -> None:
        """move piper to the home position"""
        if not self._is_connected:
            raise ConnectionError()

        self.bus.apply_calibration()
        self._is_calibrated = True

    def configure(self, **kwargs) -> None:
        # Not needed for Piper motors
        pass

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        """Capture current joint positions and camera images"""
        # Read arm position
        start = time.perf_counter()
        state = self.bus.read()
        # obs_dict = {f"{joint}.pos": float(val) for joint, val in state.items()}
        obs_dict = {}
        for joint, val in state.items():
            if joint == "gripper":
                # millidegrees → metres (matches bus.write() input unit)
                obs_dict[f"{joint}.pos"] = float(val) / GRIPPER_FACTOR
            else:
                # millidegrees → radians (matches bus.write() input unit)
                obs_dict[f"{joint}.pos"] = float(val) / JOINT_FACTOR
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")

        # Capture images from cameras
        for name, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[name] = cam.async_read()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {name}: {dt_ms:.1f}ms")

        return obs_dict

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        """Receive action dict and send to motor"""
        motor_order = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"]
        target_joints = [action[f"{motor}.pos"] for motor in motor_order]

        self.bus.write(target_joints)
        return action

    @check_if_not_connected
    def disconnect(self) -> None:
        """move to home position, disable piper and cameras"""
        self.bus.safe_disconnect()
        logger.info("piper disable after 5 seconds")
        time.sleep(5)
        self.bus.connect(enable=False)

        if len(self.cameras) > 0:
            for cam in self.cameras.values():
                cam.disconnect()

        self._is_connected = False
        logger.info(f"{self} disconnected.")
