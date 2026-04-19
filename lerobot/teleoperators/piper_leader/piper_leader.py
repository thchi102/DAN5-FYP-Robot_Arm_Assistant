# !/usr/bin/env python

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

from lerobot.motors.piper.piper import PiperMotorsBus, PiperMotorsBusConfig
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError

from ..teleoperator import Teleoperator
from .config_piper_leader import PiperLeaderTeleopConfig

logger = logging.getLogger(__name__)


class PiperLeaderTeleop(Teleoperator):
    """Piper leader teleoperator implementation using CAN bus communication."""

    config_class = PiperLeaderTeleopConfig
    name = "piper_leader"

    def __init__(self, config: PiperLeaderTeleopConfig):
        super().__init__(config)
        self.config = config
        self.bus = PiperMotorsBus(
            PiperMotorsBusConfig(
                can_name="can_master",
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

    @property
    def action_features(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.bus.motors}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @check_if_already_connected
    def connect(self, _is_calibrate: bool = True) -> None:
        """Connect leader arm"""
        success = self.bus.connect(enable=False)
        if not success:
            raise DeviceNotConnectedError(f"{self} failed to connect. Enable timeout after 5s.")
        self._is_connected = True
        logger.info("piper leader connected")

        if _is_calibrate:
            self.calibrate()

        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    def calibrate(self) -> None:
        """Apply leader arm calibration (reset to zero)"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self.bus.apply_calibration_master()
        self._is_calibrated = True

    def configure(self, **kwargs) -> None:
        # Not needed for Piper motors
        pass

    @check_if_not_connected
    def get_action(self) -> dict[str, float]:
        """Get leader arm current action (convert units to rad)"""
        start = time.perf_counter()
        action_raw = self.bus.read()  # Raw units: 0.001°
        joint_factor = 57324.840764  # Degree to radian conversion factor
        action = {
            f"{motor}.pos": val / joint_factor if motor != "gripper" else val / 1_000_000
            for motor, val in action_raw.items()
        }
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read action: {dt_ms:.1f}ms")
        return action

    def send_feedback(self, *args, **kwargs) -> None:
        # No feedback functionality currently
        pass

    @check_if_not_connected
    def disconnect(self) -> None:
        """Disconnect leader arm"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self.bus.safe_disconnect()
        self._is_connected = False
        logger.info(f"{self} disconnected.")
