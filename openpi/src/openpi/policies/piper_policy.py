"""
Piper single-arm policy — adapted from the Aloha dual-arm policy.

Changes from aloha_policy.py:
- Single arm: state/action dim is 7 (6 joints + 1 gripper) instead of 14.
- Two cameras (cam_high + cam_left_wrist) instead of four.
- Joint flip mask and gripper indices adjusted for single arm.
- adapt_to_pi defaults to False since Piper is not a Trossen/Interbotix robot.
"""

import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms


def make_piper_example() -> dict:
    """Creates a random input example for the single-arm Piper policy."""
    return {
        "state": np.ones((7,)),
        "images": {
            "cam_high": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_left_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "prompt": "do something",
    }


@dataclasses.dataclass(frozen=True)
class PiperInputs(transforms.DataTransformFn):
    """Inputs for the single-arm Piper policy.

    Expected inputs:
    - images: dict[name, img] where img is [channel, height, width]. name must be in EXPECTED_CAMERAS.
    - state: [7] (6 joint angles + 1 gripper)
    - actions: [action_horizon, 7]
    """

    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model.
    # Defaults to False for Piper since it is not a Trossen/Interbotix robot.
    adapt_to_pi: bool = False

    # The expected camera names. Missing cameras will be replaced with black images.
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("front", "wrist")

    def __call__(self, data: dict) -> dict:
        data = _decode_piper(data, adapt_to_pi=self.adapt_to_pi)

        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        # Assume that base image always exists.
        base_image = in_images["front"]

        images = {
            "base_0_rgb": base_image,
        }
        image_masks = {
            "base_0_rgb": np.True_,
        }

        # Add the wrist image (mapped to left_wrist slot).
        if "wrist" in in_images:
            images["left_wrist_0_rgb"] = in_images["wrist"]
            image_masks["left_wrist_0_rgb"] = np.True_
        else:
            images["left_wrist_0_rgb"] = np.zeros_like(base_image)
            image_masks["left_wrist_0_rgb"] = np.False_

        # Pad the unused right wrist slot with zeros.
        images["right_wrist_0_rgb"] = np.zeros_like(base_image)
        image_masks["right_wrist_0_rgb"] = np.False_

        inputs = {
            "image": images,
            "image_mask": image_masks,
            "state": data["state"],
        }

        # Actions are only available during training.
        if "actions" in data:
            actions = np.asarray(data["actions"])
            actions = _encode_actions_inv(actions, adapt_to_pi=self.adapt_to_pi)
            inputs["actions"] = actions

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class PiperOutputs(transforms.DataTransformFn):
    """Outputs for the single-arm Piper policy."""

    adapt_to_pi: bool = False

    def __call__(self, data: dict) -> dict:
        # Only return the first 7 dims (6 joints + 1 gripper).
        actions = np.asarray(data["actions"][:, :7])
        return {"actions": _encode_actions(actions, adapt_to_pi=self.adapt_to_pi)}


# ---------------------------------------------------------------------------
# Helper functions — adapted from aloha_policy.py for single arm (7 dims).
# ---------------------------------------------------------------------------


def _joint_flip_mask() -> np.ndarray:
    """Used to convert between aloha and pi joint angles (single arm only)."""
    # Single arm: 6 joints + 1 gripper = 7 dims.
    # Original dual-arm mask was [1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1]
    # We take the first 7 elements (left arm portion).
    return np.array([1, -1, -1, 1, 1, 1, 1])


def _normalize(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val)


def _unnormalize(x, min_val, max_val):
    return x * (max_val - min_val) + min_val


def _gripper_to_angular(value):
    # Aloha transforms the gripper positions into a linear space. The following code
    # reverses this transformation to be consistent with pi0 which is pretrained in
    # angular space.
    #
    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_POSITION_OPEN, PUPPET_GRIPPER_POSITION_CLOSED
    value = _unnormalize(value, min_val=0.01844, max_val=0.05800)

    # This is the inverse of the angular to linear transformation inside the Interbotix code.
    def linear_to_radian(linear_position, arm_length, horn_radius):
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return np.arcsin(np.clip(value, -1.0, 1.0))

    # The constants are taken from the Interbotix code.
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)

    return _normalize(value, min_val=0.5476, max_val=1.6296)


def _gripper_from_angular(value):
    value = value + 0.5476
    return _normalize(value, min_val=-0.6213, max_val=1.4910)


def _gripper_from_angular_inv(value):
    value = _unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return value - 0.5476


def _decode_piper(data: dict, *, adapt_to_pi: bool = False) -> dict:
    """Decode Piper data — same structure as Aloha but for a single arm."""
    # state is [joint_angles, gripper] = [6, 1] = 7 dims
    state = np.asarray(data["state"])
    state = _decode_state(state, adapt_to_pi=adapt_to_pi)

    def convert_image(img):
        img = np.asarray(img)
        # Convert to uint8 if using float images.
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img).astype(np.uint8)
        # Convert from [channel, height, width] to [height, width, channel].
        if img.ndim == 3 and img.shape[0] == 3:
            img = einops.rearrange(img, "c h w -> h w c")
        return img

    images = data["images"]
    images_dict = {name: convert_image(img) for name, img in images.items()}

    data["images"] = images_dict
    data["state"] = state
    return data


def _decode_state(state: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    if adapt_to_pi:
        # Flip the joints.
        state = _joint_flip_mask() * state
        # Reverse the gripper transformation (gripper is at index 6 for single arm).
        state[6] = _gripper_to_angular(state[6])
    return state


def _encode_actions(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    if adapt_to_pi:
        # Flip the joints.
        actions = _joint_flip_mask() * actions
        # Gripper is at index 6 for single arm.
        actions[:, 6] = _gripper_from_angular(actions[:, 6])
    return actions


def _encode_actions_inv(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    if adapt_to_pi:
        actions = _joint_flip_mask() * actions
        actions[:, 6] = _gripper_from_angular_inv(actions[:, 6])
    return actions
