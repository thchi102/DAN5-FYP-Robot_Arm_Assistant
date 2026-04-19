#!/usr/bin/env python3
"""Convert observation.state in the recorded LeRobot dataset from millidegrees
to radians (joints 0-5) and metres (gripper, index 6).

Why:
  bus.read() returns raw SDK millidegrees for all 7 DOF.
  bus.write() / actions are in radians (joints) + metres (gripper).
  This script makes observation.state consistent with actions so future
  training runs use the same units for both.

Usage:
    python fix_dataset_state_units.py

After running:
    1. Re-upload the dataset to HuggingFace  (huggingface-cli upload ...)
    2. Recompute norm stats:
           python scripts/compute_norm_stats.py --config-name=pi0_piper_finetune
    3. Retrain the model from scratch or fine-tune on top of the base checkpoint.
"""

import pathlib
import shutil

import numpy as np
import pandas as pd

# ── Constants matching PiperMotorsBus ────────────────────────────────────────
# From lerobot/motors/piper/piper.py:
#   joint_factor = 57324.840764  (1000 * 180 / pi)
#   gripper stored as millidegrees, written as metres via ×1_000_000
JOINT_FACTOR   = 57324.840764   # millidegrees → radians  (divide)
GRIPPER_FACTOR = 1_000_000      # millidegrees → metres   (divide)

DATASET_DIR = pathlib.Path(
    "/home/sqmluser/.cache/huggingface/lerobot/thchi102/record_test2"
)
DATA_DIR    = DATASET_DIR / "data" / "chunk-000"
BACKUP_DIR  = DATASET_DIR / "data" / "chunk-000_backup_millideg"


def convert_state(state_array: np.ndarray) -> np.ndarray:
    """Convert a single (7,) state vector from millidegrees to rad/metres."""
    converted = state_array.copy().astype(np.float32)
    converted[:6] = converted[:6] / JOINT_FACTOR   # joints → radians
    converted[6]  = converted[6]  / GRIPPER_FACTOR  # gripper → metres
    return converted


def verify_sample(original: np.ndarray, converted: np.ndarray) -> None:
    """Print a before/after comparison for a sanity check."""
    print("  Before (millidegrees):", np.round(original, 2))
    print("  After  (rad / metres):", np.round(converted, 6))
    # Cross-check: joint[1] in rad should be close to action[1] mean (~1.26)
    print(f"  joint_2 in rad: {converted[1]:.4f}  (expect ~1.26 for resting pose)")
    print(f"  gripper in m  : {converted[6]:.6f}  (expect 0.0 – 0.08)")


def main():
    parquet_files = sorted(DATA_DIR.glob("episode_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {DATA_DIR}")

    print(f"Found {len(parquet_files)} parquet files.")

    # ── Backup originals ──────────────────────────────────────────────────────
    if BACKUP_DIR.exists():
        print(f"\nBackup already exists at {BACKUP_DIR}, skipping backup step.")
    else:
        print(f"\nBacking up original files to {BACKUP_DIR} …")
        shutil.copytree(DATA_DIR, BACKUP_DIR)
        print("Backup done.")

    # ── Show sample conversion ────────────────────────────────────────────────
    sample_df = pd.read_parquet(parquet_files[0])
    sample_raw = np.array(sample_df["observation.state"].iloc[0])
    print("\nSample conversion check (episode 0, frame 0):")
    verify_sample(sample_raw, convert_state(sample_raw))

    input("\nPress Enter to convert all files, or Ctrl+C to abort …\n")

    # ── Convert all files ─────────────────────────────────────────────────────
    for i, fp in enumerate(parquet_files):
        df = pd.read_parquet(fp)

        df["observation.state"] = df["observation.state"].apply(
            lambda arr: convert_state(np.array(arr))
        )

        df.to_parquet(fp, index=False)

        if (i + 1) % 10 == 0 or (i + 1) == len(parquet_files):
            print(f"  Converted {i+1}/{len(parquet_files)} files …")

    # ── Update norm_stats.json used by openpi ─────────────────────────────────
    # Recompute from the converted data so the server picks up the right stats.
    norm_stats_path = (
        pathlib.Path("/home/sqmluser/Desktop/fyp/openpi/assets")
        / "pi0_piper_finetune"
        / "thchi102"
        / "record_test2"
        / "norm_stats.json"
    )
    if norm_stats_path.exists():
        backup_ns = norm_stats_path.with_suffix(".json.millideg_backup")
        shutil.copy(norm_stats_path, backup_ns)
        print(f"\nBacked up old norm_stats.json → {backup_ns.name}")
        print("⚠️  You must now recompute norm stats before retraining:")
        print("    python scripts/compute_norm_stats.py --config-name=pi0_piper_finetune")

    print("\n✅ Done. All parquet files converted.")
    print("\nNext steps:")
    print("  1. python scripts/compute_norm_stats.py --config-name=pi0_piper_finetune")
    print("  2. Retrain:  python scripts/train.py pi0_piper_finetune --exp-name=finetune_rad")
    print("  3. Update test_robot_move.py: read_state() should divide by JOINT_FACTOR / GRIPPER_FACTOR")


if __name__ == "__main__":
    main()
