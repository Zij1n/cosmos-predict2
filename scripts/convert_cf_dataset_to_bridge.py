#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Convert cloth-folding style datasets into a Bridge-style folder structure.

Supported input layouts:
1) Flat PT layout (legacy):
     - <input-dir>/<episode>_data.pt
     - <input-dir>/<episode>.mp4
2) Split NPZ layout:
     - <input-dir>/<split>/<episode>_actions.npz
     - <input-dir>/<split>/<episode>_gt.mp4

Output layout:
    - <output-root>/videos/<output-split>/<episode_id>/rgb.mp4
    - <output-root>/annotation/<output-split>/<episode_id>.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert cloth folding dataset to Bridge format.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/projects/work/yang-lab/projects/pretrain_world_model/converted_clothes_folding_ds1_old"),
        help="Input dataset root.",
    )
    parser.add_argument(
        "--input-format",
        type=str,
        default="npz_split",
        choices=["npz_split", "pt_flat"],
        help="Input layout type.",
    )
    parser.add_argument(
        "--input-splits",
        nargs="+",
        default=["train", "validation"],
        help="Input subdirectories used when --input-format=npz_split.",
    )
    parser.add_argument(
        "--npz-key",
        type=str,
        default="actions",
        help="Key in npz file used for action array.",
    )
    parser.add_argument(
        "--action-suffix",
        type=str,
        default="_actions.npz",
        help="Action filename suffix for npz_split input.",
    )
    parser.add_argument(
        "--video-suffix",
        type=str,
        default="_gt.mp4",
        help="Video filename suffix for npz_split input.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("cloth_folding"),
        help="Output Bridge root (contains annotation/ and videos/).",
    )
    parser.add_argument(
        "--output-split",
        type=str,
        default="train",
        choices=["train", "val", "test"],
        help="Bridge split to write into.",
    )
    parser.add_argument(
        "--start-id",
        type=str,
        default="auto",
        help="Output episode id to start from (integer) or 'auto' to append.",
    )
    parser.add_argument(
        "--copy-videos",
        action="store_true",
        help="Copy videos instead of symlinking.",
    )
    parser.add_argument(
        "--drop-last-action",
        action="store_true",
        help="Drop the last action step to make action length = num_frames - 1.",
    )
    parser.add_argument(
        "--no-state",
        action="store_true",
        help="Do not write placeholder state/continuous_gripper_state arrays.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing json/video files.",
    )
    return parser.parse_args()


def _safe_int_id(stem: str) -> str:
    """Normalize episode id: strip leading zeros if numeric."""
    try:
        return str(int(stem))
    except ValueError:
        return stem


def _load_action(data_path: Path) -> torch.Tensor:
    data = torch.load(data_path, map_location="cpu")
    if isinstance(data, dict) and "action" in data:
        action = data["action"]
    elif isinstance(data, torch.Tensor):
        action = data
    else:
        raise ValueError(f"Unsupported data format in {data_path}")
    if not isinstance(action, torch.Tensor):
        action = torch.as_tensor(action)
    if action.ndim != 2:
        raise ValueError(f"Expected action to be 2D (T, D), got {action.shape} in {data_path}")
    return action


def _load_action_npz(data_path: Path, npz_key: str) -> torch.Tensor:
    with np.load(data_path, allow_pickle=False) as data:
        if npz_key in data:
            action_np = data[npz_key]
        elif len(data.files) == 1:
            action_np = data[data.files[0]]
        else:
            raise ValueError(f"Key '{npz_key}' not found in {data_path}. Keys: {data.files}")

    action = torch.as_tensor(action_np)
    if action.ndim != 2:
        raise ValueError(f"Expected action to be 2D (T, D), got {action.shape} in {data_path}")
    return action


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _link_or_copy(src: Path, dst: Path, copy: bool, overwrite: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if overwrite:
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        else:
            return
    _ensure_parent(dst)
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def _write_json(path: Path, payload: dict, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    _ensure_parent(path)
    with path.open("w") as f:
        json.dump(payload, f, indent=4)


def _compute_start_id(ann_root: Path, start_id_arg: str) -> int:
    if start_id_arg != "auto":
        return int(start_id_arg)

    existing = []
    if ann_root.exists():
        for json_path in ann_root.glob("*.json"):
            try:
                existing.append(int(json_path.stem))
            except ValueError:
                continue
    return (max(existing) + 1) if existing else 0


def main() -> None:
    args = _parse_args()

    input_dir = args.input_dir
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    ann_root = args.output_root / "annotation" / args.output_split
    vid_root = args.output_root / "videos" / args.output_split

    start_id = _compute_start_id(ann_root, args.start_id)

    records: list[tuple[Path, Path]] = []
    if args.input_format == "pt_flat":
        data_files = sorted(input_dir.glob("*_data.pt"))
        if not data_files:
            raise FileNotFoundError(f"No *_data.pt files found in {input_dir}")

        for data_path in data_files:
            stem = data_path.name.replace("_data.pt", "")
            video_src = input_dir / f"{stem}.mp4"
            records.append((data_path, video_src))
    else:
        for split in args.input_splits:
            split_dir = input_dir / split
            if not split_dir.exists():
                print(f"[skip] missing input split dir: {split_dir}")
                continue

            for data_path in sorted(split_dir.glob(f"*{args.action_suffix}")):
                stem = data_path.name[: -len(args.action_suffix)]
                video_src = split_dir / f"{stem}{args.video_suffix}"
                records.append((data_path, video_src))

        if not records:
            raise FileNotFoundError(
                f"No action files with suffix '{args.action_suffix}' found in splits {args.input_splits} under {input_dir}"
            )

    converted = 0
    skipped = 0

    for idx, (data_path, video_src) in enumerate(records):
        episode_id = str(start_id + idx)
        if not video_src.exists():
            print(f"[skip] missing video: {video_src}")
            skipped += 1
            continue

        if args.input_format == "pt_flat":
            action = _load_action(data_path)
        else:
            action = _load_action_npz(data_path, npz_key=args.npz_key)

        if args.drop_last_action and action.shape[0] > 0:
            action = action[:-1]

        num_frames = action.shape[0]

        video_rel = f"videos/{args.output_split}/{episode_id}/rgb.mp4"
        ann_path = ann_root / f"{episode_id}.json"
        video_dst = vid_root / episode_id / "rgb.mp4"

        payload = {
            "task": "robot_trajectory_prediction",
            "texts": [""],
            "videos": [{"video_path": video_rel}],
            "action": action.tolist(),
            "episode_id": str(episode_id),
        }

        if not args.no_state:
            # Placeholder arrays to match Bridge schema.
            payload["state"] = [[0.0] * 7 for _ in range(num_frames)]
            payload["continuous_gripper_state"] = [0.0 for _ in range(num_frames)]

        _link_or_copy(video_src, video_dst, copy=args.copy_videos, overwrite=args.overwrite)
        _write_json(ann_path, payload, overwrite=args.overwrite)
        converted += 1

    print(f"Done. Converted: {converted}, Skipped: {skipped}.")
    print(f"Annotations: {ann_root}")
    print(f"Videos: {vid_root}")


if __name__ == "__main__":
    main()
