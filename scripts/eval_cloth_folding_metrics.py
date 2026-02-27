#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TVF
from scipy import linalg
from skimage.metrics import structural_similarity as ssim
from torchvision.models import AlexNet_Weights, Inception_V3_Weights, alexnet, inception_v3
from tqdm import tqdm

logger = logging.getLogger("eval_cloth_folding_metrics")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate cloth folding checkpoints with MSE, LPIPS, SSIM, and FID."
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        required=True,
        help="Directory containing checkpoint files like iter_000001000.pt.",
    )
    parser.add_argument(
        "--checkpoint_glob",
        type=str,
        default="iter_*.pt",
        help="Glob pattern to select checkpoint files inside --checkpoint_dir.",
    )
    parser.add_argument(
        "--checkpoint_stride",
        type=int,
        default=1,
        help="Evaluate every Nth checkpoint after sorting (default: 1 = all).",
    )
    parser.add_argument(
        "--max_checkpoints",
        type=int,
        default=-1,
        help="Optional cap on number of checkpoints to evaluate (-1 for all).",
    )
    parser.add_argument(
        "--cloth_root",
        type=Path,
        default=Path("./cloth_folding"),
        help="Root directory for cloth folding dataset.",
    )
    parser.add_argument(
        "--annotation_dir",
        type=Path,
        default=Path("./cloth_folding/annotation/train"),
        help="Annotation directory (e.g., cloth_folding/annotation/train).",
    )
    parser.add_argument(
        "--cam_id",
        type=int,
        default=0,
        help="Camera index used in annotation JSON `videos[cam_id]`.",
    )
    parser.add_argument(
        "--sequence_length",
        type=int,
        default=13,
        help="Frames per evaluation clip (matches training default 13).",
    )
    parser.add_argument(
        "--sequence_interval",
        type=int,
        default=1,
        help="Interval between consecutive sampled frames in a clip.",
    )
    parser.add_argument(
        "--start_frame_interval",
        type=int,
        default=1,
        help="Stride when selecting sequence start frames.",
    )
    parser.add_argument(
        "--sample_stride",
        type=int,
        default=1,
        help="Use every Nth sample after building sequence windows.",
    )
    parser.add_argument(
        "--start_index",
        type=int,
        default=0,
        help="Start index into the built sample list (after sorting).",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=-1,
        help="Maximum number of samples per checkpoint (-1 for all).",
    )
    parser.add_argument(
        "--action_key",
        type=str,
        default="action",
        help="JSON key for precomputed action sequence.",
    )
    parser.add_argument(
        "--action_scale",
        type=str,
        default="",
        help="Optional comma-separated action scaling factors.",
    )
    parser.add_argument(
        "--model_size",
        type=str,
        default="2B",
        choices=["2B"],
        help="Action-conditioned model size.",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default="480",
        choices=["480"],
        help="Pipeline resolution setting.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=4,
        help="Pipeline FPS setting.",
    )
    parser.add_argument(
        "--guidance",
        type=float,
        default=0.0,
        help="CFG guidance value for generation.",
    )
    parser.add_argument(
        "--num_conditional_frames",
        type=int,
        default=1,
        choices=[1],
        help="Number of conditional frames for action-conditioned generation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed.",
    )
    parser.add_argument(
        "--load_ema",
        action="store_true",
        help="Load EMA weights from checkpoint (prefix net_ema.).",
    )
    parser.add_argument(
        "--lpips_net",
        type=str,
        default="alex",
        choices=["alex", "vgg", "squeeze"],
        help="LPIPS backbone network.",
    )
    parser.add_argument(
        "--fid_batch_size",
        type=int,
        default=64,
        help="Batch size for Inception feature extraction in FID.",
    )
    parser.add_argument(
        "--keep_condition_frame",
        action="store_true",
        help="If set, include condition frame in metric comparison. Default excludes it.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./eval_outputs/cloth_folding_metrics"),
        help="Directory to store per-checkpoint and aggregate metric reports.",
    )
    parser.add_argument(
        "--save_first_n_predictions",
        type=int,
        default=0,
        help="Save first N predicted videos per checkpoint as mp4 for sanity check.",
    )
    parser.add_argument(
        "--disable_guardrail",
        action="store_true",
        default=True,
        help="Disable guardrail checks in pipeline.",
    )
    parser.add_argument(
        "--disable_prompt_refiner",
        action="store_true",
        default=True,
        help="Disable prompt refiner in pipeline.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Compute device. CUDA is required for 2B pipeline inference.",
    )
    return parser.parse_args()


def parse_action_scale(scale: str) -> np.ndarray | None:
    if not scale:
        return None
    parts = [p.strip() for p in scale.split(",") if p.strip()]
    if not parts:
        return None
    return np.array([float(p) for p in parts], dtype=np.float32)


def natural_json_sort_key(path: Path) -> tuple[int, str]:
    stem = path.stem
    return (int(stem), "") if stem.isdigit() else (math.inf, stem)


def checkpoint_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"iter_(\d+)", path.name)
    if match:
        return int(match.group(1)), path.name
    return math.inf, path.name


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def save_video_mp4(video_uint8: np.ndarray, output_path: Path, fps: int) -> None:
    import imageio

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(output_path), fps=fps, codec="libx264", pixelformat="yuv420p", quality=8)
    try:
        for frame in video_uint8:
            writer.append_data(frame)
    finally:
        writer.close()


@dataclass
class SequenceSample:
    ann_file: Path
    frame_ids: list[int]
    action_indices: np.ndarray


def build_sequence_samples(
    annotation_dir: Path,
    sequence_length: int,
    sequence_interval: int,
    start_frame_interval: int,
) -> list[SequenceSample]:
    ann_files = sorted(annotation_dir.glob("*.json"), key=natural_json_sort_key)
    if not ann_files:
        raise FileNotFoundError(f"No annotation json files found under {annotation_dir}")

    samples: list[SequenceSample] = []
    for ann_file in ann_files:
        with ann_file.open() as f:
            ann = json.load(f)

        n_frames = len(ann["state"])
        for start in range(0, n_frames, start_frame_interval):
            frame_ids: list[int] = []
            current = start
            while True:
                if current > n_frames - 1:
                    break
                frame_ids.append(current)
                if len(frame_ids) == sequence_length:
                    break
                current += sequence_interval
            if len(frame_ids) == sequence_length:
                action_indices = np.array(frame_ids[:-1], dtype=np.int64)
                samples.append(SequenceSample(ann_file=ann_file, frame_ids=frame_ids, action_indices=action_indices))
    samples = sorted(samples, key=lambda x: (x.ann_file.name, x.frame_ids[0]))
    return samples


def load_ann_cache(annotation_dir: Path, action_key: str, cam_id: int) -> dict[Path, dict[str, Any]]:
    cache: dict[Path, dict[str, Any]] = {}
    ann_files = sorted(annotation_dir.glob("*.json"), key=natural_json_sort_key)
    for ann_file in ann_files:
        with ann_file.open() as f:
            ann = json.load(f)
        if "videos" not in ann or cam_id >= len(ann["videos"]):
            raise KeyError(f"Missing videos[{cam_id}] in {ann_file}")
        if action_key not in ann:
            raise KeyError(f"Missing action key '{action_key}' in {ann_file}")
        actions = np.array(ann[action_key], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[:, None]
        cache[ann_file] = {
            "video_rel_path": ann["videos"][cam_id]["video_path"],
            "actions": actions,
        }
    return cache


def load_video_clip(
    video_path: Path,
    frame_ids: list[int],
    output_size_hw: tuple[int, int] = (480, 640),
) -> np.ndarray:
    try:
        from decord import VideoReader, cpu
    except ImportError as e:  # pragma: no cover - runtime dependency
        raise ImportError("decord is required for this script. Please install decord.") from e

    vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=2)
    frame_arr = vr.get_batch(frame_ids).asnumpy()
    # Match dataset preprocessing in ActionConditionedDataset:
    # uint8 -> float [0,1] -> resize -> uint8
    frame_tensor = torch.from_numpy(frame_arr).permute(0, 3, 1, 2).float() / 255.0
    frame_tensor = torch.stack([TVF.resize(frame, output_size_hw, antialias=True) for frame in frame_tensor], dim=0)
    frame_uint8 = (frame_tensor.clamp(0, 1) * 255.0).round().to(torch.uint8)
    return frame_uint8.permute(0, 2, 3, 1).cpu().numpy()


def extract_actions(
    ann_meta: dict[str, Any],
    action_indices: np.ndarray,
    action_scale: np.ndarray | None,
) -> np.ndarray:
    actions_all = ann_meta["actions"]
    max_idx = int(action_indices.max()) if action_indices.size else -1
    if actions_all.shape[0] <= max_idx:
        raise IndexError(
            f"Precomputed action length {actions_all.shape[0]} too short for action index {max_idx}."
        )
    actions = actions_all[action_indices].astype(np.float32, copy=True)
    if action_scale is not None:
        if action_scale.shape[0] not in (1, actions.shape[1]):
            raise ValueError(
                f"action_scale has {action_scale.shape[0]} dims but action has {actions.shape[1]} dims."
            )
        actions = actions * action_scale
    return actions


def video_tensor_to_uint8(video_tensor: torch.Tensor) -> np.ndarray:
    # Input expected: (1, C, T, H, W) in [-1, 1]
    if video_tensor.ndim != 5 or video_tensor.shape[0] != 1:
        raise ValueError(f"Expected (1, C, T, H, W), got {tuple(video_tensor.shape)}")
    tchw = video_tensor[0].detach().float().cpu().clamp(-1, 1)
    thwc = tchw.permute(1, 2, 3, 0)
    return (((thwc + 1.0) * 127.5).round().to(torch.uint8)).numpy()


def align_eval_videos(
    gt_video: np.ndarray,
    pred_video: np.ndarray,
    keep_condition_frame: bool,
) -> tuple[np.ndarray, np.ndarray]:
    gt_eval = gt_video
    pred_eval = pred_video
    if not keep_condition_frame:
        if gt_eval.shape[0] > 1:
            gt_eval = gt_eval[1:]
        # If prediction includes the conditional frame, drop it too.
        if pred_eval.shape[0] == gt_video.shape[0] and pred_eval.shape[0] > 1:
            pred_eval = pred_eval[1:]
    time_len = min(gt_eval.shape[0], pred_eval.shape[0])
    if time_len <= 0:
        raise ValueError(
            f"No overlapping frames after alignment. gt={gt_video.shape[0]} pred={pred_video.shape[0]}"
        )
    return gt_eval[:time_len], pred_eval[:time_len]


def compute_mse(gt_video: np.ndarray, pred_video: np.ndarray) -> dict[str, Any]:
    gt = gt_video.astype(np.float32) / 255.0
    pred = pred_video.astype(np.float32) / 255.0
    mse_per_frame = [float(np.mean((g - p) ** 2)) for g, p in zip(gt, pred)]
    return {
        "mse_mean": float(np.mean(mse_per_frame)),
        "mse_std": float(np.std(mse_per_frame)),
        "mse_per_frame": mse_per_frame,
    }


def compute_ssim(gt_video: np.ndarray, pred_video: np.ndarray) -> dict[str, Any]:
    gt = gt_video.astype(np.float32) / 255.0
    pred = pred_video.astype(np.float32) / 255.0
    ssim_per_frame = [
        float(ssim(g, p, channel_axis=2, data_range=1.0))
        for g, p in zip(gt, pred)
    ]
    return {
        "ssim_mean": float(np.mean(ssim_per_frame)),
        "ssim_std": float(np.std(ssim_per_frame)),
        "ssim_per_frame": ssim_per_frame,
    }


class LPIPSMetric:
    def __init__(self, device: str, net: str = "alex") -> None:
        self.device = device
        self.net = net
        self.backend = "lpips"
        self.loss_fn = None
        self.fallback_model = None
        self.fallback_layers: tuple[int, ...] = ()

        try:
            import lpips
            self.loss_fn = lpips.LPIPS(net=net).to(device)
            self.loss_fn.eval()
            return
        except ImportError:
            logger.warning(
                "lpips package is unavailable. Falling back to AlexNet perceptual distance "
                "(not official LPIPS)."
            )

        # Fallback: perceptual distance from normalized AlexNet features.
        self.backend = "alexnet_fallback"
        self.fallback_model = alexnet(weights=AlexNet_Weights.DEFAULT).features.to(device).eval()
        self.fallback_layers = (1, 4, 7, 9, 11)

    @torch.no_grad()
    def _compute_fallback(self, gt: torch.Tensor, pred: torch.Tensor) -> list[float]:
        assert self.fallback_model is not None

        def extract_features(x: torch.Tensor) -> list[torch.Tensor]:
            feats = []
            h = x
            for idx, layer in enumerate(self.fallback_model):
                h = layer(h)
                if idx in self.fallback_layers:
                    feats.append(F.normalize(h, dim=1))
            return feats

        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        vals: list[float] = []
        for gt_frame, pred_frame in zip(gt, pred):
            g = ((gt_frame.unsqueeze(0) + 1.0) * 0.5 - mean) / std
            p = ((pred_frame.unsqueeze(0) + 1.0) * 0.5 - mean) / std
            g_feats = extract_features(g)
            p_feats = extract_features(p)
            dist = 0.0
            for gf, pf in zip(g_feats, p_feats):
                dist += (gf - pf).pow(2).mean().item()
            vals.append(float(dist))
        return vals

    @torch.no_grad()
    def compute(self, gt_video: np.ndarray, pred_video: np.ndarray) -> dict[str, Any]:
        gt = torch.from_numpy(gt_video).float().to(self.device) / 255.0
        pred = torch.from_numpy(pred_video).float().to(self.device) / 255.0
        gt = gt.permute(0, 3, 1, 2) * 2.0 - 1.0
        pred = pred.permute(0, 3, 1, 2) * 2.0 - 1.0
        vals: list[float]
        if self.loss_fn is not None:
            vals = []
            for gt_frame, pred_frame in zip(gt, pred):
                val = self.loss_fn(gt_frame.unsqueeze(0), pred_frame.unsqueeze(0)).item()
                vals.append(float(val))
        else:
            vals = self._compute_fallback(gt, pred)
        return {
            "lpips_mean": float(np.mean(vals)),
            "lpips_std": float(np.std(vals)),
            "lpips_per_frame": vals,
            "lpips_backend": self.backend,
        }


class FIDMetric:
    def __init__(self, device: str, batch_size: int = 64) -> None:
        self.device = device
        self.batch_size = batch_size
        self.inception = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False).to(device)
        self.inception.fc = torch.nn.Identity()
        self.inception.eval()

    @torch.no_grad()
    def extract_features(self, video: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(video).float().to(self.device) / 255.0
        x = x.permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        x = (x - mean) / std
        features = []
        for i in range(0, x.shape[0], self.batch_size):
            feat = self.inception(x[i : i + self.batch_size]).float().cpu().numpy()
            features.append(feat)
        return np.concatenate(features, axis=0)

    @staticmethod
    def calculate_fid(features_real: np.ndarray, features_fake: np.ndarray) -> float:
        mu_real = np.mean(features_real, axis=0)
        mu_fake = np.mean(features_fake, axis=0)
        sigma_real = np.cov(features_real, rowvar=False)
        sigma_fake = np.cov(features_fake, rowvar=False)
        diff = mu_real - mu_fake
        covmean, _ = linalg.sqrtm(sigma_real @ sigma_fake, disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        fid = diff @ diff + np.trace(sigma_real + sigma_fake - 2 * covmean)
        return float(fid)


def summarize_metrics(per_sample: list[dict[str, Any]]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for key in ("mse_mean", "ssim_mean", "lpips_mean"):
        values = [m[key] for m in per_sample if key in m]
        if values:
            summary[f"{key}_avg"] = float(np.mean(values))
            summary[f"{key}_std"] = float(np.std(values))
            summary[f"{key}_min"] = float(np.min(values))
            summary[f"{key}_max"] = float(np.max(values))
    return summary


def select_checkpoints(args: argparse.Namespace) -> list[Path]:
    ckpts = sorted(args.checkpoint_dir.glob(args.checkpoint_glob), key=checkpoint_sort_key)
    if not ckpts:
        raise FileNotFoundError(
            f"No checkpoints found in {args.checkpoint_dir} with glob '{args.checkpoint_glob}'"
        )
    if args.checkpoint_stride > 1:
        ckpts = ckpts[:: args.checkpoint_stride]
    if args.max_checkpoints > 0:
        ckpts = ckpts[: args.max_checkpoints]
    return ckpts


def select_samples(all_samples: list[SequenceSample], args: argparse.Namespace) -> list[SequenceSample]:
    if args.start_index < 0:
        raise ValueError("--start_index must be >= 0")
    selected = all_samples[args.start_index :]
    if args.sample_stride > 1:
        selected = selected[:: args.sample_stride]
    if args.max_samples > 0:
        selected = selected[: args.max_samples]
    return selected


def setup_pipeline(
    ckpt_path: Path,
    model_size: str,
    resolution: str,
    fps: int,
    action_dim: int,
    device: str,
    load_ema: bool,
    disable_guardrail: bool,
    disable_prompt_refiner: bool,
) -> Any:
    from cosmos_predict2.configs.action_conditioned.config import get_cosmos_predict2_action_conditioned_pipeline
    from cosmos_predict2.pipelines.video2world_action import Video2WorldActionConditionedPipeline

    config = get_cosmos_predict2_action_conditioned_pipeline(
        model_size=model_size,
        resolution=resolution,
        fps=fps,
    )
    config.net.action_dim = action_dim
    if disable_guardrail:
        config.guardrail_config.enabled = False
    if disable_prompt_refiner:
        config.prompt_refiner_config.enabled = False
    pipe = Video2WorldActionConditionedPipeline.from_config(
        config=config,
        dit_path=str(ckpt_path),
        use_text_encoder=False,
        device=device,
        torch_dtype=torch.bfloat16,
        load_ema_to_reg=load_ema,
        load_prompt_refiner=not disable_prompt_refiner,
    )
    return pipe


def evaluate_checkpoint(
    ckpt_path: Path,
    samples: list[SequenceSample],
    ann_cache: dict[Path, dict[str, Any]],
    args: argparse.Namespace,
    action_scale: np.ndarray | None,
    lpips_metric: LPIPSMetric,
    fid_metric: FIDMetric,
) -> dict[str, Any]:
    logger.info(f"Loading checkpoint: {ckpt_path}")
    first_meta = ann_cache[samples[0].ann_file]
    first_action = extract_actions(first_meta, samples[0].action_indices, action_scale)
    action_dim = int(first_action.shape[1] * first_action.shape[0])

    pipe = setup_pipeline(
        ckpt_path=ckpt_path,
        model_size=args.model_size,
        resolution=args.resolution,
        fps=args.fps,
        action_dim=action_dim,
        device=args.device,
        load_ema=args.load_ema,
        disable_guardrail=args.disable_guardrail,
        disable_prompt_refiner=args.disable_prompt_refiner,
    )

    per_sample_metrics: list[dict[str, Any]] = []
    gt_features: list[np.ndarray] = []
    pred_features: list[np.ndarray] = []
    num_failed = 0
    output_ckpt_dir = args.output_dir / ckpt_path.stem
    output_ckpt_dir.mkdir(parents=True, exist_ok=True)

    iterator = tqdm(samples, desc=f"Eval {ckpt_path.stem}", leave=False)
    for idx, sample in enumerate(iterator):
        try:
            ann_meta = ann_cache[sample.ann_file]
            video_path = args.cloth_root / ann_meta["video_rel_path"]
            gt_video = load_video_clip(video_path=video_path, frame_ids=sample.frame_ids, output_size_hw=(480, 640))
            actions = extract_actions(ann_meta=ann_meta, action_indices=sample.action_indices, action_scale=action_scale)

            first_frame = gt_video[0]
            pred_tensor = pipe(
                first_frame=first_frame,
                actions=actions,
                num_conditional_frames=args.num_conditional_frames,
                guidance=args.guidance,
                seed=args.seed + idx,
            )
            if pred_tensor is None:
                raise RuntimeError("Pipeline returned None (guardrail rejected output).")

            pred_video = video_tensor_to_uint8(pred_tensor)
            gt_eval, pred_eval = align_eval_videos(
                gt_video=gt_video,
                pred_video=pred_video,
                keep_condition_frame=args.keep_condition_frame,
            )

            mse_result = compute_mse(gt_eval, pred_eval)
            ssim_result = compute_ssim(gt_eval, pred_eval)
            lpips_result = lpips_metric.compute(gt_eval, pred_eval)

            gt_feat = fid_metric.extract_features(gt_eval)
            pred_feat = fid_metric.extract_features(pred_eval)
            gt_features.append(gt_feat)
            pred_features.append(pred_feat)

            sample_result: dict[str, Any] = {
                "index": idx,
                "annotation_file": str(sample.ann_file),
                "video_path": str(video_path),
                "start_frame": int(sample.frame_ids[0]),
                "num_eval_frames": int(gt_eval.shape[0]),
                "mse_mean": mse_result["mse_mean"],
                "ssim_mean": ssim_result["ssim_mean"],
                "lpips_mean": lpips_result["lpips_mean"],
                "lpips_backend": lpips_result.get("lpips_backend", lpips_metric.backend),
            }
            per_sample_metrics.append(sample_result)

            if args.save_first_n_predictions > 0 and idx < args.save_first_n_predictions:
                pred_path = output_ckpt_dir / "pred_videos" / f"sample_{idx:05d}_pred.mp4"
                gt_path = output_ckpt_dir / "gt_videos" / f"sample_{idx:05d}_gt.mp4"
                save_video_mp4(pred_eval, pred_path, fps=args.fps)
                save_video_mp4(gt_eval, gt_path, fps=args.fps)
        except Exception as e:  # noqa: BLE001
            num_failed += 1
            logger.warning(f"Sample {idx} failed for {ckpt_path.name}: {e}")

    if per_sample_metrics:
        gt_features_all = np.concatenate(gt_features, axis=0)
        pred_features_all = np.concatenate(pred_features, axis=0)
        fid_value = FIDMetric.calculate_fid(gt_features_all, pred_features_all)
    else:
        fid_value = float("nan")

    summary = {
        "checkpoint": ckpt_path.name,
        "checkpoint_path": str(ckpt_path),
        "num_samples_requested": len(samples),
        "num_samples_evaluated": len(per_sample_metrics),
        "num_samples_failed": num_failed,
        "lpips_backend": lpips_metric.backend,
        "fid": float(fid_value),
    }
    summary.update(summarize_metrics(per_sample_metrics))

    write_json(output_ckpt_dir / "summary.json", summary)
    with (output_ckpt_dir / "per_sample_metrics.jsonl").open("w") as f:
        for row in per_sample_metrics:
            f.write(json.dumps(row) + "\n")

    del pipe
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This evaluator requires GPU for pipeline inference.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    action_scale = parse_action_scale(args.action_scale)

    logger.info("Building evaluation sample index...")
    all_samples = build_sequence_samples(
        annotation_dir=args.annotation_dir,
        sequence_length=args.sequence_length,
        sequence_interval=args.sequence_interval,
        start_frame_interval=args.start_frame_interval,
    )
    samples = select_samples(all_samples, args)
    if not samples:
        raise RuntimeError("No samples selected after filtering. Check sample selection arguments.")
    logger.info(f"Total samples built: {len(all_samples)} | Selected: {len(samples)}")

    logger.info("Loading annotation cache...")
    ann_cache = load_ann_cache(args.annotation_dir, action_key=args.action_key, cam_id=args.cam_id)

    checkpoints = select_checkpoints(args)
    logger.info(f"Found {len(checkpoints)} checkpoints to evaluate.")

    lpips_metric = LPIPSMetric(device=args.device, net=args.lpips_net)
    fid_metric = FIDMetric(device=args.device, batch_size=args.fid_batch_size)

    all_summaries: list[dict[str, Any]] = []
    for ckpt in checkpoints:
        summary = evaluate_checkpoint(
            ckpt_path=ckpt,
            samples=samples,
            ann_cache=ann_cache,
            args=args,
            action_scale=action_scale,
            lpips_metric=lpips_metric,
            fid_metric=fid_metric,
        )
        all_summaries.append(summary)
        logger.info(
            f"{ckpt.name}: MSE={summary.get('mse_mean_avg', float('nan')):.6f} "
            f"SSIM={summary.get('ssim_mean_avg', float('nan')):.6f} "
            f"LPIPS={summary.get('lpips_mean_avg', float('nan')):.6f} "
            f"FID={summary.get('fid', float('nan')):.6f}"
        )

    aggregate_json = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "num_checkpoints": len(all_summaries),
        "summaries": all_summaries,
    }
    write_json(args.output_dir / "all_checkpoints_summary.json", aggregate_json)

    csv_path = args.output_dir / "all_checkpoints_summary.csv"
    fieldnames = [
        "checkpoint",
        "checkpoint_path",
        "num_samples_requested",
        "num_samples_evaluated",
        "num_samples_failed",
        "lpips_backend",
        "mse_mean_avg",
        "mse_mean_std",
        "ssim_mean_avg",
        "ssim_mean_std",
        "lpips_mean_avg",
        "lpips_mean_std",
        "fid",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_summaries:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    logger.info(f"Saved aggregate summary JSON: {args.output_dir / 'all_checkpoints_summary.json'}")
    logger.info(f"Saved aggregate summary CSV:  {csv_path}")


if __name__ == "__main__":
    main()
