# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import os

import mediapy as mp
import numpy as np

# Set TOKENIZERS_PARALLELISM environment variable to avoid deadlocks with multiprocessing
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from megatron.core import parallel_state

from cosmos_predict2.configs.action_conditioned.config import get_cosmos_predict2_action_conditioned_pipeline
from cosmos_predict2.pipelines.video2world_action import Video2WorldActionConditionedPipeline
from imaginaire.constants import (
    CosmosPredict2ActionConditionedModelSize,
    get_cosmos_predict2_action_conditioned_checkpoint,
)
from imaginaire.utils import distributed, log, misc
from imaginaire.utils.io import save_image_or_video


def _parse_action_scale(action_scale: str | None) -> np.ndarray | None:
    if not action_scale:
        return None
    parts = [p.strip() for p in action_scale.split(",") if p.strip()]
    if not parts:
        return None
    return np.array([float(p) for p in parts], dtype=float)


def get_action_sequence(annotation_path, use_precomputed_action=False, action_key="action", action_scale=None):
    with open(annotation_path) as file:
        data = json.load(file)

    if use_precomputed_action:
        if action_key not in data:
            raise KeyError(f"Missing action key '{action_key}' in {annotation_path}")
        action = np.array(data[action_key])
        if action.ndim == 1:
            action = action[:, None]
        if action_scale is not None:
            action = action * action_scale
        return action

    # rescale the action to the original scale
    action_ee = np.array(data["action"])[:, :6] * 20
    gripper_raw = np.array(data["continuous_gripper_state"])
    if gripper_raw.shape[0] == action_ee.shape[0] + 1:
        gripper = gripper_raw[1:, None]
    else:
        gripper = gripper_raw[:, None]
        if gripper.shape[0] != action_ee.shape[0]:
            min_len = min(gripper.shape[0], action_ee.shape[0])
            action_ee = action_ee[:min_len]
            gripper = gripper[:min_len]

    # concatenate the end-effector displacement and gripper width
    action = np.concatenate([action_ee, gripper], axis=1)
    return action


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video-to-World Generation with Cosmos Predict2")
    parser.add_argument(
        "--model_size",
        choices=CosmosPredict2ActionConditionedModelSize.__args__,
        default="2B",
        help="Size of the model to use for video-to-world generation",
    )
    parser.add_argument(
        "--dit_path",
        type=str,
        default="",
        help="Custom path to the DiT model checkpoint for post-trained models.",
    )
    parser.add_argument(
        "--load_ema",
        action="store_true",
        help="Use EMA weights for generation.",
    )
    parser.add_argument(
        "--input_video",
        type=str,
        default="assets/video2world/input0.jpg",
        help="Path to input image or video for conditioning (include file extension)",
    )
    parser.add_argument(
        "--input_annotation",
        type=str,
        default="assets/video2world/input0.jpg",
        help="Path to input image or video for conditioning (include file extension)",
    )
    parser.add_argument(
        "--num_conditional_frames",
        type=int,
        default=1,
        choices=[1],
        help="Number of frames to condition on (1 for single frame, 5 for multi-frame conditioning)",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=12,
        help="Chunk size",
    )
    parser.add_argument("--autoregressive", action="store_true", help="Use autoregressive mode")
    parser.add_argument("--guidance", type=float, default=7, help="Guidance value")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument(
        "--save_path",
        type=str,
        default="output/generated_video.mp4",
        help="Path to save the generated video (include file extension)",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs to use for context parallel inference (should be a divisor of the total frames)",
    )
    parser.add_argument("--disable_guardrail", action="store_true", help="Disable guardrail checks on prompts")
    parser.add_argument(
        "--disable_prompt_refiner", action="store_true", help="Disable prompt refiner that enhances short prompts"
    )
    parser.add_argument(
        "--use_precomputed_action",
        action="store_true",
        help="Use precomputed actions from the annotation file instead of computing from state/gripper.",
    )
    parser.add_argument(
        "--action_key",
        type=str,
        default="action",
        help="Key to load precomputed action from the annotation JSON.",
    )
    parser.add_argument(
        "--action_scale",
        type=str,
        default="",
        help="Comma-separated scale factors to apply to precomputed actions (e.g., '20,20,20,20,20,20,1').",
    )
    parser.add_argument(
        "--action_dim",
        type=int,
        default=0,
        help="Override action_dim in the model config (expected = chunk_size * action_feature_dim).",
    )
    return parser.parse_args()


def setup_pipeline(args: argparse.Namespace, action_dim: int | None = None):
    resolution = "480"
    fps = 4
    config = get_cosmos_predict2_action_conditioned_pipeline(model_size=args.model_size, resolution=resolution, fps=fps)
    if action_dim:
        config.net.action_dim = action_dim
    if hasattr(args, "dit_path") and args.dit_path:
        dit_path = args.dit_path
    else:
        dit_path = get_cosmos_predict2_action_conditioned_checkpoint(
            model_size=args.model_size, resolution=resolution, fps=fps
        )

    misc.set_random_seed(seed=args.seed, by_rank=True)
    # Initialize cuDNN.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    # Floating-point precision settings.
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # Initialize distributed environment for multi-GPU inference
    if hasattr(args, "num_gpus") and args.num_gpus > 1:
        log.info(f"Initializing distributed environment with {args.num_gpus} GPUs for context parallelism")
        distributed.init()
        parallel_state.initialize_model_parallel(context_parallel_size=args.num_gpus)
        log.info(f"Context parallel group initialized with {args.num_gpus} GPUs")

    # Disable guardrail if requested
    if args.disable_guardrail:
        log.warning("Guardrail checks are disabled")
        config.guardrail_config.enabled = False

    # Disable prompt refiner if requested
    if args.disable_prompt_refiner:
        log.warning("Prompt refiner is disabled")
        config.prompt_refiner_config.enabled = False

    # Load models
    log.info(f"Initializing Video2WorldPipeline with model size: {args.model_size}")
    pipe = Video2WorldActionConditionedPipeline.from_config(
        config=config,
        dit_path=dit_path,
        use_text_encoder=False,
        device="cuda",
        torch_dtype=torch.bfloat16,
        load_ema_to_reg=args.load_ema,
        load_prompt_refiner=True,
    )

    return pipe


def read_first_frame(video_path):
    video = mp.read_video(video_path)  # Returns (T, H, W, C) numpy array
    return video[0]  # Return first frame as numpy array


def process_single_generation(
    pipe, input_path, input_annotation, output_path, guidance, seed, chunk_size, autoregressive, actions
):
    first_frame = read_first_frame(input_path)

    log.info(f"Running Video2WorldPipeline\ninput: {input_path}")

    if autoregressive:
        log.info("Using autoregressive mode")
        video_chunks = []
        for i in range(0, len(actions), chunk_size):
            if actions[i : i + chunk_size].shape[0] < chunk_size:
                log.info("Reached end of actions")
                break
            video = pipe(
                first_frame,
                actions[i : i + chunk_size],
                num_conditional_frames=1,
                guidance=guidance,
                seed=i,
            )
            first_frame = ((video[0, :, -1].permute(1, 2, 0).cpu().numpy() / 2 + 0.5).clip(0, 1) * 255).astype(np.uint8)
            video_chunks.append(video)
        video = torch.cat([video_chunks[0]] + [chunk[:, :, :-1] for chunk in video_chunks[1:]], dim=2)
    else:
        video = pipe(
            first_frame,
            actions[:chunk_size],
            num_conditional_frames=1,
            guidance=guidance,
            seed=seed,
        )

    if video is not None:
        # save the generated video
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        log.info(f"Saving generated video to: {output_path}")
        save_image_or_video(video, output_path, fps=4)
        log.success(f"Successfully saved video to: {output_path}")
        return True
    return False


def generate_video(args: argparse.Namespace, pipe: Video2WorldActionConditionedPipeline) -> None:
    process_single_generation(
        pipe=pipe,
        input_path=args.input_video,
        input_annotation=args.input_annotation,
        output_path=args.save_path,
        guidance=args.guidance,
        seed=args.seed,
        chunk_size=args.chunk_size,
        autoregressive=args.autoregressive,
        actions=args.actions,
    )
    return


def cleanup_distributed():
    """Clean up the distributed environment if initialized."""
    if parallel_state.is_initialized():
        parallel_state.destroy_model_parallel()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    args = parse_args()
    action_scale = _parse_action_scale(args.action_scale)
    actions = get_action_sequence(
        args.input_annotation,
        use_precomputed_action=args.use_precomputed_action,
        action_key=args.action_key,
        action_scale=action_scale,
    )
    args.actions = actions
    inferred_action_dim = None
    if args.use_precomputed_action:
        inferred_action_dim = int(actions.shape[1] * args.chunk_size)
        if args.action_dim and args.action_dim != inferred_action_dim:
            log.warning(
                f"Provided action_dim ({args.action_dim}) does not match inferred action_dim "
                f"({inferred_action_dim}). Using provided value."
            )
            inferred_action_dim = args.action_dim
    elif args.action_dim:
        inferred_action_dim = args.action_dim
    try:
        pipe = setup_pipeline(args, action_dim=inferred_action_dim)
        generate_video(args, pipe)
    finally:
        # Make sure to clean up the distributed environment
        cleanup_distributed()
