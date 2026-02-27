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

import random
import traceback
import warnings
from typing import Sequence

import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

from imaginaire.auxiliary.text_encoder import CosmosTextEncoderConfig

try:
    from lerobot.datasets.lerobot_dataset import MultiLeRobotDataset
except Exception as e:  # pragma: no cover - import error is surfaced at runtime
    raise ImportError(
        "Failed to import lerobot. Make sure the `lerobot` package is available in your environment."
    ) from e


class LeRobotActionDataset(Dataset):
    """Adapter that converts MultiLeRobotDataset samples into Cosmos Predict2 action-conditioned format."""

    def __init__(
        self,
        data_dir: str,
        subset_names: Sequence[str] | str,
        split: str,
        n_frames: int = 13,
        dataset_fps: int = 10,
        image_size: Sequence[int] = (480, 640),
        image_key: str = "observation.image",
        action_key: str = "action",
        action_dim: int = 7,
        drop_first_action: bool = True,
        download_videos: bool = False,
        video_backend: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(subset_names, str):
            if "," in subset_names:
                subset_names_list = [name.strip() for name in subset_names.split(",") if name.strip()]
            else:
                subset_names_list = [subset_names]
        else:
            subset_names_list = list(subset_names)

        self.repo_ids = [f"{name}/{split}" for name in subset_names_list]
        self.image_key = image_key
        self.action_key = action_key
        self.action_dim = action_dim
        self.drop_first_action = drop_first_action
        self.n_frames = int(n_frames)
        self.dataset_fps = int(dataset_fps)

        height, width = int(image_size[0]), int(image_size[1])
        self._padding_mask = torch.zeros(1, height, width, dtype=torch.float32)
        self._image_size = torch.tensor([height, width, height, width], dtype=torch.int64)
        self._t5_text_embeddings = torch.zeros(
            CosmosTextEncoderConfig.NUM_TOKENS,
            CosmosTextEncoderConfig.EMBED_DIM,
            dtype=torch.bfloat16,
        )
        self._t5_text_mask = torch.ones(CosmosTextEncoderConfig.NUM_TOKENS, dtype=torch.int64)

        deltas = [i * (1.0 / self.dataset_fps) for i in range(self.n_frames)]

        self.dataset = MultiLeRobotDataset(
            repo_ids=self.repo_ids,
            root=data_dir,
            image_transforms=T.Resize((height, width)),
            delta_timestamps={
                self.image_key: deltas,
                self.action_key: deltas,
            },
            download_videos=download_videos,
            video_backend=video_backend,
        )
        if hasattr(self.dataset, "fps") and self.dataset.fps != self.dataset_fps:
            warnings.warn(  # noqa: B028
                f"dataset_fps ({self.dataset_fps}) does not match dataset.fps ({self.dataset.fps}). "
                "Delta timestamps may be misaligned."
            )

    def __len__(self) -> int:
        return len(self.dataset)

    def __str__(self) -> str:
        return f"{len(self.dataset)} samples from {self.repo_ids}"

    def _format_video(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim == 3:
            video = video.unsqueeze(0)
        if video.ndim != 4:
            raise ValueError(f"Expected video tensor with 4 dims (T,C,H,W). Got shape={video.shape}.")

        if video.dtype != torch.uint8:
            if torch.is_floating_point(video):
                video = (video * 255.0).round().clamp(0, 255).to(torch.uint8)
            else:
                video = video.to(torch.uint8)

        # T,C,H,W -> C,T,H,W
        return video.permute(1, 0, 2, 3).contiguous()

    def _format_actions(self, actions: torch.Tensor, num_frames: int) -> torch.Tensor:
        if actions.ndim == 0:
            actions = actions.view(1, 1)
        elif actions.ndim == 1:
            actions = actions.unsqueeze(0)
        elif actions.ndim > 2:
            actions = actions.view(actions.shape[0], -1)

        actions = actions.float()
        target_len = max(num_frames - 1, 1)

        if self.drop_first_action and actions.shape[0] >= num_frames:
            actions = actions[1:num_frames]
        else:
            actions = actions[:target_len]

        if actions.shape[0] < target_len:
            pad_len = target_len - actions.shape[0]
            actions = torch.cat([actions, actions.new_zeros((pad_len, actions.shape[1]))], dim=0)

        if actions.shape[1] < self.action_dim:
            actions = torch.nn.functional.pad(actions, (0, self.action_dim - actions.shape[1]))
        elif actions.shape[1] > self.action_dim:
            actions = actions[:, : self.action_dim]

        return actions

    @staticmethod
    def _to_int(value) -> int:
        if isinstance(value, torch.Tensor):
            return int(value.item())
        return int(value)

    def __getitem__(self, index: int) -> dict:
        try:
            item = self.dataset[index]

            pad_key = f"{self.image_key}_is_pad"
            if pad_key in item and torch.any(item[pad_key]):
                raise ValueError(f"Padded frames detected for index {index}.")

            if self.image_key not in item:
                raise KeyError(f"Missing image key '{self.image_key}' in sample.")
            if self.action_key not in item:
                raise KeyError(f"Missing action key '{self.action_key}' in sample.")

            video = self._format_video(torch.as_tensor(item[self.image_key]))
            num_frames = video.shape[1]
            if num_frames != self.n_frames:
                warnings.warn(  # noqa: B028
                    f"Expected {self.n_frames} frames but got {num_frames}. "
                    "This may cause action dimension mismatches."
                )
            actions = self._format_actions(torch.as_tensor(item[self.action_key]), num_frames=num_frames)

            data = {
                "video": video,
                "action": actions,
                "fps": self.dataset_fps,
                "image_size": self._image_size,
                "num_frames": num_frames,
                "padding_mask": self._padding_mask,
                "t5_text_embeddings": self._t5_text_embeddings,
                "t5_text_mask": self._t5_text_mask,
            }

            dataset_index = item.get("dataset_index")
            episode_index = item.get("episode_index")
            frame_index = item.get("frame_index")
            if frame_index is None:
                frame_index = item.get("index")
            key_parts = []
            if dataset_index is not None:
                key_parts.append(f"ds{self._to_int(dataset_index)}")
            if episode_index is not None:
                key_parts.append(f"ep{self._to_int(episode_index)}")
            if frame_index is not None:
                key_parts.append(f"fr{self._to_int(frame_index)}")
            data["__key__"] = "_".join(key_parts) if key_parts else str(index)

            return data
        except Exception:
            warnings.warn(  # noqa: B028
                f"Invalid data encountered at index {index}. Skipped (by randomly sampling another sample)."
            )
            warnings.warn("FULL TRACEBACK:")  # noqa: B028
            warnings.warn(traceback.format_exc())  # noqa: B028
            return self[random.randint(0, len(self) - 1)]
