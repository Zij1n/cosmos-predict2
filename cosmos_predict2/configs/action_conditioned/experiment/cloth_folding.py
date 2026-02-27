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

from hydra.core.config_store import ConfigStore

cs = ConfigStore.instance()

"""
torchrun --nproc_per_node=2 --master_port=12341 -m scripts.train --config=cosmos_predict2/configs/base/config.py -- experiment="predict2_video2world_2b_action_conditioned_training_cloth_folding"
"""
predict2_video2world_2b_action_conditioned_training_cloth_folding = dict(
    defaults=[
        {"override /model": "predict2_v2w_2b_action_conditioned_fsdp"},
        {"override /optimizer": "fusedadamw"},
        {"override /ckpt_type": "standard"},
        {"override /dataloader_train": "cloth_folding_train"},
        {"override /dataloader_val": "cloth_folding_val"},
        "_self_",
    ],
    model=dict(
        config=dict(
            fsdp_shard_size=-1,
            pipe_config=dict(
                net=dict(
                    action_dim=240,
                ),
            ),
        )
    ),
    job=dict(
        group="cloth_folding",
        name="predict2_video2world_2b_action_conditioned_training_${now:%Y-%m-%d}_${now:%H-%M-%S}",
    ),
    model_parallel=dict(
        context_parallel_size=1,
    ),
    dataloader_train=dict(
        batch_size=2,
    ),
    trainer=dict(
        distributed_parallelism="fsdp",
        grad_accum_iter=2,
    ),
    checkpoint=dict(
        save_iter=500,
    ),
)


cs.store(
    group="experiment",
    package="_global_",
    name="predict2_video2world_2b_action_conditioned_training_cloth_folding",
    node=predict2_video2world_2b_action_conditioned_training_cloth_folding,
)
