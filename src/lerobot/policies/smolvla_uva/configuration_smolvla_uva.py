#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""SmolVLAUVAConfig — extends SmolVLAConfig with UVA aux-loss fields."""

import re
from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@PreTrainedConfig.register_subclass("smolvla_uva")
@dataclass
class SmolVLAUVAConfig(SmolVLAConfig):
    # === UVA-specific fields ===
    teacher_features_key: str = "observation.video_features.siglip_output_4x4"
    teacher_feature_dim: int = 1152          # SmolVLM-500M SigLIP last-layer dim
    teacher_spatial_size: int = 4            # k x k grid in the target
    t_future: int = 4                        # number of future frames predicted
    aux_weight: float = 0.3                  # constant lambda for video_loss
    video_head_hidden: int = 720             # = SmolVLA expert_hidden_size
    enable_aux_loss: bool = True             # False => bypass to parent forward

    @property
    def observation_delta_indices(self) -> list:
        """Delta indices the dataloader gathers for every observation feature.

        - Index 0 is the current frame — feeds the policy observation (state, image).
        - Indices 1..t_future are future-frame offsets — used by the dataloader to
          gather the teacher target features for VideoHead. The policy forward
          slices `target_features[:, 1:]` to drop the t=0 entry before computing
          video_loss against `suffix_out[:, :t_future]`.
        """
        base = super().observation_delta_indices  # [0]
        if self.enable_aux_loss:
            return base + list(range(1, self.t_future + 1))
        return base

    def __post_init__(self):
        super().__post_init__()
        if not self.enable_aux_loss:
            return
        if self.t_future > self.chunk_size:
            raise ValueError(
                f"t_future ({self.t_future}) cannot exceed chunk_size ({self.chunk_size}); "
                f"video head reads suffix_out[:, :t_future]"
            )
        # Soft check: validate spatial-size encoding ONLY when key follows the
        # `_NxN$` convention. A key without that suffix bypasses this check by
        # design (allows custom keys; do not "fix" to a hard requirement).
        m = re.search(r"_(\d+)x(\d+)$", self.teacher_features_key)
        if m:
            n_h, n_w = int(m.group(1)), int(m.group(2))
            if n_h != self.teacher_spatial_size or n_w != self.teacher_spatial_size:
                raise ValueError(
                    f"teacher_features_key '{self.teacher_features_key}' encodes "
                    f"{n_h}x{n_w} but teacher_spatial_size={self.teacher_spatial_size}"
                )
