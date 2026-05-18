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
    teacher_feature_dim: int = 960           # SmolVLM2-500M embed_image() output dim
                                             # (connector-projected vision features =
                                             # LM text hidden size, NOT raw 1152-d SigLIP)
    teacher_spatial_size: int = 4            # k x k grid in the target
    t_future: int = 4                        # number of future frames predicted
    aux_weight: float = 0.3                  # constant lambda for video_loss
    video_head_hidden: int = 720             # = SmolVLA expert_hidden_size
    enable_aux_loss: bool = True             # False => bypass to parent forward

    # NOTE: observation_delta_indices is intentionally NOT overridden. LeRobot's
    # `resolve_delta_timestamps` (datasets/factory.py) applies a single
    # observation_delta_indices list to EVERY observation.* key uniformly. Using
    # [0..t_future] would make the dataloader gather images/state at future
    # offsets too, and SmolVLA's prepare_images/prepare_state take batch[key][:, -1]
    # (the LAST index) — silently feeding a future frame as the current observation.
    # Instead, the bake script (add_video_features.py) writes the full future
    # window (t_future, S, S, D) directly into each row's video_features column,
    # so observation_delta_indices stays the parent's [0] and the dataloader
    # gathers the pre-assembled window in a single timestep.

    def validate_features(self) -> None:
        super().validate_features()
        # `observation.video_features.*` is an aux-loss TARGET, not a model input.
        # LeRobot's dataset_to_policy_features classifies every "observation.*" key
        # as FeatureType.STATE, so make_policy puts it in input_features — which
        # would route it into the normalizer (needs mean/std stats we don't bake)
        # and into SmolVLA's feature handling. Drop it: the policy reads it directly
        # from the raw batch in forward(), never as a normalized model input.
        if self.enable_aux_loss and self.input_features:
            self.input_features.pop(self.teacher_features_key, None)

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
