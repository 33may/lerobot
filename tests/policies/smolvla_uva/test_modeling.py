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

"""Tests for VLAFlowMatchingUVA + SmolVLAUVAPolicy."""

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla_uva.configuration_smolvla_uva import SmolVLAUVAConfig
from lerobot.utils.random_utils import set_seed
from tests.utils import require_cuda, require_package


def _make_uva_config(**overrides) -> SmolVLAUVAConfig:
    """Helper: minimal UVA config that can instantiate without real dataset."""
    cfg = SmolVLAUVAConfig(
        max_action_dim=7, chunk_size=10, n_action_steps=10, num_vlm_layers=4,
        t_future=2, teacher_feature_dim=64, teacher_spatial_size=2,
        video_head_hidden=64,
        teacher_features_key="observation.video_features.siglip_output_2x2",
        **overrides,
    )
    cfg.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    cfg.device = "cuda"
    return cfg


@require_package("transformers")
@require_cuda
def test_inner_forward_returns_action_and_video_losses():
    """SmolVLAUVAPolicy.forward returns (loss, loss_dict) with all three losses logged."""
    from lerobot.policies.smolvla_uva.modeling_smolvla_uva import SmolVLAUVAPolicy

    set_seed(42)
    cfg = _make_uva_config()
    policy = SmolVLAUVAPolicy(cfg).to("cuda").eval()

    B = 2
    target_features = torch.randn(
        B, cfg.t_future + 1,  # +1 because delta_indices include t=0
        cfg.teacher_spatial_size, cfg.teacher_spatial_size,
        cfg.teacher_feature_dim, device="cuda",
    )
    batch = {
        "observation.images.wrist": torch.rand(B, 1, 3, 224, 224, device="cuda"),
        "observation.state": torch.randn(B, 1, 7, device="cuda"),
        "action": torch.randn(B, cfg.chunk_size, 7, device="cuda"),
        "observation.language.tokens": torch.zeros(B, 4, dtype=torch.long, device="cuda"),
        "observation.language.attention_mask": torch.ones(B, 4, dtype=torch.bool, device="cuda"),
        cfg.teacher_features_key: target_features,
    }

    loss, loss_dict = policy.forward(batch)
    assert "action_loss" in loss_dict
    assert "video_loss" in loss_dict
    assert "aux_weight" in loss_dict
    assert loss_dict["aux_weight"] == cfg.aux_weight
    # total = action + aux_weight * video (within float tolerance)
    expected = loss_dict["action_loss"] + cfg.aux_weight * loss_dict["video_loss"]
    assert abs(loss.item() - expected) < 1e-5
