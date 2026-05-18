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
    # video_features is baked as the (t_future, S, S, D) window per row; the
    # dataloader gathers it at delta [0] which adds a size-1 obs-step dim →
    # (B, 1, t_future, S, S, D). The policy forward drops that obs-step dim.
    target_features = torch.randn(
        B, 1, cfg.t_future,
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


@require_package("transformers")
@require_cuda
def test_uva_policy_with_aux_disabled_matches_vanilla():
    """SmolVLAUVAPolicy(enable_aux_loss=False) must produce bit-identical loss to SmolVLAPolicy."""
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla_uva.modeling_smolvla_uva import SmolVLAUVAPolicy

    # Build SmolVLAConfig with identical hyperparameters as UVA config (aux disabled)
    set_seed(42)
    vanilla_cfg = SmolVLAConfig(
        max_action_dim=7, chunk_size=10, n_action_steps=10, num_vlm_layers=4
    )
    vanilla_cfg.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    vanilla_cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    vanilla_cfg.device = "cuda"

    set_seed(42)
    uva_cfg = _make_uva_config(enable_aux_loss=False)

    vanilla = SmolVLAPolicy(vanilla_cfg).to("cuda").eval()
    set_seed(42)  # reseed so init RNG matches
    uva = SmolVLAUVAPolicy(uva_cfg).to("cuda").eval()

    # Copy vanilla weights into UVA so they're bit-identical on shared parameters.
    # video_head.* and any video_head_in_proj weights are UVA-only and stay random
    # — they're not called when enable_aux_loss=False so they don't affect output.
    vanilla_state = vanilla.state_dict()
    uva_state = uva.state_dict()
    for k in vanilla_state:
        if k in uva_state and uva_state[k].shape == vanilla_state[k].shape:
            uva_state[k] = vanilla_state[k].clone()
    uva.load_state_dict(uva_state, strict=False)

    B = 2
    set_seed(0)
    batch = {
        "observation.images.wrist": torch.rand(B, 1, 3, 224, 224, device="cuda"),
        "observation.state": torch.randn(B, 1, 7, device="cuda"),
        "action": torch.randn(B, vanilla_cfg.chunk_size, 7, device="cuda"),
        "observation.language.tokens": torch.zeros(B, 4, dtype=torch.long, device="cuda"),
        "observation.language.attention_mask": torch.ones(B, 4, dtype=torch.bool, device="cuda"),
    }
    noise = torch.randn(B, vanilla_cfg.chunk_size, vanilla_cfg.max_action_dim, device="cuda")
    time = torch.full((B,), 0.5, device="cuda")

    loss_v, _ = vanilla.forward(batch, noise=noise, time=time)  # pyright: ignore[reportGeneralTypeIssues]
    loss_u, _ = uva.forward(batch, noise=noise, time=time)  # pyright: ignore[reportGeneralTypeIssues]

    assert torch.allclose(loss_v, loss_u), (  # pyright: ignore[reportArgumentType]
        f"UVA(aux=False) must match vanilla: vanilla={loss_v.item()}, uva={loss_u.item()}"  # pyright: ignore[reportAttributeAccessIssue]
    )
