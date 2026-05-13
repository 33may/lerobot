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

"""Checkpoint loading tests: UVA <-> vanilla SmolVLA."""

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla_uva.configuration_smolvla_uva import SmolVLAUVAConfig
from lerobot.policies.smolvla_uva.modeling_smolvla_uva import SmolVLAUVAPolicy
from lerobot.utils.random_utils import set_seed
from tests.utils import require_cuda, require_package


def _common_features(cfg):
    cfg.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    cfg.device = "cuda"


def _build_uva_cfg() -> SmolVLAUVAConfig:
    cfg = SmolVLAUVAConfig(
        max_action_dim=7, chunk_size=10, n_action_steps=10, num_vlm_layers=4,
        t_future=2, teacher_feature_dim=64, teacher_spatial_size=2,
        video_head_hidden=64,
        teacher_features_key="observation.video_features.siglip_output_2x2",
    )
    _common_features(cfg)
    return cfg


def _build_vanilla_cfg() -> SmolVLAConfig:
    cfg = SmolVLAConfig(max_action_dim=7, chunk_size=10, n_action_steps=10, num_vlm_layers=4)
    _common_features(cfg)
    return cfg


@require_package("transformers")
@require_cuda
def test_load_vanilla_state_into_uva_fresh_inits_video_head():
    """Loading vanilla state_dict into UVA: video_head.* keys initialized fresh; no crash."""
    set_seed(42)
    vanilla = SmolVLAPolicy(_build_vanilla_cfg()).to("cuda").eval()
    vanilla_state = vanilla.state_dict()

    set_seed(42)
    uva = SmolVLAUVAPolicy(_build_uva_cfg()).to("cuda").eval()

    # Snapshot video_head weights BEFORE load to verify they don't change
    pre_load_vh_weight = uva.model.video_head.mlp[0].weight.clone()

    result = uva.load_state_dict(vanilla_state, strict=False)

    # No 'unexpected keys' (vanilla has subset of UVA's keys)
    assert len(result.unexpected_keys) == 0
    # Missing keys = video_head.* and (if present) video_head_in_proj.* — fresh-inited
    missing_video = [k for k in result.missing_keys if k.startswith("model.video_head")]
    assert len(missing_video) > 0, "expected video_head.* keys missing from vanilla state"

    # video_head weight is unchanged (we didn't overwrite it)
    post_load_vh_weight = uva.model.video_head.mlp[0].weight
    assert torch.equal(pre_load_vh_weight, post_load_vh_weight), \
        "video_head weights changed unexpectedly during vanilla load"


@require_package("transformers")
@require_cuda
def test_load_uva_state_into_vanilla_drops_video_head():
    """Loading UVA state_dict into vanilla: video_head.* keys dropped silently (strict=False)."""
    set_seed(42)
    uva = SmolVLAUVAPolicy(_build_uva_cfg()).to("cuda").eval()
    uva_state = uva.state_dict()

    set_seed(42)
    vanilla = SmolVLAPolicy(_build_vanilla_cfg()).to("cuda").eval()

    result = vanilla.load_state_dict(uva_state, strict=False)

    # Unexpected keys = video_head.* (UVA-only modules)
    unexpected_video = [k for k in result.unexpected_keys if k.startswith("model.video_head")]
    assert len(unexpected_video) > 0, "expected video_head.* keys unexpected in vanilla policy"
    # No missing keys (UVA state is a superset)
    assert len(result.missing_keys) == 0, f"unexpected missing keys: {result.missing_keys}"


@require_package("transformers")
@require_cuda
def test_uva_to_uva_full_load():
    """Loading UVA state into UVA: bit-identical, no missing/unexpected keys."""
    set_seed(42)
    uva_src = SmolVLAUVAPolicy(_build_uva_cfg()).to("cuda").eval()
    state = uva_src.state_dict()

    set_seed(43)  # different seed → different init
    uva_dst = SmolVLAUVAPolicy(_build_uva_cfg()).to("cuda").eval()

    result = uva_dst.load_state_dict(state, strict=True)
    assert len(result.missing_keys) == 0
    assert len(result.unexpected_keys) == 0

    # Verify a video_head weight matches after load
    assert torch.equal(
        uva_src.model.video_head.mlp[0].weight,
        uva_dst.model.video_head.mlp[0].weight,
    )
