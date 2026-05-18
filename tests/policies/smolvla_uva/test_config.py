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

"""Tests for SmolVLAUVAConfig validation."""

import pytest

from lerobot.policies.smolvla_uva.configuration_smolvla_uva import SmolVLAUVAConfig


def test_default_config_valid():
    """Defaults must pass __post_init__ unchanged."""
    cfg = SmolVLAUVAConfig()
    assert cfg.aux_weight == 0.3
    assert cfg.t_future == 4
    assert cfg.teacher_spatial_size == 4
    assert cfg.teacher_feature_dim == 1152
    assert cfg.enable_aux_loss is True


def test_config_observation_delta_indices_always_single():
    """observation_delta_indices must stay [0] regardless of enable_aux_loss.

    The future-frame window is baked into each row by add_video_features.py, NOT
    gathered via delta indices — because LeRobot applies one delta list to ALL
    observation.* keys, which would corrupt the image/state observation.
    """
    assert SmolVLAUVAConfig(t_future=4).observation_delta_indices == [0]
    assert SmolVLAUVAConfig(enable_aux_loss=False).observation_delta_indices == [0]


def test_config_validates_key_vs_spatial_size_mismatch():
    """Feature key encoding ..._4x4 with teacher_spatial_size=8 must raise."""
    with pytest.raises(ValueError, match="teacher_features_key"):
        SmolVLAUVAConfig(
            teacher_features_key="observation.video_features.siglip_output_4x4",
            teacher_spatial_size=8,
        )


def test_config_validates_t_future_within_chunk_size():
    """t_future > chunk_size is structurally impossible (head reads first T tokens)."""
    with pytest.raises(ValueError, match="t_future"):
        SmolVLAUVAConfig(t_future=100, chunk_size=50, n_action_steps=50)


def test_config_registered_as_smolvla_uva():
    """Config must register so policy factory's dynamic fallback finds it."""
    from lerobot.configs.policies import PreTrainedConfig

    # Import triggers the @register_subclass decorator
    import lerobot.policies.smolvla_uva.configuration_smolvla_uva  # noqa: F401

    assert "smolvla_uva" in PreTrainedConfig.get_known_choices()


def test_config_aux_off_skips_validation():
    """enable_aux_loss=False must early-return from __post_init__, skipping aux validation."""
    # t_future=999 would fail validation if aux were on, but aux is off — must construct.
    cfg = SmolVLAUVAConfig(enable_aux_loss=False, t_future=999, chunk_size=50, n_action_steps=50)
    assert cfg.observation_delta_indices == [0]


def test_config_key_without_grid_suffix_skips_validation():
    """A key that doesn't end in _NxN bypasses the spatial-size check by design."""
    # Should NOT raise even though spatial_size=8 doesn't match anything in the key.
    cfg = SmolVLAUVAConfig(
        teacher_features_key="observation.video_features.custom_no_grid_suffix",
        teacher_spatial_size=8,
    )
    assert cfg.teacher_spatial_size == 8
