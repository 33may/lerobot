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

"""Characterization test pinning VLAFlowMatching.forward behavior before/after refactor.

The Task 2 refactor extracts a _compute_suffix_out helper from forward(). This test
asserts that for a fixed seed/batch/noise/time, the returned loss is bit-identical.
"""

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.utils.random_utils import set_seed
from tests.utils import require_cuda, require_package


@require_package("transformers")
@require_cuda
def test_vlaflowmatching_forward_deterministic():
    """For a fixed seed and inputs, VLAFlowMatching.forward must produce identical losses.

    Run twice with same inputs — outputs must match. After Task 2 refactor, output must
    still match the pinned reference value below.
    """
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    set_seed(42)
    # n_action_steps=10 (<= chunk_size) — SmolVLAConfig's default n_action_steps=50
    # would fail __post_init__ validation against chunk_size=10.
    config = SmolVLAConfig(max_action_dim=7, chunk_size=10, n_action_steps=10, num_vlm_layers=4)
    config.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
    }
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    config.device = "cuda"

    policy = SmolVLAPolicy(config).to("cuda").eval()

    B = 2
    batch = {
        "observation.images.wrist": torch.rand(B, 1, 3, 224, 224, device="cuda"),
        "observation.state": torch.randn(B, 1, 7, device="cuda"),
        "action": torch.randn(B, config.chunk_size, 7, device="cuda"),
        "observation.language.tokens": torch.zeros(B, 4, dtype=torch.long, device="cuda"),
        # bool is the canonical HF dtype for attention_mask (matches real dataloader output)
        "observation.language.attention_mask": torch.ones(B, 4, dtype=torch.bool, device="cuda"),
    }

    set_seed(0)
    noise = torch.randn(B, config.chunk_size, config.max_action_dim, device="cuda")
    time = torch.full((B,), 0.5, device="cuda")

    # SmolVLAPolicy.forward returns (loss, loss_dict) tuple, but its return-type annotation
    # upstream says dict[str, Tensor]; pyright pessimistically infers strs from unpack. Suppress.
    loss1, _ = policy.forward(batch, noise=noise, time=time)  # pyright: ignore[reportGeneralTypeIssues]
    loss2, _ = policy.forward(batch, noise=noise, time=time)  # pyright: ignore[reportGeneralTypeIssues]

    assert torch.allclose(loss1, loss2), "forward must be deterministic for fixed inputs"  # pyright: ignore[reportArgumentType]
    # Pinned reference from pre-refactor run (regression guard for Task 2)
    EXPECTED_LOSS = 1.6656427383  # 10 decimal places
    assert abs(loss1.item() - EXPECTED_LOSS) < 1e-6, (  # pyright: ignore[reportAttributeAccessIssue]
        f"forward output drifted from pre-refactor reference: {loss1.item()} != {EXPECTED_LOSS}"  # pyright: ignore[reportAttributeAccessIssue]
    )
    print(f"REFERENCE_LOSS={loss1.item():.10f}")  # pyright: ignore[reportAttributeAccessIssue]
