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

"""Unit tests for VideoHead — the aux-loss prediction head."""

import torch

from lerobot.policies.smolvla_uva.video_head import VideoHead


def test_video_head_output_shape():
    """Output shape is (B, T, num_patches, feat_dim)."""
    head = VideoHead(h_in=64, feat_dim=128, t_future=4, num_patches=16)
    z = torch.randn(2, 4, 64)
    out = head(z)
    assert out.shape == (2, 4, 16, 128)


def test_video_head_positional_embeddings_zero_init():
    """Temporal & spatial pos embeddings must start at zero so head starts neutral."""
    head = VideoHead(h_in=64, feat_dim=128, t_future=4, num_patches=16)
    assert torch.equal(head.temporal_emb, torch.zeros(4, 64))
    assert torch.equal(head.spatial_emb, torch.zeros(16, 64))


def test_video_head_gradient_flows_to_input():
    """Backward from MSE loss must produce non-zero gradient on input z."""
    head = VideoHead(h_in=64, feat_dim=128, t_future=4, num_patches=16)
    z = torch.randn(2, 4, 64, requires_grad=True)
    target = torch.randn(2, 4, 16, 128)
    loss = torch.nn.functional.mse_loss(head(z), target)
    loss.backward()
    assert z.grad is not None
    assert (z.grad.abs().sum() > 0).item(), "gradient must propagate to input"


def test_video_head_parameter_count_small():
    """Head must stay ~1M params — large enough to project, small enough to be lossy."""
    head = VideoHead(h_in=720, feat_dim=1152, t_future=4, num_patches=16)
    n_params = sum(p.numel() for p in head.parameters())
    assert 500_000 < n_params < 2_000_000, f"got {n_params} params, expected ~1.1M"


def test_video_head_positional_embeddings_are_trainable():
    """Pos embeddings must be nn.Parameter (trainable), not buffers."""
    head = VideoHead(h_in=64, feat_dim=128, t_future=4, num_patches=16)
    assert head.temporal_emb.requires_grad
    assert head.spatial_emb.requires_grad


def test_video_head_gradient_flows_to_positional_embeddings():
    """Backward must also produce gradient on temporal/spatial embeddings."""
    head = VideoHead(h_in=64, feat_dim=128, t_future=4, num_patches=16)
    z = torch.randn(2, 4, 64)
    target = torch.randn(2, 4, 16, 128)
    loss = torch.nn.functional.mse_loss(head(z), target)
    loss.backward()
    assert head.temporal_emb.grad is not None
    assert head.spatial_emb.grad is not None
    assert (head.temporal_emb.grad.abs().sum() > 0).item()
    assert (head.spatial_emb.grad.abs().sum() > 0).item()
