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

"""VideoHead: token-aligned MLP for UVA-style auxiliary feature prediction.

Reads suffix_out tokens from the action expert and projects them to per-patch
target features in the teacher's space. Lightweight by design (~1.1M params) so
the backbone, not the head, carries the prediction signal.
"""

import torch
from torch import Tensor, nn


class VideoHead(nn.Module):
    def __init__(self, h_in: int, feat_dim: int, t_future: int, num_patches: int):
        """
        Args:
            h_in: backbone hidden dim (matches SmolVLA expert_hidden_size).
            feat_dim: target feature dim (e.g., 1152 for SmolVLM-500M SigLIP last layer).
            t_future: number of future timesteps to predict.
            num_patches: spatial grid size flattened (e.g., 4x4 -> 16).
        """
        super().__init__()
        self.temporal_emb = nn.Parameter(torch.zeros(t_future, h_in))
        self.spatial_emb = nn.Parameter(torch.zeros(num_patches, h_in))
        self.norm = nn.LayerNorm(h_in)
        self.mlp = nn.Sequential(
            nn.Linear(h_in, h_in),
            nn.GELU(),
            nn.LayerNorm(h_in),
            nn.Linear(h_in, feat_dim),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Small-variance init (std=0.02, ViT/SigLIP convention) on Linear weights.

        Aux-head invariant: the head should start near-neutral so initial loss
        reduction is driven by backbone changes, not by the head explaining
        targets on its own. Default Kaiming init produces unit-variance outputs
        which lets the head eat too much of the early-training loss reduction.
        """
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z: Tensor) -> Tensor:
        """
        Args:
            z: backbone tokens, shape (B, T, h_in). T == t_future.

        Returns:
            (B, T, num_patches, feat_dim) predicted features per patch.
        """
        z = z + self.temporal_emb[None]                           # (B, T, h_in)
        z = z.unsqueeze(2) + self.spatial_emb[None, None]          # (B, T, num_patches, h_in)
        z = self.norm(z)
        return self.mlp(z)
