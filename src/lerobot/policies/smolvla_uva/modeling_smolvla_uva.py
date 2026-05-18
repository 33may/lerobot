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

"""SmolVLA-UVA: SmolVLA + UVA-style auxiliary future-feature prediction.

Adds a video head reading suffix_out[:, :t_future] and an MSE-vs-teacher-features
auxiliary loss. Inference path is identical to SmolVLA (video head dropped).
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    VLAFlowMatching,
)
from lerobot.policies.smolvla_uva.configuration_smolvla_uva import SmolVLAUVAConfig
from lerobot.policies.smolvla_uva.video_head import VideoHead
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)


class VLAFlowMatchingUVA(VLAFlowMatching):
    """Inner model: SmolVLA + video head sharing suffix_out."""

    def __init__(self, config: SmolVLAUVAConfig, rtc_processor=None):
        super().__init__(config, rtc_processor=rtc_processor)
        self.config: SmolVLAUVAConfig
        expert_hidden = self.vlm_with_expert.expert_hidden_size
        h_in = config.video_head_hidden if config.video_head_hidden > 0 else expert_hidden
        # Optional projection: map expert_hidden → video_head_hidden when they differ.
        # suffix_out is always (B, T, expert_hidden); VideoHead expects (B, T, h_in).
        if h_in != expert_hidden:
            self.video_head_in_proj = torch.nn.Linear(expert_hidden, h_in, bias=False)
        else:
            self.video_head_in_proj = None
        self.video_head = VideoHead(
            h_in=h_in,
            feat_dim=config.teacher_feature_dim,
            t_future=config.t_future,
            num_patches=config.teacher_spatial_size ** 2,
        )

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        images, img_masks, lang_tokens, lang_masks, state,
        actions, noise=None, time=None,
        *,
        target_features: Tensor | None = None,
    ):
        """Dual-mode forward.

        - When `target_features is None`: signature-compatible with parent
          `VLAFlowMatching.forward` (8 positional args). Delegates to `super().forward(...)`,
          returns Tensor of action losses (reduction='none'). This is the path
          `SmolVLAPolicy.forward` exercises when `enable_aux_loss=False`.

        - When `target_features` is provided (UVA path, keyword-only): runs the full
          dual-loss pipeline and returns `(action_losses, video_losses)`.

        Args:
            target_features: (B, t_future, S, S, feat_dim) future-frame teacher features.
                Keyword-only so the parent's positional calling convention still maps
                cleanly to the vanilla path.
        """
        if target_features is None:
            # Vanilla path — reuse parent's full action-loss pipeline.
            return super().forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)

        # UVA path: compute both losses sharing suffix_out
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        suffix_out = self._compute_suffix_out(
            images, img_masks, lang_tokens, lang_masks, state, x_t, time
        )
        v_t = self.action_out_proj(suffix_out)
        action_losses = F.mse_loss(u_t, v_t, reduction="none")

        # Video head consumes the first t_future tokens of suffix_out.
        # Project from expert_hidden to video_head_hidden if they differ.
        vh_input = suffix_out[:, : self.config.t_future]
        if self.video_head_in_proj is not None:
            vh_input = self.video_head_in_proj(vh_input)
        z_pred = self.video_head(vh_input)
        # z_pred: (B, T, num_patches, feat_dim)
        # target: (B, T, S, S, feat_dim) → flatten S*S to match num_patches
        B, T, S1, S2, D = target_features.shape
        target_flat = target_features.reshape(B, T, S1 * S2, D)
        video_losses = F.mse_loss(z_pred, target_flat.to(z_pred.dtype), reduction="none")
        return action_losses, video_losses


class SmolVLAUVAPolicy(SmolVLAPolicy):
    """Outer policy: combines action and video losses; inference is vanilla."""

    config_class = SmolVLAUVAConfig
    name = "smolvla_uva"

    config: SmolVLAUVAConfig  # narrow self.config from parent's SmolVLAConfig

    def __init__(self, config: SmolVLAUVAConfig, **kwargs):
        # Let parent run its full init (sets config, rtc_processor, model, reset queues),
        # then swap the inner model for the UVA variant. Slight waste (creates a vanilla
        # VLAFlowMatching that is immediately discarded), but robust against future
        # additions to SmolVLAPolicy.__init__ that we would otherwise have to mirror.
        super().__init__(config, **kwargs)
        self.model = VLAFlowMatchingUVA(config, rtc_processor=self.rtc_processor)

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, batch: dict[str, Tensor], noise=None, time=None, reduction: str = "mean"
    ):
        """Returns (total_loss_tensor, loss_dict). Upstream's annotation is wrong (says dict)."""
        if not self.config.enable_aux_loss:
            # Parent's forward calls self.model.forward(...) with 8 positional args
            # (no target_features). VLAFlowMatchingUVA.forward delegates to its parent's
            # forward when target_features is None, so the vanilla path runs unchanged.
            return super().forward(batch, noise, time, reduction)

        if self.config.teacher_features_key not in batch:
            raise KeyError(
                f"UVA training requires '{self.config.teacher_features_key}' in batch. "
                f"Bake the dataset via vbti/logic/dataset/add_video_features.py."
            )

        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = self.prepare_action(batch)
        actions_is_pad = batch.get("actions_id_pad")

        # video_features is baked as the full (t_future, S, S, D) future window per
        # row (add_video_features.py). observation_delta_indices stays [0], so the
        # dataloader gathers it at a single timestep, adding a size-1 obs-step dim:
        # batch shape is (B, 1, t_future, S, S, D). Drop that obs-step dim.
        target_features = batch[self.config.teacher_features_key]
        if target_features.ndim == 6:
            target_features = target_features[:, -1]  # (B, t_future, S, S, D)
        T = target_features.shape[1]
        if T != self.config.t_future:
            raise ValueError(
                f"'{self.config.teacher_features_key}' window depth {T} != "
                f"t_future={self.config.t_future}. Re-bake with matching t_future."
            )

        action_losses, video_losses = self.model.forward(
            images, img_masks, lang_tokens, lang_masks, state,
            actions, noise, time,
            target_features=target_features,
        )

        if actions_is_pad is not None:
            action_losses = action_losses * (~actions_is_pad).unsqueeze(-1)
        action_losses = action_losses[:, :, : self.config.max_action_dim]

        action_loss = action_losses.mean()
        video_loss = video_losses.mean()
        total_loss = action_loss + self.config.aux_weight * video_loss

        loss_dict = {
            "loss": total_loss.item(),
            "action_loss": action_loss.item(),
            "video_loss": video_loss.item(),
            "aux_weight": self.config.aux_weight,
        }
        return total_loss, loss_dict

