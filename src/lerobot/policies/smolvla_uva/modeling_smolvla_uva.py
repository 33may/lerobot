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
        actions, target_features,
        noise=None, time=None,
    ) -> tuple[Tensor, Tensor]:
        """Forward returning (action_losses, video_losses) — both reduction='none'.

        Args:
            target_features: (B, t_future, S, S, feat_dim) future-frame teacher features.

        Note: intentional Liskov violation. Adds a required positional `target_features`
        param that parent `VLAFlowMatching.forward` does not have, and returns a tuple
        rather than a single Tensor. The class is only invoked by `SmolVLAUVAPolicy`
        (a subclass of `SmolVLAPolicy`) which is aware of the new signature.
        When enable_aux_loss=False, SmolVLAUVAPolicy bypasses this method entirely via
        _forward_vanilla, which calls VLAFlowMatching.forward directly.
        """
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
            # SmolVLAPolicy.forward calls self.model.forward with 8 positional args,
            # landing `noise` in VLAFlowMatchingUVA's `target_features` slot.
            # Fix: call VLAFlowMatching.forward (parent of VLAFlowMatchingUVA) directly
            # on self.model, bypassing the overridden signature.
            return self._forward_vanilla(batch, noise, time, reduction)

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

        # delta_indices include t=0 at index 0; drop it and keep t=1..t_future
        target_features = batch[self.config.teacher_features_key]
        T = target_features.shape[1]
        if T == self.config.t_future + 1:
            target_features = target_features[:, 1:]
        elif T != self.config.t_future:
            raise ValueError(
                f"'{self.config.teacher_features_key}' has shape[1]={T}; expected "
                f"t_future={self.config.t_future} or t_future+1={self.config.t_future + 1}"
            )

        action_losses, video_losses = self.model.forward(
            images, img_masks, lang_tokens, lang_masks, state,
            actions, target_features, noise, time,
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

    def _forward_vanilla(
        self, batch: dict[str, Tensor], noise=None, time=None, reduction: str = "mean"
    ):
        """Replicate SmolVLAPolicy.forward but call VLAFlowMatching.forward directly.

        Needed because SmolVLAPolicy.forward calls self.model.forward with 8 positional
        args, which would land `noise` in VLAFlowMatchingUVA.forward's `target_features`
        slot. By calling VLAFlowMatching.forward (the grandparent class method) as an
        unbound call on self.model, we bypass the UVA override and get vanilla behavior.
        """
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = self.prepare_action(batch)
        actions_is_pad = batch.get("actions_id_pad")
        loss_dict = {}

        # Call VLAFlowMatching.forward (grandparent) directly — bypasses UVA override.
        losses = VLAFlowMatching.forward(self.model, images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
        loss_dict["losses_after_forward"] = losses.clone().mean().item()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone().mean().item()

        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone().mean().item()

        if reduction == "none":
            per_sample_loss = losses.mean(dim=(1, 2))
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict
        else:
            loss = losses.mean()
            loss_dict["loss"] = loss.item()
            return loss, loss_dict
