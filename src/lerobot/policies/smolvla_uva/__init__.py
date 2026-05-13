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

"""SmolVLA-UVA: SmolVLA with UVA-style auxiliary future-feature prediction."""

from lerobot.policies.smolvla_uva.configuration_smolvla_uva import SmolVLAUVAConfig
from lerobot.policies.smolvla_uva.modeling_smolvla_uva import (
    SmolVLAUVAPolicy,
    VLAFlowMatchingUVA,
)
from lerobot.policies.smolvla_uva.video_head import VideoHead

__all__ = ["SmolVLAUVAConfig", "SmolVLAUVAPolicy", "VLAFlowMatchingUVA", "VideoHead"]
