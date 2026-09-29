import torch
from torch.distributed.tensor import DTensor
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.qwen2_audio.modeling_qwen2_audio import Qwen2AudioEncoder
from lmms_engine.models.aero_realtime.modeling_aero_realtime import AeroRealtimeForConditionalGeneration

from ..aero_realtime_codec.modeling_aero_realtime_codec import AeroRealtimeCodecForConditionalGeneration
from ..aero_realtime_codec.modeling_sparse_vision import AeroRealtimeSparseVisionModel
from .configuration import AeroRealtimeStreamConfig


class ChunkedQwen2AudioEncoder(Qwen2AudioEncoder):
    def forward(self, input_features, attention_mask=None, **kwargs):
        features = input_features.to(self.conv1.weight.dtype)
        states = torch.nn.functional.gelu(self.conv1(features))
        states = torch.nn.functional.gelu(self.conv2(states)).transpose(1, 2)
        position_weight = self.embed_positions.weight
        if isinstance(position_weight, DTensor):
            position_weight = position_weight.full_tensor()
        states = states + position_weight[:states.shape[1]]
        states = torch.nn.functional.dropout(states, p=self.dropout, training=self.training)
        for layer in self.layers:
            if self.training and torch.rand([]) < self.layerdrop:
                continue
            states = layer(states, attention_mask=None, **kwargs)
        states = self.avg_pooler(states.transpose(1, 2)).transpose(1, 2)
        return BaseModelOutput(last_hidden_state=self.layer_norm(states))


class AeroRealtimeStreamForConditionalGeneration(AeroRealtimeCodecForConditionalGeneration):
    config_class = AeroRealtimeStreamConfig
    _tied_weights_keys = {}

    @property
    def spatial_merge_unit(self):
        return self.vision_tower.spatial_merge_unit

    def __init__(self, config):
        AeroRealtimeForConditionalGeneration.__init__(self, config)
        self.audio_tower = ChunkedQwen2AudioEncoder(config.audio_config)
        self.multi_modal_projector = torch.nn.Linear(config.audio_hidden_size, config.hidden_size)
        if config.backbone_family == "qwen3_5":
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
            self.vision_tower = Qwen3_5VisionModel._from_config(config.vision_config)
        elif config.backbone_family == "qwen3_vl":
            self.vision_tower = AeroRealtimeSparseVisionModel._from_config(config.vision_config)
        else:
            raise ValueError(f"Unsupported stream backbone: {config.backbone_family}")

    def get_audio_features(self, input_features, audio_attention_mask=None):
        states = self.audio_tower(input_features=input_features).last_hidden_state
        lengths = None
        if audio_attention_mask is not None:
            lengths = (audio_attention_mask.sum(-1) // 2).clamp(min=1, max=states.shape[1])
        return self.multi_modal_projector(states), lengths

    def get_sparse_vision_features(self, pixel_values_videos, video_patch_positions,
                                   video_frame_patch_counts, video_source_grid_hw):
        if self.config.backbone_family == "qwen3_vl":
            return super().get_sparse_vision_features(
                pixel_values_videos, video_patch_positions,
                video_frame_patch_counts, video_source_grid_hw
            )
        if pixel_values_videos.numel() == 0:
            return pixel_values_videos.new_zeros(
                (0, self.config.hidden_size), dtype=self.lm_head.weight.dtype
            )
        tower = self.vision_tower
        merge = tower.spatial_merge_size
        hidden = tower.patch_embed(pixel_values_videos.reshape(pixel_values_videos.shape[0], -1))
        pos_parts = []
        rope_parts = []
        cursor = 0
        lengths = [0]
        for count, hw in zip(video_frame_patch_counts.tolist(), video_source_grid_hw.tolist()):
            count = int(count)
            if not count:
                continue
            h, w = map(int, hw)
            grid = torch.tensor([[1, h, w]], device=hidden.device)
            coords = video_patch_positions[cursor:cursor + count, 1:]
            order = (coords[:, 0] // merge * (w // merge) + coords[:, 1] // merge) * (merge * merge)
            order += coords[:, 0] % merge * merge + coords[:, 1] % merge
            pos_parts.append(tower.fast_pos_embed_interpolate(grid)[order])
            rope_parts.append(tower.rot_pos_emb(grid)[order])
            cursor += count
            lengths.append(lengths[-1] + count)
        hidden = hidden + torch.cat(pos_parts).to(hidden.dtype)
        rope = torch.cat(rope_parts)
        angles = torch.cat((rope, rope), dim=-1)
        position_embeddings = (angles.cos(), angles.sin())
        cu_seqlens = torch.tensor(lengths, device=hidden.device, dtype=torch.int32)
        for block in tower.blocks:
            hidden = block(hidden, cu_seqlens=cu_seqlens,
                           position_embeddings=position_embeddings)
        return tower.merger(hidden)
