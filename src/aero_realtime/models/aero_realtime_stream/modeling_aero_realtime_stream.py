from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.qwen2_audio.modeling_qwen2_audio import Qwen2AudioEncoder
from lmms_engine.models.aero_realtime.modeling_aero_realtime import (
    AeroRealtimeCausalLMOutputWithPast,
    AeroRealtimeForConditionalGeneration,
    AeroRealtimePreTrainedModel,
)
from lmms_engine.models.aero_realtime.backbone_registry import family_text_model_cls

from .configuration_aero_realtime_stream import AeroRealtimeStreamConfig
from .modeling_sparse_vision import AeroRealtimeSparseVisionModel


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


class AeroRealtimeStreamForConditionalGeneration(AeroRealtimeForConditionalGeneration):
    config_class = AeroRealtimeStreamConfig
    _tied_weights_keys = {}

    @property
    def spatial_merge_unit(self):
        return self.vision_tower.spatial_merge_unit

    def __init__(self, config):
        if config.enable_audio:
            AeroRealtimeForConditionalGeneration.__init__(self, config)
            self.audio_tower = ChunkedQwen2AudioEncoder(config.audio_config)
            self.multi_modal_projector = torch.nn.Linear(config.audio_hidden_size, config.hidden_size)
        else:
            AeroRealtimePreTrainedModel.__init__(self, config)
            self.vocab_size = config.text_config.vocab_size
            self.language_model = family_text_model_cls(config.backbone_family)._from_config(config.text_config)
            self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
            self.rope_deltas = None
        if config.backbone_family == "qwen3_5":
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
            self.vision_tower = Qwen3_5VisionModel._from_config(config.vision_config)
        elif config.backbone_family == "qwen3_vl":
            self.vision_tower = AeroRealtimeSparseVisionModel._from_config(config.vision_config)
        else:
            raise ValueError(f"Unsupported stream backbone: {config.backbone_family}")
        if not config.enable_audio:
            self.post_init()

    @property
    def audio_tower_dtype(self) -> torch.dtype:
        if not self.config.enable_audio:
            raise ValueError("Audio inputs require enable_audio=True")
        try:
            return next(self.audio_tower.parameters()).dtype
        except StopIteration:
            return torch.float32

    def get_audio_features(self, input_features, audio_attention_mask=None):
        if not self.config.enable_audio:
            raise ValueError("Audio inputs require enable_audio=True")
        states = self.audio_tower(input_features=input_features).last_hidden_state
        lengths = None
        if audio_attention_mask is not None:
            lengths = (audio_attention_mask.sum(-1) // 2).clamp(min=1, max=states.shape[1])
        return self.multi_modal_projector(states), lengths

    @staticmethod
    def _unpad_audio_features(audio_features, audio_output_lengths):
        lengths = audio_output_lengths.tolist()
        return torch.cat([feat[:length] for feat, length in zip(audio_features, lengths)], dim=0)

    def get_sparse_vision_features(self, pixel_values_videos, video_patch_positions,
                                   video_frame_patch_counts, video_source_grid_hw):
        if self.config.backbone_family == "qwen3_vl":
            out = self.vision_tower(
                pixel_values_videos,
                video_patch_positions,
                video_frame_patch_counts,
                video_source_grid_hw,
            )
            return out.merged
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

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        text_stream_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        input_features: Optional[torch.FloatTensor] = None,
        audio_attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        video_patch_positions: Optional[torch.LongTensor] = None,
        video_frame_patch_counts: Optional[torch.LongTensor] = None,
        video_source_grid_hw: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, AeroRealtimeCausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        embed_ids = text_stream_ids if text_stream_ids is not None else input_ids

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(embed_ids)

        if pixel_values is not None:
            image_features = self.get_vision_features(pixel_values, grid_thw=image_grid_thw)
            image_mask = input_ids == self.config.image_token_index
            n_image_tokens = int(image_mask.sum().item())
            n_image_features = int(image_features.shape[0])
            if n_image_tokens != n_image_features:
                raise ValueError(
                    f"Image token count ({n_image_tokens}) does not match "
                    f"image feature count ({n_image_features})."
                )
            inputs_embeds = inputs_embeds.masked_scatter(
                image_mask.unsqueeze(-1).expand_as(inputs_embeds),
                image_features.to(inputs_embeds.dtype),
            )

        video_features = None
        if pixel_values_videos is not None:
            if self.config.require_explicit_position_ids and position_ids is None:
                raise ValueError(
                    "codec video samples require explicit position_ids; refusing to "
                    "build dense video_grid_thw positions."
                )
            for name, tensor in (
                ("video_patch_positions", video_patch_positions),
                ("video_frame_patch_counts", video_frame_patch_counts),
                ("video_source_grid_hw", video_source_grid_hw),
            ):
                if tensor is None:
                    raise ValueError(f"{name} is required when pixel_values_videos is given")
            video_features = self.get_sparse_vision_features(
                pixel_values_videos,
                video_patch_positions,
                video_frame_patch_counts,
                video_source_grid_hw,
            )

        audio_features = None
        audio_features_flat = None
        if input_features is not None:
            input_features = input_features.to(self.audio_tower_dtype)
            audio_features, audio_output_lengths = self.get_audio_features(
                input_features, audio_attention_mask=audio_attention_mask
            )
            if audio_output_lengths is not None:
                audio_features_flat = self._unpad_audio_features(audio_features, audio_output_lengths)
            else:
                audio_features_flat = audio_features.reshape(-1, audio_features.shape[-1])

        if video_features is not None:
            video_mask = input_ids == self.config.video_token_index
            n_video_tokens = int(video_mask.sum().item())
            n_video_features = int(video_features.shape[0])
            if n_video_tokens != n_video_features:
                raise ValueError(
                    f"Video token count ({n_video_tokens}) does not match "
                    f"video feature count ({n_video_features})."
                )
            inputs_embeds = inputs_embeds.masked_scatter(
                video_mask.unsqueeze(-1).expand_as(inputs_embeds),
                video_features.to(inputs_embeds.dtype),
            )

        if audio_features_flat is not None:
            audio_mask = input_ids == self.config.audio_token_index
            n_audio_tokens = int(audio_mask.sum().item())
            n_audio_features = int(audio_features_flat.shape[0])
            if n_audio_tokens != n_audio_features:
                raise ValueError(
                    f"Audio token count ({n_audio_tokens}) does not match "
                    f"audio feature count ({n_audio_features})."
                )
            inputs_embeds_flat = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
            audio_mask_flat = audio_mask.reshape(-1)
            inputs_embeds_flat[audio_mask_flat] = inputs_embeds_flat[audio_mask_flat] + audio_features_flat.to(
                inputs_embeds.dtype
            )
            inputs_embeds = inputs_embeds_flat.reshape(inputs_embeds.shape)

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1).to(shift_logits.device),
            )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return AeroRealtimeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            audio_hidden_states=audio_features_flat,
            vision_hidden_states=video_features,
        )
