# coding=utf-8
"""Aero Realtime Codec: Aero Realtime with a sparse per-frame video path.

Keeps Aero's audio tower, audio projector, language model, text stream, logits
and loss exactly as-is, and replaces only the *video* feature path with the
sparse Qwen3-VL encoder (:class:`AeroRealtimeSparseVisionModel`).  Dense
``video_grid_thw`` position construction is never used: codec samples supply
explicit ``position_ids`` and per-patch original coordinates.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers.modeling_outputs import CausalLMOutputWithPast

from lmms_engine.models.aero_realtime.modeling_aero_realtime import (
    AeroRealtimeCausalLMOutputWithPast,
    AeroRealtimeForConditionalGeneration,
)

from .configuration_aero_realtime_codec import AeroRealtimeCodecConfig
from .modeling_sparse_vision import AeroRealtimeSparseVisionModel


class AeroRealtimeCodecForConditionalGeneration(AeroRealtimeForConditionalGeneration):
    """Aero Realtime with the sparse, frame-isolated codec video encoder."""

    config_class = AeroRealtimeCodecConfig

    def __init__(self, config: AeroRealtimeCodecConfig):
        super().__init__(config)
        # Swap the dense vision tower for the sparse one, sharing the same
        # Qwen3-VL vision config so released weights load unchanged.
        self.vision_tower = AeroRealtimeSparseVisionModel._from_config(config.vision_config)

    # ------------------------------------------------------------------
    # Sparse vision entry point
    # ------------------------------------------------------------------
    def get_sparse_vision_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_patch_positions: torch.LongTensor,
        video_frame_patch_counts: torch.LongTensor,
        video_source_grid_hw: torch.LongTensor,
    ) -> torch.Tensor:
        """Encode sparse codec patches; one feature per selected 2x2 block."""
        from .flops import record_sparse_vision_work

        record_sparse_vision_work(video_frame_patch_counts.detach().cpu().tolist())
        out = self.vision_tower(
            pixel_values_videos,
            video_patch_positions,
            video_frame_patch_counts,
            video_source_grid_hw,
        )
        return out.merged

    @property
    def audio_tower_dtype(self) -> torch.dtype:
        try:
            return next(self.audio_tower.parameters()).dtype
        except StopIteration:
            return torch.float32

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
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
        # Sparse codec video inputs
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

        # 1. Text embeddings (realtime text stream where provided).
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(embed_ids)

        # 2. Images (dense path unchanged; not used by codec video samples).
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

        # 3. Sparse video features.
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

        # 4. Audio features (unchanged), except we cast the mel input to the
        # model dtype: the feature extractor always emits float32 while the
        # audio tower conv weights are bf16 under training autocast.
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

        # 5a. Scatter sparse video features at video placeholders.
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

        # 5b. Add audio features on audio placeholders (unchanged).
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

        # 6. Language model + LM head + loss (unchanged).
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
