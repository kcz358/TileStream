# coding=utf-8
"""RMPad and fused-LCE forward for Aero Realtime Codec."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.distributed as dist
from torch import nn
from transformers.utils import is_flash_attn_2_available

from lmms_engine.models.aero_realtime.aero_realtime_liger import _get_audio_features_rmpad
from lmms_engine.models.aero_realtime.modeling_aero_realtime import AeroRealtimeCausalLMOutputWithPast
from lmms_engine.models.sequence_packing_utils import _unpad_input
from lmms_engine.parallel.sequence_parallel.ulysses import (
    calculate_seq_len_per_rank,
    gather_outputs_and_unpad,
    get_ulysses_sequence_parallel_group,
    get_ulysses_sequence_parallel_world_size,
    pad_to_max_across_ranks,
    slice_input_tensor,
    ulysses_pad,
)

if is_flash_attn_2_available():
    from flash_attn.bert_padding import index_first_axis, rearrange

try:
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss

    _HAS_LIGER = True
except Exception:
    _HAS_LIGER = False


def aero_realtime_codec_lce_forward(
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
):
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict
    if input_ids is None:
        raise ValueError("input_ids are required for codec RMPad forward")
    if pixel_values_videos is not None and position_ids is None:
        raise ValueError("codec video samples require explicit position_ids")

    sp_size = get_ulysses_sequence_parallel_world_size()
    packed_ids, indices, cu_seq_lens, _ = _unpad_input(input_ids, attention_mask=attention_mask)
    embed_ids = text_stream_ids.reshape(-1)[indices] if text_stream_ids is not None else packed_ids

    if position_ids is None:
        batch_size, seq_length = input_ids.shape
        position_ids = torch.arange(seq_length, device=input_ids.device).view(1, 1, -1).expand(3, batch_size, -1)
    position_ids = index_first_axis(
        rearrange(position_ids, "c b s ... -> (b s) c ..."), indices
    ).transpose(0, 1).unsqueeze(1)

    pad_size = 0
    if sp_size > 1:
        packed_ids, position_ids, pad_size = ulysses_pad(
            packed_ids.unsqueeze(0), position_ids, sp_size=sp_size
        )
        packed_ids = packed_ids.squeeze(0)
        if pad_size > 0:
            embed_ids = torch.nn.functional.pad(
                embed_ids, (0, pad_size), value=self.config.rt_pad_token_index
            )
            cu_seq_lens = torch.cat(
                [cu_seq_lens, cu_seq_lens.new_tensor([cu_seq_lens[-1].item() + pad_size])]
            )

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(embed_ids)
    elif pixel_values is not None or pixel_values_videos is not None or input_features is not None:
        inputs_embeds = inputs_embeds.clone()

    image_features = None
    if pixel_values is not None:
        image_features = self.get_vision_features(pixel_values, grid_thw=image_grid_thw)
        image_mask = packed_ids == self.config.image_token_index
        if int(image_mask.sum()) != image_features.shape[0]:
            raise ValueError(
                f"Image token count ({int(image_mask.sum())}) does not match "
                f"image feature count ({image_features.shape[0]})."
            )
        inputs_embeds[image_mask] = image_features.to(inputs_embeds.dtype)

    video_features = None
    if pixel_values_videos is not None:
        required = {
            "video_patch_positions": video_patch_positions,
            "video_frame_patch_counts": video_frame_patch_counts,
            "video_source_grid_hw": video_source_grid_hw,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f"Missing sparse video inputs: {', '.join(missing)}")
        video_features = self.get_sparse_vision_features(
            pixel_values_videos,
            video_patch_positions,
            video_frame_patch_counts,
            video_source_grid_hw,
        )
        video_mask = packed_ids == self.config.video_token_index
        if int(video_mask.sum()) != video_features.shape[0]:
            raise ValueError(
                f"Video token count ({int(video_mask.sum())}) does not match "
                f"video feature count ({video_features.shape[0]})."
            )
        inputs_embeds[video_mask] = video_features.to(inputs_embeds.dtype)

    audio_features_flat = None
    if input_features is not None:
        input_features = input_features.to(self.audio_tower_dtype)
        if audio_attention_mask is not None:
            usable_audio_rows = audio_attention_mask.sum(-1) >= self.config.downsample_factor
            input_features = input_features[usable_audio_rows]
            audio_attention_mask = audio_attention_mask[usable_audio_rows]
        audio_features, audio_output_lengths = _get_audio_features_rmpad(
            self, input_features, audio_attention_mask
        )
        if audio_features.dim() == 2:
            audio_features_flat = audio_features
        elif audio_output_lengths is not None:
            audio_features_flat = self._unpad_audio_features(audio_features, audio_output_lengths)
        else:
            audio_features_flat = audio_features.reshape(-1, audio_features.shape[-1])
        audio_mask = packed_ids == self.config.audio_token_index
        if int(audio_mask.sum()) != audio_features_flat.shape[0]:
            raise ValueError(
                f"Audio token count ({int(audio_mask.sum())}) does not match "
                f"audio feature count ({audio_features_flat.shape[0]})."
            )
        inputs_embeds[audio_mask] += audio_features_flat.to(inputs_embeds.dtype)

    labels_unpad = None
    if labels is not None:
        labels_unpad = labels.reshape(-1)[indices]
        if sp_size > 1:
            if pad_size > 0:
                labels_unpad = torch.nn.functional.pad(labels_unpad, (0, pad_size), value=-100)
            labels_unpad = slice_input_tensor(labels_unpad, dim=0, padding=False)

    outputs = self.language_model(
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        indices=indices,
        cu_seq_lens=cu_seq_lens,
    )
    hidden_states = outputs.last_hidden_state
    loss = None
    logits = None

    if labels_unpad is not None:
        shift_cu_seq_lens = cu_seq_lens
        if sp_size > 1:
            shift_cu_seq_lens = calculate_seq_len_per_rank(cu_seq_lens.tolist())
        shift_hidden_states = []
        shift_labels = []
        for start, end in zip(shift_cu_seq_lens[:-1], shift_cu_seq_lens[1:]):
            shift_hidden_states.append(hidden_states[start:end][:-1].contiguous())
            shift_labels.append(labels_unpad[start:end][1:].contiguous())
        shift_hidden_states = torch.cat(shift_hidden_states).reshape(
            -1, self.config.text_config.hidden_size
        )
        shift_labels = torch.cat(shift_labels).reshape(-1)

        reduction = "none" if sp_size > 1 else "mean"
        if _HAS_LIGER:
            loss = LigerFusedLinearCrossEntropyLoss(reduction=reduction)(
                self.lm_head.weight, shift_hidden_states, shift_labels
            )
        else:
            loss = nn.CrossEntropyLoss(reduction=reduction)(
                self.lm_head(shift_hidden_states), shift_labels
            )

        if sp_size > 1:
            loss, total_padding = pad_to_max_across_ranks(loss, dim=0)
            loss = gather_outputs_and_unpad(
                loss, gather_dim=0, unpad_dim=0, padding_size=total_padding
            )
            num_valid_tokens = (shift_labels != -100).sum().float()
            sp_group = get_ulysses_sequence_parallel_group()
            if sp_group is not None:
                dist.all_reduce(num_valid_tokens, op=dist.ReduceOp.SUM, group=sp_group)
            loss = loss.sum() / (num_valid_tokens + 1e-8)
    else:
        logits = self.lm_head(hidden_states)

    if not return_dict:
        output = (logits,)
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
