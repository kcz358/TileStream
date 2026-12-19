# coding=utf-8
"""Causal streaming audio extensions for AeroRealtime and TileStream.

Subclasses LMMs-Engine's ``AeroRealtimeConfig`` and ``AeroRealtimeDataProcessor``
so unchunked causal-window audio training and vLLM ``audio_causal_window``
serialization live inside TileStream without modifying upstream LMMs-Engine.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lmms_engine.datasets.processor.aero_realtime_processor import (
    AeroRealtimeDataProcessor,
)
from lmms_engine.datasets.processor.config import ProcessorConfig
from lmms_engine.models.aero_realtime import aero_realtime_audio_ops
from lmms_engine.models.aero_realtime import modeling_aero_realtime
from lmms_engine.models.aero_realtime.configuration_aero_realtime import (
    AeroRealtimeConfig,
)
from lmms_engine.parallel.sequence_parallel.ulysses import (
    get_ulysses_sequence_parallel_world_size,
    slice_input_tensor,
)

_PATCHES_APPLIED = False


class CausalAeroRealtimeConfig(AeroRealtimeConfig):
    """AeroRealtimeConfig extended with ``audio_causal_window``.

    ``audio_causal_window`` enables streaming causal audio attention in vLLM
    when positive, measured in post-conv2 frames (50 frames/s for 10 ms mel
    hops). Keeps ``model_type = "aero_realtime"`` so checkpoints round-trip
    through Hugging Face ``AutoConfig`` and vLLM unchanged.
    """

    model_type = "aero_realtime"

    def __init__(self, *args, audio_causal_window: int = 0, **kwargs):
        if type(audio_causal_window) is not int or audio_causal_window < 0:
            raise ValueError("audio_causal_window must be a nonnegative integer")
        self.audio_causal_window = audio_causal_window
        super().__init__(*args, **kwargs)

    def to_dict(self):
        out = super().to_dict()
        if type(self) is CausalAeroRealtimeConfig and out.get("architectures") == [
            "CausalAeroRealtimeForConditionalGeneration"
        ]:
            out["architectures"] = ["AeroRealtimeForConditionalGeneration"]
        return out


class CausalAeroRealtimeForConditionalGeneration(
    modeling_aero_realtime.AeroRealtimeForConditionalGeneration
):
    """Subclass binding ``CausalAeroRealtimeConfig`` for HF AutoModel registration."""

    config_class = CausalAeroRealtimeConfig


class CausalAeroRealtimeDataProcessor(AeroRealtimeDataProcessor):
    """AeroRealtimeDataProcessor with training-only unchunked causal audio mode.

    When ``extra_kwargs["chunk_audio"]`` is ``False``, audio is kept as a
    continuous ``[B, F, T_mel]`` sequence rather than split into per-token
    ``[B*N, F, 8]`` chunks, while leaving ``processor.chunk_audio`` intact so
    ``save_pretrained`` emits vLLM-compatible ``processor_config.json``.
    Normal-QA tail silence tokens are appended continuously onto the last audio
    track aligned to exact ``audio_length_per_tok`` boundaries.
    """

    def __init__(self, config: ProcessorConfig) -> None:
        super().__init__(config)
        chunk_audio_override = (config.extra_kwargs or {}).get("chunk_audio", None)
        self.chunk_audio_override = None if chunk_audio_override is None else bool(chunk_audio_override)

    def process(
        self,
        images=None,
        hf_messages=None,
        audios=None,
        sampling_rate=None,
        videos=None,
        realtime_segments=None,
        system_message: str = "You are a helpful assistant",
        add_system_prompt=True,
        **kwargs,
    ):
        use_chunk_audio = (
            self.chunk_audio_override if self.chunk_audio_override is not None else self.processor.chunk_audio
        )
        if use_chunk_audio or audios is None:
            return super().process(
                images=images,
                hf_messages=hf_messages,
                audios=audios,
                sampling_rate=sampling_rate,
                videos=videos,
                realtime_segments=realtime_segments,
                system_message=system_message,
                add_system_prompt=add_system_prompt,
                **kwargs,
            )

        total_tail = 0
        if realtime_segments is None and videos is not None and hf_messages is not None:
            qa_pairs, _ = self._extract_qa_pairs(hf_messages)
            for _, a_text in qa_pairs:
                total_tail += len(self.tokenizer.encode(a_text, add_special_tokens=False))

        orig_chunk_audio = self.processor.chunk_audio
        self.processor.chunk_audio = False
        try:
            inputs = super().process(
                images=images,
                hf_messages=hf_messages,
                audios=audios,
                sampling_rate=sampling_rate,
                videos=videos,
                realtime_segments=realtime_segments,
                system_message=system_message,
                add_system_prompt=add_system_prompt,
                **kwargs,
            )
        finally:
            self.processor.chunk_audio = orig_chunk_audio

        feats = inputs["input_features"]
        enc_mask = inputs["audio_attention_mask"]
        chunk_mel = int(self.processor.audio_length_per_tok)
        chunk_enc = chunk_mel // 2
        B, F_dim, T_mel = feats.shape

        if total_tail > 0:
            tail_mel = total_tail * chunk_mel
            usable_encs = (enc_mask.sum(-1).to(torch.long) // chunk_enc) * chunk_enc
            usable_mels = usable_encs * 2
            row_feats = []
            row_valid_encs = []
            for b in range(B):
                u_mel = int(usable_mels[b].item())
                if b == B - 1:
                    row = torch.cat([feats[b, :, :u_mel], feats.new_zeros((F_dim, tail_mel))], dim=-1)
                    row_valid_encs.append((u_mel + tail_mel) // 2)
                else:
                    row = feats[b, :, :u_mel]
                    row_valid_encs.append(u_mel // 2)
                row_feats.append(row)
            max_mel = max(max(r.shape[-1] for r in row_feats), chunk_mel)
            max_enc = max_mel // 2
            padded_feats = feats.new_zeros((B, F_dim, max_mel))
            new_enc_mask = enc_mask.new_zeros((B, max_enc), dtype=torch.long)
            for b, (row, valid_enc) in enumerate(zip(row_feats, row_valid_encs)):
                if row.shape[-1] > 0:
                    padded_feats[b, :, : row.shape[-1]] = row
                if valid_enc > 0:
                    new_enc_mask[b, :valid_enc] = 1
            inputs["input_features"] = padded_feats
            inputs["audio_attention_mask"] = new_enc_mask
        elif T_mel < 2:
            inputs["input_features"] = F.pad(feats, (0, chunk_mel - T_mel))
            inputs["audio_attention_mask"] = enc_mask.new_zeros((B, chunk_enc), dtype=torch.long)
        else:
            T_enc = enc_mask.shape[-1]
            # Keep T_mel strictly equal to 2 * T_enc so conv2 output length
            # always matches enc_mask across variable-length collated batches.
            inputs["input_features"] = feats[:, :, : T_enc * 2]

        return inputs


def _causal_safe_aero_audio_fa_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout,
    scaling,
    window_left,
    window_right,
    **kwargs,
):
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import pad_input, unpad_input

    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)
    bsz, q_len, _, _ = q.shape

    causal = bool(getattr(module.config, "is_causal", False))
    window = (window_left, window_right)

    if attention_mask is None or attention_mask.dim() != 2:
        attn_output = flash_attn_func(
            q,
            k,
            v,
            dropout_p=dropout if module.training else 0.0,
            softmax_scale=scaling,
            causal=causal,
            window_size=window,
        )
    else:
        q_unpad, indices_q, cu_q, max_q, *_ = unpad_input(q, attention_mask)
        k_unpad, _, cu_k, max_k, *_ = unpad_input(k, attention_mask)
        v_unpad, _, _, _, *_ = unpad_input(v, attention_mask)
        out_unpad = flash_attn_varlen_func(
            q_unpad,
            k_unpad,
            v_unpad,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            dropout_p=dropout if module.training else 0.0,
            softmax_scale=scaling,
            causal=causal,
            window_size=window,
        )
        attn_output = pad_input(out_unpad, indices_q, bsz, q_len)
    return attn_output, None


def _causal_safe_encoder_forward(
    self,
    input_features=None,
    position_ids=None,
    past_key_values=None,
    padding_cache=None,
    inputs_embeds=None,
    use_cache=None,
    use_padding_cache=None,
    attention_mask=None,
    **kwargs,
):
    from transformers.cache_utils import DynamicCache

    from lmms_engine.parallel.sequence_parallel.ulysses import gather_outputs_and_unpad

    if (input_features is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_features or inputs_embeds")

    if use_padding_cache and padding_cache is None:
        padding_cache = modeling_aero_realtime.AeroRealtimeAudioConv1dPaddingCache()

    if inputs_embeds is None:
        inputs_embeds = self.embedder(input_features, padding_cache)

    if use_cache and past_key_values is None:
        past_key_values = DynamicCache(config=self.config)

    if position_ids is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
        position_ids = position_ids.unsqueeze(0)

    hidden_states = inputs_embeds
    if attention_mask is None:
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device)
    indices, cu_seq_lens, max_seqlen = aero_realtime_audio_ops._get_unpad_data(attention_mask)
    hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])[indices]
    position_ids = position_ids.expand(inputs_embeds.shape[0], -1).reshape(-1)[indices].unsqueeze(0)
    sp_size = get_ulysses_sequence_parallel_world_size()
    pad_size = 0
    if sp_size > 1:
        hidden_states, position_ids, pad_size = aero_realtime_audio_ops._pad_hidden_states(
            hidden_states, position_ids, sp_size
        )
        hidden_states = slice_input_tensor(hidden_states, dim=0, padding=False)
        position_ids = slice_input_tensor(position_ids, dim=-1, padding=False)
        if pad_size > 0:
            cu_seq_lens = torch.cat([cu_seq_lens, cu_seq_lens.new_tensor([cu_seq_lens[-1].item() + pad_size])])
            max_seqlen = max(max_seqlen, pad_size)
    causal_mask = {
        "cu_seq_lens": cu_seq_lens,
        "max_seqlen": max_seqlen,
    }
    position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

    for encoder_layer in self.layers:
        hidden_states = encoder_layer(
            hidden_states,
            attention_mask=causal_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )

    hidden_states = self.norm(hidden_states)
    if sp_size > 1:
        hidden_states = gather_outputs_and_unpad(hidden_states, gather_dim=0, unpad_dim=0, padding_size=pad_size)

    return modeling_aero_realtime.AeroRealtimeAudioEncoderOutput(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values,
        padding_cache=padding_cache,
    )


def apply_causal_audio_patches() -> None:
    """Apply runtime fixes for causal audio attention without editing LMMs-Engine."""
    global _PATCHES_APPLIED
    if _PATCHES_APPLIED:
        return
    modeling_aero_realtime._aero_audio_fa_forward = _causal_safe_aero_audio_fa_forward
    modeling_aero_realtime.AERO_AUDIO_ATTENTION_FORWARDS["flash_attention_2"] = _causal_safe_aero_audio_fa_forward
    aero_realtime_audio_ops.encoder_forward = _causal_safe_encoder_forward
    aero_realtime_audio_ops.aero_realtime_encoder_forward = _causal_safe_encoder_forward
    _PATCHES_APPLIED = True
