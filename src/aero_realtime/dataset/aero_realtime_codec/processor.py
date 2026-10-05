# coding=utf-8
"""Codec data processor: build Aero sequences from prepared sparse samples.

Consumes what Task 1 wrote (messages JSON, sparse patches, per-frame timing,
cached audio features) and produces the model inputs:

    input_ids, text_stream_ids, labels, position_ids[3,L],
    pixel_values_videos[N,2,3,16,16], video_patch_positions[N,3],
    video_frame_patch_counts[F], video_source_grid_hw[F,2],
    input_features, audio_attention_mask

Video/audio interleaving uses one-second windows:

    A[0,1), V[0,1), A[1,2), V[1,2), ...

Each video span contains the selected blocks from every source frame in its window.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from lmms_engine.datasets.processor import ProcessorConfig
from lmms_engine.datasets.processor.aero_realtime_processor import AeroRealtimeDataProcessor
from lmms_engine.mapping_func import register_processor
from lmms_engine.utils.data_utils import DataUtilities

from .sparse_mrope import build_sparse_mrope_position_ids


@register_processor("aero_realtime_codec")
class AeroRealtimeCodecDataProcessor(AeroRealtimeDataProcessor):
    """Aero Realtime processor for sparse codec video samples."""

    def __init__(self, config: ProcessorConfig) -> None:
        super().__init__(config)
        self.codec_patch_size = int((config.extra_kwargs or {}).get("codec_patch_size", 16))
        self.codec_block_size = int((config.extra_kwargs or {}).get("codec_block_size", 2))

    # ------------------------------------------------------------------
    # Sample entry point
    # ------------------------------------------------------------------
    def process_prepared(
        self,
        *,
        messages_json: str,
        realtime: bool,
        sparse_patches: torch.Tensor,
        sparse_positions: torch.Tensor,
        frame_pts: Sequence[float],
        frame_patch_counts: Sequence[int],
        frame_grid_hw: Sequence[Sequence[int]],
        frame_gop_ids: Sequence[int],
        audio_waveform,
        audio_sampling_rate: int,
        text_hz=None,
    ) -> Dict[str, Any]:
        """Build one processed sample from prepared sparse inputs.

        ``audio_waveform`` is the clip's mono waveform (numpy or tensor); the
        feature extractor and chunking run here, exactly as in
        AeroRealtimeDataProcessor.
        """
        audio_features, audio_attention_mask = self._encode_audio(
            audio_waveform, int(audio_sampling_rate)
        )
        messages = json.loads(messages_json)
        hf_messages = self._to_hf_messages(messages)
        realtime_segments = self._realtime_segments(messages) if realtime else []
        qa_pairs = []
        if not realtime:
            qa_pairs, video_messages = self._extract_qa_pairs(hf_messages)
            if any(self._is_video_message(message) for message in video_messages):
                hf_messages = video_messages
            else:
                qa_pairs = []
        elif any(self._is_video_message(message) for message in hf_messages):
            hf_messages = [
                message for message in hf_messages if message["role"] == "system"
            ] + [{
                "role": "user",
                "content": [
                    item
                    for message in hf_messages
                    for item in message["content"]
                    if item.get("type") == "video"
                ],
            }]

        unit = self.codec_block_size ** 2
        n_patches = int(sparse_patches.shape[0])
        if n_patches % unit != 0:
            raise ValueError(f"patch count {n_patches} not a multiple of block_size^2={unit}")
        if int(sparse_positions.shape[0]) != n_patches:
            raise ValueError(
                f"{n_patches} patches but {int(sparse_positions.shape[0])} positions"
            )
        if sum(int(c) for c in frame_patch_counts) != n_patches:
            raise ValueError("frame_patch_counts do not sum to the patch count")

        frame_ordinals = torch.repeat_interleave(
            torch.arange(len(frame_patch_counts), device=sparse_positions.device),
            torch.as_tensor(frame_patch_counts, device=sparse_positions.device),
        )
        if int(frame_ordinals.numel()) != n_patches:
            raise ValueError("dense frame ordinals do not match the patch count")
        sparse_positions = sparse_positions.clone()
        sparse_positions[:, 0] = frame_ordinals.to(sparse_positions.dtype)

        # Number of merged visual tokens contributed by each frame.
        frame_block_counts = [int(c) // unit for c in frame_patch_counts]

        # Original merged coordinates (h//2, w//2) of each selected block, in
        # merger order (one entry per 4 patches).
        merged = sparse_positions[:, 1:] // self.codec_block_size
        block_coords = [(int(h), int(w)) for h, w in merged.tolist()[::unit]]

        built = self._build_codec_sequence(
            hf_messages=hf_messages,
            frame_block_counts=frame_block_counts,
            frame_pts=list(frame_pts),
            audio_attention_mask=audio_attention_mask,
            realtime_segments=realtime_segments,
            qa_pairs=qa_pairs,
        )
        built["video_block_coords"] = block_coords

        tail_slots = sum(
            len(self.processor.tokenizer.encode(answer, add_special_tokens=False))
            for _, answer in qa_pairs
        ) if not getattr(self, "fixed_rate_text", False) else 0
        if tail_slots:
            chunk_mel = int(self.processor.audio_length_per_tok)
            chunk_enc = chunk_mel // 2
            audio_features = torch.cat(
                [audio_features, audio_features.new_zeros((tail_slots, audio_features.shape[-2], chunk_mel))]
            )
            audio_attention_mask = torch.cat(
                [audio_attention_mask, audio_attention_mask.new_ones((tail_slots, chunk_enc))]
            )

        if self.rt_pad_label_mask_ratio > 0.0:
            labels = built["labels"]
            rt_pad_mask = labels == self.rt_pad_id
            if rt_pad_mask.any() and not getattr(self, "fixed_rate_text", False):
                drop = torch.rand_like(labels, dtype=torch.float) < self.rt_pad_label_mask_ratio
                built["labels"] = labels.masked_fill(rt_pad_mask & drop, -100)

        position_ids = build_sparse_mrope_position_ids(
            input_ids=built["input_ids"],
            video_token_positions=built["video_token_positions"],
            video_block_coords=built["video_block_coords"],
            video_frame_block_counts=frame_block_counts,
            frame_grid_hw=frame_grid_hw,
            block_size=self.codec_block_size,
        )

        # Duplicate each patch along the Qwen3-VL temporal axis (size two) so
        # the patch embedding sees a [temporal, C, P, P] volume per patch.  The
        # two copies are the same source patch; adjacent frames are never paired.
        sparse_patches = sparse_patches.unsqueeze(1).expand(-1, 2, -1, -1, -1).contiguous()

        return {
            "input_ids": built["input_ids"].unsqueeze(0),
            "text_stream_ids": built["text_stream_ids"].unsqueeze(0),
            "labels": built["labels"].unsqueeze(0),
            "position_ids": position_ids.unsqueeze(1),  # [3, 1, L]
            "pixel_values_videos": sparse_patches,
            "video_patch_positions": sparse_positions.to(torch.long),
            "video_frame_patch_counts": torch.tensor(frame_patch_counts, dtype=torch.long),
            "video_source_grid_hw": torch.tensor(frame_grid_hw, dtype=torch.long),
            "input_features": audio_features,
            "audio_attention_mask": audio_attention_mask.to(torch.long),
        }

    def _encode_audio(self, waveform, sampling_rate: int):
        """Feature-extract a waveform and chunk it.

        Copied verbatim from ``AeroRealtimeDataProcessor.process`` (the
        ``if audios is not None`` block): call the feature extractor, then
        reshape into ``[B*N, F, chunk_mel]`` with an ``[B*N, chunk_enc]`` mask.
        """
        import numpy as np

        if isinstance(waveform, torch.Tensor):
            waveform = waveform.detach().to(torch.float32).cpu().numpy()
        audio_inputs = self.processor.feature_extractor(
            [waveform],
            sampling_rate=sampling_rate or self.sampling_rate,
            return_attention_mask=True,
            padding="longest",
            return_tensors="pt",
        )
        audio_inputs["audio_attention_mask"] = audio_inputs.pop("attention_mask")

        feats = torch.as_tensor(audio_inputs["input_features"])
        mel_mask = torch.as_tensor(audio_inputs["audio_attention_mask"])
        mel_mask = torch.nn.functional.pad(mel_mask, (0, feats.shape[-1] - mel_mask.shape[-1]), value=1)

        if self.processor.chunk_audio:
            chunk_mel = self.processor.audio_length_per_tok
            chunk_enc = chunk_mel // 2
            pad = (-feats.shape[-1]) % chunk_mel
            feats = torch.nn.functional.pad(feats, (0, pad))
            mel_mask = torch.nn.functional.pad(mel_mask, (0, pad))
            B, F, T_mel = feats.shape
            N = T_mel // chunk_mel
            feats = feats.view(B, F, N, chunk_mel).permute(0, 2, 1, 3).reshape(B * N, F, chunk_mel)
            chunk_valid = mel_mask.view(B, N, chunk_mel).all(-1)  # [B, N]
            enc_mask = chunk_valid.unsqueeze(-1).expand(B, N, chunk_enc).reshape(B * N, chunk_enc).long()
        else:
            T_enc = mel_mask.shape[-1] // 2
            enc_mask = mel_mask[:, : T_enc * 2].view(mel_mask.shape[0], T_enc, 2).all(-1).long()

        return feats, enc_mask

    # ------------------------------------------------------------------
    # Message conversion
    # ------------------------------------------------------------------
    @staticmethod
    def _to_hf_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert the stored message list into HF content-item form."""
        hf = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content")
            items = []
            if isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    ctype = item.get("type", "text")
                    if ctype == "video_url":
                        items.append({"type": "video", "video": item.get("video_url")})
                    elif ctype == "text" and item.get("text"):
                        items.append({"type": "text", "text": item["text"]})
            elif isinstance(content, str):
                items.append({"type": "text", "text": content})
            hf.append({"role": role, "content": items})
        return hf

    @staticmethod
    def _realtime_segments(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        segs = []
        for m in messages:
            if m.get("role") in ("user", "assistant") and m.get("time") is not None:
                text = ""
                content = m.get("content")
                if isinstance(content, list):
                    text = " ".join(
                        it.get("text", "") for it in content if isinstance(it, dict) and it.get("text")
                    )
                elif isinstance(content, str):
                    text = content
                if text:
                    segs.append({"role": m["role"], "time": float(m["time"]), "text": text})
        return segs

    # ------------------------------------------------------------------
    # Sequence construction
    # ------------------------------------------------------------------
    def _build_codec_sequence(
        self,
        *,
        hf_messages,
        frame_block_counts: List[int],
        frame_pts: List[float],
        audio_attention_mask: torch.Tensor,
        realtime_segments: List[Dict[str, Any]],
        qa_pairs: List[Tuple[str, str]],
    ) -> Dict[str, Any]:
        """Place each second of audio before that second's sparse video blocks."""
        tokenizer = self.processor.tokenizer
        video_token_id = self.video_token_id
        audio_token_id = self.audio_token_id
        vision_start_id = self.processor.vision_start_token_id
        vision_end_id = self.processor.vision_end_token_id
        audio_start_id = tokenizer.convert_tokens_to_ids(self.processor.audio_start_token)
        audio_end_id = tokenizer.convert_tokens_to_ids(self.processor.audio_end_token)
        rt_pad_id = self.rt_pad_id

        n_frames = len(frame_pts)
        if n_frames != len(frame_block_counts):
            raise ValueError("frame_pts and frame_block_counts length mismatch")

        # ---- 1. Text with a single <|video_pad|> anchor for the video turn ----
        input_ids: List[int] = []
        anchor_placed = False
        for message in hf_messages:
            rendered = DataUtilities.apply_chat_template(self.processor, [message], tokenize=False)
            encoded = tokenizer.encode(rendered, add_special_tokens=False)
            if self._is_video_message(message) and not anchor_placed:
                anchor_placed = True
            input_ids += encoded
        if not anchor_placed:
            raise ValueError("codec sample has no video message")
        anchor_pos = input_ids.index(video_token_id)
        if input_ids[anchor_pos - 1] != vision_start_id or input_ids[anchor_pos + 1] != vision_end_id:
            raise ValueError("video anchor has no vision envelope")
        head = input_ids[: anchor_pos - 1]
        tail = input_ids[anchor_pos + 2 :]

        # ---- 2. Audio slot timeline ----
        audio_mel_per_tok = int(self.processor.audio_length_per_tok)
        downsample_factor = int(getattr(self.processor, "downsample_factor", 4))
        valid_audio_per_chunk = audio_attention_mask.sum(-1) // downsample_factor
        total_audio_slots = int(valid_audio_per_chunk.sum().item())
        feature_extractor = self.processor.feature_extractor
        audio_token_seconds = (
            audio_mel_per_tok * feature_extractor.hop_length / feature_extractor.sampling_rate
        )
        audio_slot_times = [i * audio_token_seconds for i in range(total_audio_slots)]

        # ---- 3. Interleave one-second A and V windows ----
        expanded: List[int] = list(head)
        video_token_positions: List[int] = []
        video_block_coords: List[Tuple[int, int]] = []
        n_windows = max(
            int(frame_pts[-1]) + 1 if frame_pts else 0,
            int(audio_slot_times[-1]) + 1 if audio_slot_times else 0,
        )
        frame_cursor = 0
        audio_cursor = 0
        block_cursor = 0
        for second in range(n_windows):
            audio_end = audio_cursor
            while audio_end < total_audio_slots and audio_slot_times[audio_end] < second + 1:
                audio_end += 1
            if audio_end > audio_cursor:
                expanded.append(audio_start_id)
                expanded.extend([audio_token_id] * (audio_end - audio_cursor))
                expanded.append(audio_end_id)
                audio_cursor = audio_end

            first_frame = frame_cursor
            while frame_cursor < n_frames and frame_pts[frame_cursor] < second + 1:
                frame_cursor += 1
            window_blocks = sum(frame_block_counts[first_frame:frame_cursor])
            if window_blocks:
                expanded += tokenizer.encode(f"<{second:.1f} seconds>")
                expanded.append(vision_start_id)
                for _ in range(window_blocks):
                    video_token_positions.append(len(expanded))
                    video_block_coords.append((block_cursor, 0))
                    expanded.append(video_token_id)
                    block_cursor += 1
                expanded.append(vision_end_id)

        expanded += list(tail)
        input_ids_t = torch.tensor(expanded, dtype=torch.long)
        text_stream = input_ids_t.clone()
        labels = torch.full_like(input_ids_t, -100)

        # ---- 4. Realtime text stream and supervision on audio slots ----
        audio_positions = (input_ids_t == audio_token_id).nonzero(as_tuple=False).reshape(-1).tolist()
        for pos in audio_positions:
            text_stream[pos] = rt_pad_id
            labels[pos] = rt_pad_id

        if realtime_segments and audio_positions:
            n_slots = len(audio_positions)
            slot_times = [i * audio_token_seconds for i in range(n_slots)]
            occupied: set = set()
            for seg in sorted(realtime_segments, key=lambda x: float(x["time"])):
                start_idx = next((i for i, at in enumerate(slot_times) if at >= float(seg["time"])), None)
                if start_idx is None:
                    continue
                avail = [i for i in range(start_idx, n_slots) if i not in occupied]
                if len(avail) < 2:
                    continue
                text_tokens = tokenizer.encode(seg["text"], add_special_tokens=False)[: len(avail) - 1]
                first = audio_positions[avail[0]]
                text_stream[first] = rt_pad_id
                labels[first] = -100
                occupied.add(avail[0])
                for idx, tok in zip(avail[1:], text_tokens):
                    pos = audio_positions[idx]
                    text_stream[pos] = tok
                    labels[pos] = tok
                    occupied.add(idx)

        if qa_pairs:
            im_end_tokens = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
            tail_len = len(im_end_tokens)
            if tail_len == 0 or input_ids_t[-tail_len:].tolist() != im_end_tokens:
                raise ValueError("normal QA video turn has no closing im_end")
            input_ids = input_ids_t[:-tail_len].tolist()
            text_stream_ids = text_stream[:-tail_len].tolist()
            target = labels[:-tail_len].tolist()
            for question, answer in qa_pairs:
                answer_tokens = tokenizer.encode(answer, add_special_tokens=False)
                if not answer_tokens:
                    continue
                question_tokens = tokenizer.encode(question, add_special_tokens=False) if question else []
                input_ids += question_tokens + [audio_start_id] + [audio_token_id] * len(answer_tokens) + [audio_end_id]
                text_stream_ids += question_tokens + [audio_start_id] + answer_tokens + [audio_end_id]
                target += [-100] * (len(question_tokens) + 1) + answer_tokens + [-100]
            input_ids_t = torch.tensor(input_ids + im_end_tokens, dtype=torch.long)
            text_stream = torch.tensor(text_stream_ids + im_end_tokens, dtype=torch.long)
            labels = torch.tensor(target + [-100] * tail_len, dtype=torch.long)

        return {
            "input_ids": input_ids_t,
            "text_stream_ids": text_stream,
            "labels": labels,
            "video_token_positions": video_token_positions,
            "video_block_coords": video_block_coords,
        }

    @staticmethod
    def _is_video_message(message: Dict[str, Any]) -> bool:
        content = message.get("content")
        if isinstance(content, list):
            return any(isinstance(i, dict) and i.get("type") == "video" for i in content)
        return False
