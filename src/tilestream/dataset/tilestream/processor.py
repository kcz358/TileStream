# coding=utf-8
"""Build per-second video, optional audio, and text sequences from sparse samples."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from lmms_engine.datasets.processor import ProcessorConfig
from lmms_engine.datasets.processor.aero_realtime_processor import AeroRealtimeDataProcessor
from lmms_engine.mapping_func import register_processor
from lmms_engine.utils.data_utils import DataUtilities

from ...models.tilestream.configuration_tilestream import TileStreamConfig
from ...models.tilestream.processing_tilestream import TileStreamProcessor
from .sparse_mrope import build_sparse_mrope_position_ids


@register_processor("tilestream")
class TileStreamDataProcessor(AeroRealtimeDataProcessor):
    """TileStream processor for sparse codec video and per-second text."""

    fixed_rate_text = True
    text_hz_rates = (13, 25, 50)

    def __init__(self, config: ProcessorConfig) -> None:
        super().__init__(config)
        self.enable_audio = TileStreamConfig.from_pretrained(config.processor_name).enable_audio
        self.codec_patch_size = int((config.extra_kwargs or {}).get("codec_patch_size", 16))
        self.codec_block_size = int((config.extra_kwargs or {}).get("codec_block_size", 2))
        self.default_text_hz = (config.extra_kwargs or {}).get("default_text_hz", "auto")
        self._text_hz = self.default_text_hz

    def _build_processor(self):
        processor = TileStreamProcessor.from_pretrained(self.config.processor_name)
        options = self.config.extra_kwargs or {}
        for modality in ("video", "image"):
            component = getattr(processor, f"{modality}_processor", None)
            for bound in ("max", "min"):
                value = options.get(f"{modality}_{bound}_pixels")
                if value and component is not None:
                    setattr(component, f"{bound}_pixels", value)
        return processor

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
        audio_waveform=None,
        audio_sampling_rate: Optional[int] = None,
        video_duration: Optional[float] = None,
        text_hz=None,
    ) -> Dict[str, Any]:
        """Build one processed sample from sparse video and optional audio."""
        self._text_hz = text_hz if text_hz is not None else self.default_text_hz
        if self._text_hz != "auto":
            self._text_hz = int(self._text_hz)
            if self._text_hz not in self.text_hz_rates:
                raise ValueError("text_hz must be auto, 13, 25, or 50")

        audio_features = audio_attention_mask = None
        if self.enable_audio:
            if audio_waveform is None or audio_sampling_rate is None:
                raise ValueError("Audio waveform and sampling rate are required when enable_audio=True")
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
            video_duration=video_duration if not self.enable_audio else None,
        )
        built["video_block_coords"] = block_coords

        tail_slots = sum(
            len(self.processor.tokenizer.encode(answer, add_special_tokens=False))
            for _, answer in qa_pairs
        ) if not getattr(self, "fixed_rate_text", False) else 0
        if tail_slots and self.enable_audio:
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

        video_processor = self.processor.video_processor
        sparse_patches = video_processor.rescale_and_normalize(
            sparse_patches,
            do_rescale=video_processor.do_rescale,
            rescale_factor=video_processor.rescale_factor,
            do_normalize=video_processor.do_normalize,
            image_mean=video_processor.image_mean,
            image_std=video_processor.image_std,
        )
        # Conv3d patch embedding expects channel before the duplicated time axis.
        sparse_patches = sparse_patches.unsqueeze(2).expand(
            -1, -1, video_processor.temporal_patch_size, -1, -1
        ).contiguous()

        sample = {
            "input_ids": built["input_ids"].unsqueeze(0),
            "text_stream_ids": built["text_stream_ids"].unsqueeze(0),
            "labels": built["labels"].unsqueeze(0),
            "position_ids": position_ids.unsqueeze(1),  # [3, 1, L]
            "pixel_values_videos": sparse_patches,
            "video_patch_positions": sparse_positions.to(torch.long),
            "video_frame_patch_counts": torch.tensor(frame_patch_counts, dtype=torch.long),
            "video_source_grid_hw": torch.tensor(frame_grid_hw, dtype=torch.long),
        }
        if self.enable_audio:
            sample["input_features"] = audio_features
            sample["audio_attention_mask"] = audio_attention_mask.to(torch.long)
        return sample

    def _encode_audio(self, waveform, sampling_rate: int):
        """Feature-extract one-second waveform chunks.

        The waveform is split into one-second windows, feature-extracted and
        chunked, so a fixed text Hz occupies a predictable number of audio slots.
        """
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.detach().cpu().float().numpy()
        if sampling_rate != self.sampling_rate:
            raise ValueError("audio sampling rate does not match the processor")
        samples_per_second = sampling_rate
        count = max(1, math.ceil(len(waveform) / samples_per_second))
        chunks = []
        valid = []
        for second in range(count):
            chunk = waveform[second * samples_per_second:(second + 1) * samples_per_second]
            valid.append(len(chunk))
            if len(chunk) < samples_per_second:
                import numpy as np
                chunk = np.pad(chunk, (0, samples_per_second - len(chunk)))
            chunks.append(chunk)
        encoded = self.processor.feature_extractor(
            chunks, sampling_rate=sampling_rate, padding="longest",
            return_attention_mask=True, return_tensors="pt"
        )
        features = torch.as_tensor(encoded["input_features"])
        enc_lengths = [max(2, math.ceil(n / sampling_rate * 50)) for n in valid]
        enc_lengths = [length - length % 2 for length in enc_lengths]
        mask = torch.arange(features.shape[-1] // 2)[None, :] < torch.tensor(enc_lengths)[:, None]
        return features, mask.long()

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
        audio_attention_mask: Optional[torch.Tensor],
        realtime_segments: List[Dict[str, Any]],
        qa_pairs: List[Tuple[str, str]],
        video_duration: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build one-second video, optional audio, and text windows."""
        tok = self.processor.tokenizer
        ids: List[int] = []
        labels: List[int] = []
        video_positions: List[int] = []
        video_coords: List[Tuple[int, int]] = []
        audio_id = self.audio_token_id
        video_id = self.video_token_id
        pad_id = self.rt_pad_id
        fill_id = tok.convert_tokens_to_ids("<|rt_fill|>")
        rates = self.text_hz_rates if self._text_hz == "auto" else (self._text_hz,)
        rate_ids = {hz: tok.convert_tokens_to_ids(f"<|rt_{hz}hz|>") for hz in rates}
        eos_id = tok.eos_token_id
        audio_lengths = (audio_attention_mask.sum(-1) // 2).tolist() if audio_attention_mask is not None else []
        n_audio = len(audio_lengths)
        n_windows = max(n_audio, math.floor(max(frame_pts, default=0)) + 1 if frame_pts else 0)
        if video_duration is not None:
            n_windows = max(n_windows, math.ceil(video_duration))
        if len(frame_pts) != len(frame_block_counts):
            raise ValueError("frame_pts and frame_block_counts length mismatch")
        for special_id in (fill_id, eos_id, *rate_ids.values()):
            if special_id is None or special_id == tok.unk_token_id:
                raise ValueError("stream tokenizer is missing realtime special tokens")
        streams: List[Dict[str, Any]] = []
        if realtime_segments:
            streams = realtime_segments
        else:
            for question, answer in qa_pairs:
                if question:
                    streams.append({"role": "user", "time": 0, "text": question})
                streams.append({"role": "assistant", "time": max(0, n_windows - 1), "text": answer})
        scheduled: Dict[int, List[List[int]]] = {}
        pending: List[List[Any]] = []
        for seg in sorted(streams, key=lambda s: s["time"]):
            second = max(0, int(seg["time"]))
            tokens = tok.encode(seg["text"], add_special_tokens=False)
            if seg["role"] == "user":
                scheduled.setdefault(second, []).append(tokens)
            else:
                pending.append([second, tokens])
        frame_cursor = 0
        block_cursor = 0
        second = 0
        while second < n_windows or pending or any(t >= second for t in scheduled):
            first = frame_cursor
            while frame_cursor < len(frame_pts) and frame_pts[frame_cursor] < second + 1:
                frame_cursor += 1
            blocks = sum(frame_block_counts[first:frame_cursor])
            if blocks:
                ids.append(tok.convert_tokens_to_ids("<|vision_start|>"))
                labels.append(-100)
                for _ in range(blocks):
                    video_positions.append(len(ids))
                    video_coords.append((block_cursor, 0))
                    ids.append(video_id)
                    labels.append(-100)
                    block_cursor += 1
                ids.append(tok.convert_tokens_to_ids("<|vision_end|>"))
                labels.append(-100)
            if second < n_audio:
                count = int(audio_lengths[second])
                ids.extend([tok.convert_tokens_to_ids("<|audio_start|>")] +
                           [audio_id] * count + [tok.convert_tokens_to_ids("<|audio_end|>")])
                labels.extend([-100] * (count + 2))
            for user_tokens in scheduled.get(second, []):
                ids.extend(user_tokens)
                labels.extend([-100] * len(user_tokens))
            active = next((entry for entry in pending if entry[0] <= second), None)
            if active is None:
                ids.append(pad_id)
                labels.append(pad_id)
            else:
                text_hz = next((hz for hz in rates if len(active[1]) <= hz), rates[-1])
                content = active[1][:text_hz]
                del active[1][:text_hz]
                chunk = [rate_ids[text_hz]] + content + [fill_id] * (text_hz - len(content)) + [eos_id]
                ids.extend(chunk)
                labels.extend(chunk)
                if not active[1]:
                    pending.remove(active)
            second += 1
        input_ids = torch.tensor(ids, dtype=torch.long)
        return {
            "input_ids": input_ids,
            "text_stream_ids": input_ids.clone(),
            "labels": torch.tensor(labels, dtype=torch.long),
            "video_token_positions": video_positions,
            "video_block_coords": video_coords,
        }

    @staticmethod
    def _is_video_message(message: Dict[str, Any]) -> bool:
        content = message.get("content")
        if isinstance(content, list):
            return any(isinstance(i, dict) and i.get("type") == "video" for i in content)
        return False
