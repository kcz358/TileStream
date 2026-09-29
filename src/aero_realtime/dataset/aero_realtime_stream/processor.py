import math

import torch

from lmms_engine.mapping_func import register_processor

from ..aero_realtime_codec.processor import AeroRealtimeCodecDataProcessor


@register_processor("aero_realtime_stream")
class AeroRealtimeStreamDataProcessor(AeroRealtimeCodecDataProcessor):
    fixed_rate_text = True

    def __init__(self, config):
        super().__init__(config)
        self.default_text_hz = int((config.extra_kwargs or {}).get("default_text_hz", 13))
        self._text_hz = self.default_text_hz

    def process_prepared(self, *, text_hz=None, **kwargs):
        self._text_hz = int(text_hz or self.default_text_hz)
        if self._text_hz not in (13, 25):
            raise ValueError("text_hz must be 13 or 25")
        return super().process_prepared(**kwargs)

    def _encode_audio(self, waveform, sampling_rate):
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

    def _build_codec_sequence(self, *, hf_messages, frame_block_counts, frame_pts,
                              audio_attention_mask, realtime_segments, qa_pairs):
        tok = self.tokenizer
        ids = []
        labels = []
        video_positions = []
        video_coords = []
        audio_id = self.audio_token_id
        video_id = self.video_token_id
        pad_id = self.rt_pad_id
        fill_id = tok.convert_tokens_to_ids("<|rt_fill|>")
        rate_id = tok.convert_tokens_to_ids(f"<|rt_{self._text_hz}hz|>")
        eos_id = tok.eos_token_id
        audio_lengths = (audio_attention_mask.sum(-1) // 2).tolist()
        n_audio = len(audio_lengths)
        n_windows = max(n_audio, math.floor(max(frame_pts, default=0)) + 1 if frame_pts else 0)
        if len(frame_pts) != len(frame_block_counts):
            raise ValueError("frame_pts and frame_block_counts length mismatch")
        for special_id in (fill_id, rate_id, eos_id):
            if special_id is None or special_id == tok.unk_token_id:
                raise ValueError("stream tokenizer is missing realtime special tokens")
        streams = []
        if realtime_segments:
            streams = realtime_segments
        else:
            for question, answer in qa_pairs:
                if question:
                    streams.append({"role": "user", "time": 0, "text": question})
                streams.append({"role": "assistant", "time": max(0, n_windows - 1), "text": answer})
        scheduled = {}
        pending = []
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
                content = active[1][:self._text_hz]
                del active[1][:self._text_hz]
                chunk = [rate_id] + content + [fill_id] * (self._text_hz - len(content)) + [eos_id]
                ids.extend(chunk)
                labels.extend(chunk)
                if not active[1]:
                    pending.remove(active)
            second += 1
        input_ids = torch.tensor(ids, dtype=torch.long)
        return {"input_ids": input_ids, "text_stream_ids": input_ids.clone(),
                "labels": torch.tensor(labels, dtype=torch.long),
                "video_token_positions": video_positions, "video_block_coords": video_coords}
