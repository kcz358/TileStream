from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch


class Qwen3TTSStreamBridge:
    """Drive a persistent Qwen3-TTS text-token stream.

    With ``emit_every_frames == 1`` the session decodes and returns a PCM chunk
    for every single codec frame (~80ms of audio), i.e. partial text produces
    partial audio instead of batching several frames before emitting.
    """

    def __init__(
        self,
        tts_model,
        language: str,
        speaker: str,
        emit_every_frames: int = 1,
        decode_window_frames: int = 80,
    ) -> None:
        self.tts_model = tts_model
        self.language = language
        self.speaker = speaker
        self.emit_every_frames = emit_every_frames
        self.decode_window_frames = decode_window_frames
        self.session = None

    def _new_session(self) -> None:
        self.session = self.tts_model.model.create_text_token_stream(
            language=self.language,
            speaker=self.speaker,
            emit_every_frames=self.emit_every_frames,
            decode_window_frames=self.decode_window_frames,
            use_optimized_decode=True,
        )

    def _qwen_ids(self, text: str) -> list[int]:
        if not text:
            return []
        return self.tts_model.processor.tokenizer.encode(text, add_special_tokens=False)

    def _feed_token_id(self, qwen_token_id: int) -> list[tuple[np.ndarray, int]]:
        chunks: list[tuple[np.ndarray, int]] = []
        if self.session is None:
            self._new_session()
            self.session.start(qwen_token_id)
        else:
            result = self.session.step(qwen_token_id)
            if result is not None:
                chunks.append(result)
        return chunks

    def push_token_ids(self, token_ids: Sequence[int]) -> list[tuple[np.ndarray, int]]:
        """Advance the stream by already-tokenized Qwen text token IDs."""
        chunks: list[tuple[np.ndarray, int]] = []
        for qwen_token_id in token_ids:
            chunks.extend(self._feed_token_id(int(qwen_token_id)))
        return chunks

    def push_text(self, text: str) -> list[tuple[np.ndarray, int]]:
        return self.push_token_ids(self._qwen_ids(text))

    def push_texts(self, texts: Iterable[str]) -> list[tuple[np.ndarray, int]]:
        chunks = []
        for text in texts:
            chunks.extend(self.push_text(text))
        return chunks

    def finish_request(self) -> list[tuple[np.ndarray, int]]:
        if self.session is None:
            return []
        chunks = []
        while not self.session.codec_finished:
            result = self.session.step(text_finished=not self.session.text_finished)
            if result is not None:
                chunks.append(result)
        result = self.session.flush()
        if result is not None:
            chunks.append(result)
        self.session = None
        return chunks


def load_qwen_tts(model_path: str, device: str):
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.enable_streaming_optimizations(
        decode_window_frames=80,
        use_compile=True,
        use_cuda_graphs=True,
        compile_mode="reduce-overhead",
        use_fast_codebook=False,
        compile_codebook_predictor=True,
    )
    return model
