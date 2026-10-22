#!/usr/bin/env python3
# coding=utf-8
"""Interactive visualizer for Aero Realtime training parquet.

Serves a web page that loads a parquet, shows the formatted messages of a row
by default, and on demand runs the real stream/codec processor to render:

* codec-sampled frames of the clip (patch locations highlighted),
* the clip audio waveform,
* the resulting ``input_ids`` / ``labels`` with supervision colouring.

Run:
    python visualization/server.py --port 8000

Zero third-party web dependencies (stdlib ``http.server``).
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import subprocess
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import yaml

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for _p in (
    _REPO_ROOT,
    os.path.join(_REPO_ROOT, "src"),
    os.path.join(_REPO_ROOT, "scripts", "data"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_STREAM_CKPT = "/sn-post/kckczhang/checkpoints/aero-realtime-stream-qwen3-vl-8B-init"
DEFAULT_DATA_ROOT = "/sn-post/kckczhang/data/LLaVA-Video-178K"
with open(os.path.join(_REPO_ROOT, "scripts", "train", "stream_fp8.yaml")) as _config_file:
    DEFAULT_CODEC_CONFIG = yaml.safe_load(_config_file)["dataset_config"]["extra_kwargs"]["codec"]

_TABLE_CACHE: dict = {}
_PROC_CACHE: dict = {}
_SPARSE_CACHE: dict = {}
_FRAME_CACHE: dict = {}
_LOCK = threading.Lock()


# --- data loading ----------------------------------------------------------


def _load_table(path: str):
    import pyarrow.parquet as pq

    path = os.path.abspath(path)
    with _LOCK:
        table = _TABLE_CACHE.get(path)
        if table is None:
            table = pq.read_table(path)
            _TABLE_CACHE[path] = table
        return table


def _row_ids(path: str, limit: int = 5000) -> dict:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    cols = [c for c in ("id", "realtime", "duration", "track") if c in names]
    table = pf.read(columns=cols)
    total = table.num_rows
    rows = []
    for i in range(min(total, limit)):
        rows.append(
            {
                "index": i,
                "id": str(table.column("id")[i].as_py()),
                "realtime": bool(table.column("realtime")[i].as_py()) if "realtime" in cols else None,
                "duration": table.column("duration")[i].as_py() if "duration" in cols else None,
                "track": str(table.column("track")[i].as_py() or "") if "track" in cols else "",
            }
        )
    return {"total": total, "rows": rows}


def _row(path: str, index: int) -> dict:
    table = _load_table(path)
    if index < 0 or index >= table.num_rows:
        raise IndexError(f"row {index} out of range (0..{table.num_rows - 1})")
    return {name: table.column(name)[index].as_py() for name in table.schema.names}


def _parse_messages(raw) -> list:
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, list):
        return raw
    return []


def _video_url(messages: list):
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "video_url":
                value = item.get("video_url")
                return value.get("url") if isinstance(value, dict) else value
    return None


def _formatted_messages(messages: list) -> list:
    out = []
    for message in messages:
        content = message.get("content")
        text_parts, video = [], None
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "video_url":
                    value = item.get("video_url")
                    video = value.get("url") if isinstance(value, dict) else value
                elif item.get("text"):
                    text_parts.append(item["text"])
        out.append(
            {
                "role": message.get("role"),
                "time": message.get("time"),
                "text": "\n".join(text_parts),
                "video_url": video,
            }
        )
    return out


# --- processor / sample building ------------------------------------------


def _parse_codec_config(value) -> dict:
    if value is None or value == {} or (isinstance(value, str) and not value.strip()):
        import copy

        return copy.deepcopy(DEFAULT_CODEC_CONFIG)
    if isinstance(value, str):
        try:
            value = yaml.safe_load(value)
        except yaml.YAMLError as error:
            raise ValueError(f"invalid codec_config YAML: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("codec_config must be a YAML mapping")
    for key in ("dataset_config", "extra_kwargs", "eval_config", "backend"):
        if key in value:
            value = value[key]
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a YAML mapping")
    if "codec" in value:
        value = value["codec"]
        if not isinstance(value, dict):
            raise ValueError("codec must be a YAML mapping")
    return value


def _get_processor(model_type: str, processor_name: str, codec_config: dict):
    patch_size = int(codec_config.get("patch_size", 16))
    block_size = int(codec_config.get("block_size", 2))
    key = (model_type, processor_name, patch_size, block_size)
    with _LOCK:
        proc = _PROC_CACHE.get(key)
        if proc is not None:
            return proc
        extra = {"rt_pad_label_mask_ratio": 0.0, "codec_patch_size": patch_size,
                 "codec_block_size": block_size,
                 "default_text_hz": "auto"}
        from lmms_engine.datasets.processor.config import ProcessorConfig
        from lmms_engine.mapping_func import DATAPROCESSOR_MAPPING

        from aero_realtime.integration import register_dataset_and_processor

        register_dataset_and_processor()
        processor_type = {"stream": "aero_realtime_stream"}.get(model_type, model_type)
        config = ProcessorConfig(
            processor_name=processor_name,
            processor_type=processor_type,
            extra_kwargs=extra,
        )
        proc = DATAPROCESSOR_MAPPING[processor_type](config)
        proc.build()
        _PROC_CACHE[key] = proc
        return proc


def _get_sparse(video_path: str, duration, codec_config: dict, *, start=0.0, end=None):
    config_key = json.dumps(codec_config, sort_keys=True, separators=(",", ":"))
    key = (os.path.abspath(video_path), round(float(duration or 0.0), 3), config_key, start, end)
    with _LOCK:
        cached = _SPARSE_CACHE.get(key)
    if cached is not None:
        return cached

    from aero_realtime.dataset.aero_realtime_stream.iterable import (
        AeroRealtimeStreamIterableDataset,
        preprocess_video,
    )

    actual_duration = float(
        AeroRealtimeStreamIterableDataset._probe_video_duration(video_path) or duration or 0.0
    )
    sparse = preprocess_video(video_path, codec_config, actual_duration, start=start, end=end)
    clip_end = min(actual_duration, end) if end is not None else actual_duration
    result = (sparse, max(0.0, clip_end - start))
    with _LOCK:
        _SPARSE_CACHE[key] = result
    return result


def _build_sample(
    row: dict,
    data_folder: str,
    model_type: str,
    processor_name: str,
    codec_config: dict,
):
    from aero_realtime.dataset.aero_realtime_stream.iterable import (
        _is_realtime,
        _messages,
        _video_request,
    )
    from lmms_engine.datasets.iterable.aero_realtime_iterable_dataset import AeroRealtimeIterableDataset

    messages, messages_json = _messages(row)
    url, clip_start, clip_end = _video_request(messages, row.get("duration"))
    abs_url = url if os.path.isabs(url) else os.path.join(data_folder, url)
    if not os.path.exists(abs_url):
        raise FileNotFoundError(f"video not found: {abs_url}")
    sparse, clip_duration = _get_sparse(
        abs_url, row.get("duration"), codec_config, start=clip_start, end=clip_end
    )
    proc = _get_processor(model_type, processor_name, codec_config)
    audio_source = SimpleNamespace(_probe_video_duration=AeroRealtimeIterableDataset._probe_video_duration)
    waveform = AeroRealtimeIterableDataset._extract_audio_from_video(
        audio_source, abs_url, target_sr=16000, offset=clip_start, duration=clip_duration
    )
    if row.get("user_audio"):
        waveform = AeroRealtimeIterableDataset._mix_user_audio_onto_track(
            base=waveform, user_audio_entries=row["user_audio"], target_sr=16000, data_folder=data_folder
        )
    sample = proc.process_prepared(
        messages_json=messages_json,
        realtime=bool(row["realtime"]) if row.get("realtime") is not None else _is_realtime(messages),
        sparse_patches=sparse.patches,
        sparse_positions=sparse.patch_positions,
        frame_pts=sparse.frame_pts,
        frame_patch_counts=sparse.frame_patch_counts,
        frame_grid_hw=sparse.frame_grid_hw,
        frame_gop_ids=sparse.frame_gop_ids,
        audio_waveform=waveform,
        audio_sampling_rate=16000,
        video_duration=clip_duration,
    )
    return proc, sparse, waveform, sample, abs_url


def _tokens_payload(proc, sample) -> dict:
    import numpy as np

    input_ids = sample["input_ids"].reshape(-1).tolist()
    labels = sample["labels"].reshape(-1).tolist()
    text_stream = sample.get("text_stream_ids")
    text_stream = text_stream.reshape(-1).tolist() if text_stream is not None else input_ids

    tokenizer = proc.tokenizer
    video_id = int(proc.video_token_id)
    audio_id = int(proc.audio_token_id)
    rt_pad_id = int(proc.rt_pad_id)
    in_tokens = tokenizer.convert_ids_to_tokens(input_ids)
    lab_tokens = tokenizer.convert_ids_to_tokens([l if l != -100 else 0 for l in labels])

    tokens = []
    for pos, (iid, lab) in enumerate(zip(input_ids, labels)):
        if iid == video_id:
            kind = "video"
        elif iid == audio_id:
            kind = "audio"
        elif iid == rt_pad_id:
            kind = "pad"
        elif lab != -100:
            kind = "supervised"
        else:
            kind = "text"
        tokens.append(
            {
                "pos": pos,
                "id": iid,
                "token": in_tokens[pos],
                "label": lab,
                "label_token": lab_tokens[pos] if lab != -100 else "",
                "kind": kind,
                "stream": text_stream[pos] if pos < len(text_stream) else None,
            }
        )
    supervised = int(sum(1 for l in labels if l != -100))
    n_video = int(sum(1 for i in input_ids if i == video_id))
    n_audio = int(sum(1 for i in input_ids if i == audio_id))
    n_pad = int(sum(1 for i in input_ids if i == rt_pad_id))
    runs = _compress_runs(tokens)
    return {
        "tokens": tokens,
        "runs": runs,
        "stats": {
            "length": len(input_ids),
            "supervised": supervised,
            "video_tokens": n_video,
            "audio_tokens": n_audio,
            "pad_tokens": n_pad,
        },
        "decoded_input": tokenizer.decode([i for i in input_ids if i not in (video_id, audio_id)][:1500]),
        "decoded_labels": tokenizer.decode([l for l in labels if l != -100][:1500]),
    }


def _compress_runs(tokens: list) -> list:
    """Collapse consecutive identical placeholder tokens into one run.

    Supervision wins over the input kind: in the codec layout the answer text is
    carried by ``audio_pad`` slots whose ``label`` is the target token, so those
    must read as supervised, not as audio. Only runs with the same kind, id and
    label collapse. A run renders as ``<tok> *N``.
    """
    def kind_of(token):
        if token["label"] != -100:
            return "supervised"
        return token["kind"]

    runs = []
    i = 0
    n = len(tokens)
    while i < n:
        token = tokens[i]
        kind = kind_of(token)
        j = i + 1
        while (
            j < n
            and kind_of(tokens[j]) == kind
            and tokens[j]["id"] == token["id"]
            and tokens[j]["label"] == token["label"]
        ):
            j += 1
        runs.append(
            {
                "kind": kind,
                "token": token["token"],
                "id": token["id"],
                "label": token["label"],
                "label_token": token["label_token"],
                "count": j - i,
                "pos": token["pos"],
            }
        )
        i = j
    return runs


def _seconds_payload(proc, sample, sparse) -> list:
    tokenizer = proc.tokenizer
    input_ids = sample["input_ids"].reshape(-1).tolist()
    labels = sample["labels"].reshape(-1).tolist()
    rate_ids = {
        tokenizer.convert_tokens_to_ids(f"<|rt_{hz}hz|>"): hz for hz in proc.text_hz_rates
    }
    fill_id = tokenizer.convert_tokens_to_ids("<|rt_fill|>")
    media_ids = {
        int(proc.video_token_id), int(proc.audio_token_id),
        *(tokenizer.convert_tokens_to_ids(token) for token in (
            "<|vision_start|>", "<|vision_end|>", "<|audio_start|>", "<|audio_end|>",
        )),
    }
    seconds = []
    start = 0
    pos = 0
    while pos < len(input_ids):
        token_id = input_ids[pos]
        if labels[pos] != token_id or (token_id != proc.rt_pad_id and token_id not in rate_ids):
            pos += 1
            continue
        end = pos + 1
        assistant_ids = []
        if token_id in rate_ids:
            end = pos + rate_ids[token_id] + 2
            if end > len(input_ids) or input_ids[end - 1] != tokenizer.eos_token_id:
                raise ValueError("invalid fixed-rate text window")
            assistant_ids = [i for i in input_ids[pos + 1:end - 1] if i != fill_id]
        window_ids = input_ids[start:end]
        seconds.append({
            "second": len(seconds),
            "frame_indices": [],
            "audio_tokens": window_ids.count(int(proc.audio_token_id)),
            "user_text": tokenizer.decode([i for i in input_ids[start:pos] if i not in media_ids]),
            "assistant_text": tokenizer.decode(assistant_ids),
            "decision": tokenizer.convert_ids_to_tokens(token_id),
        })
        start = end
        pos = end
    if start != len(input_ids):
        raise ValueError("stream tokens have no final second boundary")
    frame_cursor = 0
    for window in seconds:
        while frame_cursor < len(sparse.frame_pts) and sparse.frame_pts[frame_cursor] < window["second"] + 1:
            window["frame_indices"].append(frame_cursor)
            frame_cursor += 1
    return seconds


def _audio_payload(waveform, points: int = 1600) -> dict:
    import numpy as np

    arr = waveform
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype="float32").reshape(-1)
    if arr.size == 0:
        return {"samples": [], "duration": 0.0, "sr": 16000}
    duration = float(arr.size) / 16000.0
    if arr.size > points:
        step = arr.size / points
        idx = (np.arange(points) * step).astype(int)
        arr = arr[idx]
    peak = float(np.max(np.abs(arr)) or 1.0)
    return {
        "samples": [round(float(x) / peak, 4) for x in arr],
        "duration": duration,
        "sr": 16000,
    }


def _ensure_sampled_frames(video_path: str, max_side: int, frame_ids: list[int]) -> dict[int, str]:
    """Decode and cache only the source frames selected by the training codec."""
    key = (os.path.abspath(video_path), int(max_side))
    frame_ids = list(dict.fromkeys(int(frame_id) for frame_id in frame_ids))
    with _LOCK:
        cached = _FRAME_CACHE.setdefault(key, {})
        missing = [frame_id for frame_id in frame_ids if frame_id not in cached]
    if not missing:
        return cached

    with tempfile.TemporaryDirectory() as tmp:
        selection = "+".join(f"eq(n\\,{frame_id})" for frame_id in missing)
        cmd = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-i", video_path,
            "-vf", f"select={selection},scale='min({max_side},iw)':-2",
            "-fps_mode", "passthrough",
            os.path.join(tmp, "f_%06d.jpg"),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        files = sorted(name for name in os.listdir(tmp) if name.endswith(".jpg"))
        if len(files) != len(missing):
            raise RuntimeError(
                f"decoded {len(files)} of {len(missing)} codec-sampled frames"
            )
        decoded = {}
        for frame_id, filename in zip(missing, files):
            with open(os.path.join(tmp, filename), "rb") as handle:
                decoded[frame_id] = base64.b64encode(handle.read()).decode("ascii")
    with _LOCK:
        cached.update(decoded)
    return cached


def _frame_patches(sparse) -> list:
    """Per source frame: its own selected (grid_h, grid_w) cells (not a union)."""
    frames = []
    offset = 0
    for count, pts, gop_id, frame_id in zip(
        sparse.frame_patch_counts,
        sparse.frame_pts,
        sparse.frame_gop_ids,
        sparse.frame_ids,
    ):
        count = int(count)
        cells = []
        if count:
            block = sparse.patch_positions[offset : offset + count]
            for h, w in zip(block[:, 1].tolist(), block[:, 2].tolist()):
                cells.append([int(h), int(w)])
        frames.append(
            {
                "pts": float(pts),
                "count": count,
                "patches": cells,
                "gop_id": int(gop_id),
                "frame_id": int(frame_id),
            }
        )
        offset += count
    return frames


# --- request handling ------------------------------------------------------


def _build_frames_response(body: dict) -> dict:
    parquet = body["parquet"]
    index = int(body["index"])
    data_folder = body.get("data_folder") or DEFAULT_DATA_ROOT
    model_type = body.get("model_type") or "stream"
    processor_name = body.get("processor_name") or DEFAULT_STREAM_CKPT
    frame_side = int(body.get("frame_side") or 512)
    codec_config = _parse_codec_config(body.get("codec_config"))

    row = _row(parquet, index)
    proc, sparse, waveform, sample, abs_url = _build_sample(
        row, data_folder, model_type, processor_name, codec_config
    )
    grid_hw = tuple(int(x) for x in sparse.frame_grid_hw[0]) if sparse.frame_grid_hw else (0, 0)
    frame_patches = _frame_patches(sparse)

    frames_payload = [
        {
            "sec": round(frame["pts"], 3),
            "src_index": frame["frame_id"],
            "selected": frame["patches"],
            "selected_count": frame["count"],
            "gop_id": frame["gop_id"],
        }
        for frame in frame_patches
    ]

    return {
        "model_type": model_type,
        "codec_mode": codec_config.get("mode", "select"),
        "processor_name": processor_name,
        "grid_hw": list(grid_hw),
        "num_source_frames": len(sparse.frame_pts),
        "num_gops": len({frame["gop_id"] for frame in frame_patches}),
        "frame_side": frame_side,
        "num_frames": len(frames_payload),
        "frames": frames_payload,
        "seconds": _seconds_payload(proc, sample, sparse),
        "audio": _audio_payload(waveform),
        **_tokens_payload(proc, sample),
    }


def _frame_image(
    parquet: str,
    index: int,
    frame_side: int,
    frame_id: int | None,
    data_folder: str,
    codec_config: dict,
    order: int | None = None,
) -> str:
    from aero_realtime.dataset.aero_realtime_stream.iterable import _messages, _video_request

    row = _row(parquet, index)
    messages, _ = _messages(row)
    url, clip_start, clip_end = _video_request(messages, row.get("duration"))
    abs_url = url if url and os.path.isabs(url) else os.path.join(data_folder or DEFAULT_DATA_ROOT, url or "")
    sparse, _clip_duration = _get_sparse(
        abs_url, row.get("duration"), codec_config, start=clip_start, end=clip_end
    )
    if frame_id is None:
        if order is None:
            raise ValueError("frame_id or order is required")
        if order < 0 or order >= len(sparse.frame_ids):
            raise IndexError(f"frame order {order} out of range")
        frame_id = sparse.frame_ids[order]
    frame_id = int(frame_id)
    if frame_id not in sparse.frame_ids:
        raise IndexError(f"frame {frame_id} is not selected by the training codec")
    return _ensure_sampled_frames(abs_url, frame_side, [frame_id])[frame_id]


class _Handler(BaseHTTPRequestHandler):
    server_version = "AeroRealtimeViz/1.0"

    def log_message(self, fmt, *args):  # noqa: A003 - quieter logs
        sys.stderr.write("[viz] " + fmt % args + "\n")

    def _send_json(self, payload, code: int = 200) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, html: str) -> None:
        data = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_jpeg(self, b64: str | bytes, cache: bool = False) -> None:
        import base64

        data = base64.b64decode(b64) if isinstance(b64, str) else b64
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_video(self, path: str) -> None:
        size = os.path.getsize(path)
        start, end = 0, size - 1
        requested = self.headers.get("Range")
        if requested:
            import re

            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if match and any(match.groups()):
                left, right = match.groups()
                start = int(left) if left else max(0, size - int(right))
                end = min(size - 1, int(right)) if left and right else size - 1
            else:
                start = size
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if requested else 200)
        self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if requested:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            try:
                while remaining:
                    data = handle.read(min(1024 * 1024, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        try:
            if parsed.path in ("/", "/index.html"):
                self._send_html(INDEX_HTML)
                return
            if parsed.path == "/evaluation":
                from pathlib import Path

                self._send_html(Path(__file__).with_name("evaluation.html").read_text())
                return
            if parsed.path.startswith("/api/eval/"):
                from visualization import eval_results

                if parsed.path == "/api/eval/runs":
                    self._send_json(eval_results.catalog(query.get("root", "results")))
                    return
                if parsed.path == "/api/eval/cache":
                    self._send_json(eval_results.cache_metadata(query["path"]))
                    return
                if parsed.path == "/api/eval/video":
                    self._send_video(query["path"])
                    return
                if parsed.path == "/api/eval/preview":
                    self._send_jpeg(eval_results.cache_preview(
                        query["path"], int(query["second"]),
                        variant=query.get("variant", "codec"),
                        regions_path=query.get("regions_path"), source=query.get("source"),
                    ), cache=True)
                    return
            if parsed.path == "/api/rows":
                self._send_json(_row_ids(query["parquet"]))
                return
            if parsed.path == "/api/sample":
                row = _row(query["parquet"], int(query.get("index", 0)))
                messages = _parse_messages(row.get("messages"))
                url = _video_url(messages)
                data_folder = query.get("data_folder") or DEFAULT_DATA_ROOT
                abs_url = url if url and os.path.isabs(url) else os.path.join(data_folder, url or "")
                self._send_json(
                    {
                        "index": int(query.get("index", 0)),
                        "id": row.get("id"),
                        "realtime": row.get("realtime"),
                        "duration": row.get("duration"),
                        "track": row.get("track"),
                        "video_url": url,
                        "video_found": bool(url) and os.path.exists(abs_url),
                        "total": _load_table(query["parquet"]).num_rows,
                        "messages": _formatted_messages(messages),
                    }
                )
                return
            if parsed.path == "/api/frame":
                b64 = _frame_image(
                    query["parquet"],
                    int(query.get("index", 0)),
                    int(query.get("frame_side", 512)),
                    int(query["frame_id"]) if "frame_id" in query else None,
                    query.get("data_folder") or DEFAULT_DATA_ROOT,
                    _parse_codec_config(query.get("codec_config")),
                    int(query["order"]) if "order" in query else None,
                )
                self._send_jpeg(b64)
                return
            self._send_json({"error": f"unknown path {parsed.path}"}, 404)
        except Exception as error:  # noqa: BLE001
            self._send_json({"error": str(error), "traceback": traceback.format_exc()}, 500)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as error:
            self._send_json({"error": f"bad json: {error}"}, 400)
            return
        try:
            if parsed.path == "/api/frames":
                self._send_json(_build_frames_response(body))
                return
            if parsed.path in ("/api/eval/compare", "/api/eval/sample", "/api/eval/prepare"):
                from visualization import eval_results

                function = {"/api/eval/compare": eval_results.comparison,
                            "/api/eval/sample": eval_results.sample_detail,
                            "/api/eval/prepare": eval_results.prepare_preview}[parsed.path]
                self._send_json(function(body))
                return
            self._send_json({"error": f"unknown path {parsed.path}"}, 404)
        except Exception as error:  # noqa: BLE001
            self._send_json({"error": str(error), "traceback": traceback.format_exc()}, 500)


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Aero Realtime Data Visualizer</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
         background: #14161a; color: #e6e6e6; }
  header { padding: 14px 18px; background: #1c1f26; border-bottom: 1px solid #2c313a;
           position: sticky; top: 0; z-index: 10; }
  h1 { font-size: 15px; margin: 0 0 10px; letter-spacing: .3px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  label { color: #9aa4b2; font-size: 12px; }
  input, select, button { background: #0f1115; color: #e6e6e6; border: 1px solid #333a45;
           border-radius: 6px; padding: 5px 8px; font: inherit; }
  textarea { display: block; width: min(760px, 90vw); height: 190px; margin-top: 6px;
             background: #0f1115; color: #e6e6e6; border: 1px solid #333a45;
             border-radius: 6px; padding: 8px; font: 12px/1.45 ui-monospace, monospace; }
  input[type=text] { min-width: 220px; }
  input.wide { min-width: 320px; }
  button { cursor: pointer; background: #24304a; border-color: #3b4c73; }
  button:hover { background: #2d3c5e; }
  button.primary { background: #1f6feb; border-color: #3b82f6; }
  button.primary:hover { background: #2b7cf7; }
  button:disabled { opacity: .5; cursor: default; }
  .main { display: flex; gap: 16px; padding: 16px; align-items: flex-start; }
  .left { flex: 1 1 62%; min-width: 0; }
  .right { flex: 1 1 38%; min-width: 0; position: sticky; top: 92px; }
  section { background: #1a1d23; border: 1px solid #2c313a; border-radius: 8px;
            padding: 12px 14px; margin-bottom: 14px; }
  section h2 { font-size: 13px; margin: 0 0 10px; color: #cdd6e4; }
  .muted { color: #8b95a5; }
  .msg { border-left: 3px solid #333a45; padding: 6px 10px; margin: 8px 0;
         border-radius: 4px; background: #161920; }
  .msg.system { border-color: #6b7280; }
  .msg.user { border-color: #3b82f6; }
  .msg.assistant { border-color: #22c55e; }
  .msg .meta { font-size: 11px; color: #9aa4b2; margin-bottom: 4px; }
  .msg .body { white-space: pre-wrap; word-break: break-word; }
  .frames { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
            gap: 10px; }
  .scrub-top { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
  .scrub-top input[type=range] { flex: 1; }
  #mainFrame { display: block; width: 100%; max-width: 640px; height: auto;
               border: 1px solid #2c313a; border-radius: 6px; background: #0f1115; }
  .frame-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
                    margin-bottom: 8px; }
  #secondJump { width: 80px; }
  #secondText { margin-top: 12px; }
  .frame { background: #0f1115; border: 1px solid #2c313a; border-radius: 6px;
           overflow: hidden; }
  .frame canvas { display: block; width: 100%; height: auto; }
  .frame .cap { padding: 4px 6px; font-size: 11px; color: #9aa4b2;
                display: flex; justify-content: space-between; }
  canvas.wave { width: 100%; height: 90px; background: #0f1115; border-radius: 6px;
                border: 1px solid #2c313a; }
  .tokwrap { max-height: 72vh; overflow: auto; background: #0f1115; border: 1px solid #2c313a;
             border-radius: 6px; padding: 8px; white-space: pre-wrap; word-break: break-all;
             line-height: 1.7; }
  .tok { padding: 1px 2px; border-radius: 3px; }
  .tok.text { color: #cbd5e1; }
  .tok.video { background: #1e3a8a55; color: #93c5fd; }
  .tok.audio { background: #6d28d955; color: #d8b4fe; }
  .tok.pad { background: #374151; color: #9ca3af; }
  .tok.supervised { background: #15803d; color: #dcfce7; font-weight: 700;
                    outline: 1px solid #22c55e; }
  .run { padding: 1px 2px; border-radius: 3px; margin-right: 3px; }
  .run .x { opacity: .6; font-size: 10px; }
  .stats { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 10px; font-size: 12px; }
  .stats b { color: #e6e6e6; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; margin: 6px 0 10px; font-size: 12px;
            color: #9aa4b2; }
  .legend .item { display: inline-flex; align-items: center; gap: 5px; }
  .swatch { display: inline-block; width: 11px; height: 11px; border-radius: 3px;
            vertical-align: middle; }
  pre { margin: 0; white-space: pre-wrap; word-break: break-word; color: #b7c0cd; }
  .err { color: #fca5a5; white-space: pre-wrap; }
  .rowbar { display: flex; gap: 8px; align-items: center; margin-top: 6px; }
  .badge { background: #2c313a; border-radius: 10px; padding: 1px 8px; font-size: 11px; }
</style>
</head>
<body>
<header>
  <h1>Aero Realtime Data Visualizer · Training · <a href="/evaluation" style="color:#93c5fd">Evaluation</a></h1>
  <div class="controls">
    <label>parquet</label>
    <input class="wide" id="parquet" type="text" placeholder="/path/to/qa.parquet"/>
    <label>data&nbsp;folder</label>
    <input class="wide" id="dataFolder" type="text"/>
    <label>model</label>
    <select id="modelType">
      <option value="stream">stream</option>
    </select>
    <span class="muted">text_hz: auto</span>
    <button id="loadBtn">Load rows</button>
  </div>
  <div class="rowbar">
    <button id="prevBtn">&#8592; Prev</button>
    <input id="index" type="number" value="0" min="0" style="width:90px"/>
    <button id="nextBtn">Next &#8594;</button>
    <span id="totalBadge" class="badge">-</span>
    <select id="rowSelect" style="min-width:240px"><option>load rows first…</option></select>
    <button id="genBtn" class="primary">Generate frames</button>
    <span id="status" class="muted"></span>
  </div>
  <details style="margin-top:10px">
    <summary class="muted">Codec config (YAML)</summary>
    <textarea id="codecConfig" spellcheck="false">__DEFAULT_CODEC_YAML__</textarea>
    <div class="muted">mode: select / merge · fps_strategy: max_frames / legacy_duration</div>
    <div class="muted">max_frames caps sampled frames; sample_fps_by_duration applies only to legacy_duration.</div>
    <div class="muted">Select: score_source: bitcost / bitcost_mv · retain_ratio: null or (0, 1] · motion_compensate: median / none.</div>
    <div class="muted">Merge uses the merge mapping and requires patch_size: 16, block_size: 2. Select scoring and grouping options do not apply.</div>
  </details>
</header>

<div class="main">
  <div class="left">
    <section>
      <h2>Formatted messages</h2>
      <div id="messages" class="muted">Load a parquet and pick a row.</div>
    </section>
    <section id="framesSection" style="display:none">
      <h2>Frames &amp; codec patches <span class="muted" id="frameMeta"></span></h2>
      <div class="legend">
        <span class="item"><i class="swatch" style="background:#22c55e"></i><span id="keptLegend">selected patch</span></span>
        <span class="item"><i class="swatch" style="background:#101216;border:1px solid #555"></i><span id="droppedLegend">dropped patch (dimmed)</span></span>
      </div>
      <div class="frame-controls">
        <button id="secondPrev">&#8592; Prev second</button>
        <select id="secondSelect" aria-label="Second window"></select>
        <button id="secondNext">Next second &#8594;</button>
        <label for="secondJump">Jump to (s)</label>
        <input id="secondJump" type="number" min="0" step="1" value="0"/>
        <button id="jumpBtn">Go</button>
        <button id="playSecond">&#9654; Play second</button>
        <button id="framePrev">&#8592; Frame</button>
        <button id="frameNext">Frame &#8594;</button>
        <span id="frameInfo" class="muted"></span>
      </div>
      <div class="scrub-top">
        <input id="scrub" type="range" min="0" max="0" value="0"/>
      </div>
      <canvas id="mainFrame"></canvas>
      <div id="secondText"></div>
    </section>
    <section id="audioSection" style="display:none">
      <h2>Audio waveform</h2>
      <canvas id="wave" class="wave"></canvas>
    </section>
  </div>
  <div class="right">
    <section>
      <h2>input_ids / labels</h2>
      <div id="stats" class="stats muted">Generate frames to inspect tokens.</div>
      <div id="tokens" class="tokwrap"></div>
    </section>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
let TOTAL = 0;

function setStatus(text) { $("status").textContent = text || ""; }

async function getJSON(url) {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
async function postJSON(url, body) {
  const res = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"},
                                body: JSON.stringify(body)});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function showError(id, err) {
  $(id).innerHTML = '<div class="err">' + String(err.message || err).replace(/</g, "&lt;") + "</div>";
}

async function loadRows() {
  const parquet = $("parquet").value.trim();
  if (!parquet) { setStatus("enter a parquet path"); return; }
  setStatus("loading rows…");
  try {
    const data = await getJSON("/api/rows?parquet=" + encodeURIComponent(parquet));
    TOTAL = data.total;
    $("totalBadge").textContent = data.total + " rows";
    const sel = $("rowSelect");
    sel.innerHTML = "";
    for (const r of data.rows) {
      const opt = document.createElement("option");
      opt.value = r.index;
      opt.textContent = `${r.index}  ${r.id}${r.track ? "  [" + r.track + "]" : ""}${r.realtime ? "  rt" : ""}`;
      sel.appendChild(opt);
    }
    setStatus("loaded");
    await loadSample(0);
  } catch (err) { setStatus(""); showError("messages", err); }
}

async function loadSample(index) {
  stopSecondPlayback();
  ++FRAME_REQUEST;
  const parquet = $("parquet").value.trim();
  $("index").value = index;
  $("rowSelect").value = String(index);
  setStatus("loading row " + index + "…");
  try {
    const url = "/api/sample?parquet=" + encodeURIComponent(parquet)
              + "&index=" + index
              + "&data_folder=" + encodeURIComponent($("dataFolder").value.trim());
    const data = await getJSON(url);
    renderMessages(data);
    $("framesSection").style.display = "none";
    $("audioSection").style.display = "none";
    $("stats").textContent = "Generate frames to inspect tokens.";
    $("tokens").innerHTML = "";
    setStatus("row " + index + (data.video_found ? "" : " (video missing!)"));
  } catch (err) { setStatus(""); showError("messages", err); }
}

function renderMessages(data) {
  const box = $("messages");
  box.innerHTML = "";
  const head = document.createElement("div");
  head.className = "muted";
  head.style.marginBottom = "8px";
  head.textContent = `id=${data.id}  realtime=${data.realtime}  duration=${data.duration}  track=${data.track || "-"}  video=${data.video_url || "-"}`;
  box.appendChild(head);
  for (const m of data.messages) {
    const div = document.createElement("div");
    div.className = "msg " + (m.role || "");
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = `${m.role}  time=${m.time === null ? "null" : m.time}`;
    const body = document.createElement("div");
    body.className = "body";
    body.textContent = m.video_url ? "[VIDEO] " + m.video_url + (m.text ? "\n" + m.text : "") : m.text;
    div.appendChild(meta); div.appendChild(body);
    box.appendChild(div);
  }
}

async function generateFrames() {
  const parquet = $("parquet").value.trim();
  const index = parseInt($("index").value || "0", 10);
  $("genBtn").disabled = true;
  setStatus("preparing video + processor (first run may take a few minutes)…");
  try {
    const body = {
      parquet, index,
      data_folder: $("dataFolder").value.trim(),
      model_type: $("modelType").value,
      codec_config: $("codecConfig").value,
    };
    const data = await postJSON("/api/frames", body);
    CTX = {
      parquet, index,
      data_folder: $("dataFolder").value.trim(),
      frame_side: data.frame_side,
      codec_config: body.codec_config,
    };
    renderFrames(data);
    renderTokens(data);
    renderAudio(data.audio);
    setStatus(`done: ${data.stats.length} tokens, ${data.stats.supervised} supervised`);
  } catch (err) {
    setStatus(""); alert("Frames failed:\n" + (err.message || err));
  } finally {
    $("genBtn").disabled = false;
  }
}

let FRAMES = null;      // last /api/frames payload
let SECONDS = [];
let SECOND_INDEX = 0;
let CUR = 0;
let CTX = {};           // params needed to fetch frame images
let PLAY_TIMER = null;
let FRAME_REQUEST = 0;

function imgUrl(frameId) {
  return "/api/frame?parquet=" + encodeURIComponent(CTX.parquet)
       + "&data_folder=" + encodeURIComponent(CTX.data_folder || "")
       + "&frame_side=" + CTX.frame_side
       + "&index=" + CTX.index
       + "&frame_id=" + frameId
       + "&codec_config=" + encodeURIComponent(CTX.codec_config);
}

function renderFrames(data) {
  $("framesSection").style.display = "block";
  FRAMES = data;
  stopSecondPlayback();
  CUR = 0;
  $("frameMeta").textContent =
    `(model=${data.model_type}, codec=${data.codec_mode}, grid ${data.grid_hw.join("x")}, ${data.num_frames} codec-sampled frames across ${data.seconds.length} seconds)`;
  $("keptLegend").textContent = data.codec_mode === "merge" ? "merged tile anchor" : "selected patch";
  $("droppedLegend").textContent = data.codec_mode === "merge" ? "outside tile anchors (dimmed)" : "dropped patch (dimmed)";
  SECONDS = data.seconds;
  const select = $("secondSelect");
  select.innerHTML = "";
  SECONDS.forEach((second, i) => {
    const option = document.createElement("option");
    option.value = String(i);
    option.textContent = `${second.second}–${second.second + 1}s · ${second.frame_indices.length} frames`;
    select.appendChild(option);
  });
  $("secondJump").max = String(Math.max(0, SECONDS.length - 1));
  showSecond(0);
}

function stopSecondPlayback() {
  if (PLAY_TIMER !== null) clearInterval(PLAY_TIMER);
  PLAY_TIMER = null;
  $("playSecond").textContent = "▶ Play second";
}

function showSecond(index) {
  if (!SECONDS.length || !Number.isFinite(index)) return;
  stopSecondPlayback();
  SECOND_INDEX = Math.max(0, Math.min(SECONDS.length - 1, Math.floor(index)));
  CUR = 0;
  $("secondSelect").value = String(SECOND_INDEX);
  $("secondJump").value = String(SECOND_INDEX);
  $("secondPrev").disabled = SECOND_INDEX === 0;
  $("secondNext").disabled = SECOND_INDEX === SECONDS.length - 1;
  const second = SECONDS[SECOND_INDEX];
  const box = $("secondText");
  box.innerHTML = "";
  const summary = document.createElement("div");
  summary.className = "muted";
  summary.textContent = `${second.second}–${second.second + 1}s · V: ${second.frame_indices.length} codec-sampled frames · A: ${second.audio_tokens} tokens · T: ${second.decision}`;
  box.appendChild(summary);
  for (const [role, text] of [["user", second.user_text], ["assistant", second.assistant_text]]) {
    const message = document.createElement("div");
    message.className = "msg " + role;
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = role + " text";
    const body = document.createElement("div");
    body.className = "body";
    body.textContent = text || "(no text in this second)";
    message.appendChild(meta);
    message.appendChild(body);
    box.appendChild(message);
  }
  showFrame(0);
}

function showFrame(offset) {
  const second = SECONDS[SECOND_INDEX];
  if (!second) return;
  const count = second.frame_indices.length;
  CUR = Math.max(0, Math.min(count - 1, offset));
  const scrub = $("scrub");
  scrub.min = "0";
  scrub.max = String(Math.max(0, count - 1));
  scrub.value = String(CUR);
  scrub.disabled = count < 2;
  $("playSecond").disabled = count < 2;
  $("framePrev").disabled = CUR === 0;
  $("frameNext").disabled = CUR >= count - 1;
  const canvas = $("mainFrame");
  const request = ++FRAME_REQUEST;
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  canvas.style.display = count ? "block" : "none";
  if (!count) {
    $("frameInfo").textContent = `${second.second}–${second.second + 1}s · no codec-sampled frames`;
    return;
  }
  const meta = FRAMES.frames[second.frame_indices[CUR]];
  $("frameInfo").textContent =
    `${second.second}–${second.second + 1}s · frame ${CUR + 1}/${count} · ${meta.sec}s · src#${meta.src_index} · ${meta.selected_count}/${FRAMES.grid_hw[0] * FRAMES.grid_hw[1]} ${FRAMES.codec_mode === "merge" ? "anchor patches" : "kept"}`;
  const img = new Image();
  img.onload = () => {
    if (request !== FRAME_REQUEST) return;
    canvas.width = img.width; canvas.height = img.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0);
    const [gh, gw] = FRAMES.grid_hw;
    if (gh && gw) {
      const cw = img.width / gw, ch = img.height / gh;
      const kept = new Set(meta.selected.map(([h, w]) => h * 10000 + w));
      ctx.fillStyle = "rgba(0,0,0,0.55)";
      for (let h = 0; h < gh; h++) {
        for (let w = 0; w < gw; w++) {
          if (!kept.has(h * 10000 + w)) ctx.fillRect(w * cw, h * ch, cw, ch);
        }
      }
      ctx.strokeStyle = "rgba(34,197,94,0.9)";
      ctx.lineWidth = 1;
      for (const [h, w] of meta.selected) ctx.strokeRect(w * cw, h * ch, cw, ch);
    }
  };
  img.onerror = () => {
    if (request !== FRAME_REQUEST) return;
    stopSecondPlayback();
    $("frameInfo").textContent += " · Image load failed";
  };
  img.src = imgUrl(meta.src_index);
}

function renderTokens(data) {
  const st = data.stats;
  $("stats").innerHTML =
    `<span><b>${st.length}</b> tokens</span>` +
    `<span><b>${st.supervised}</b> label≠-100 (supervised)</span>` +
    `<span><b>${st.length - st.supervised}</b> label=-100 (ignored)</span>` +
    `<span><b>${st.video_tokens}</b> video</span>` +
    `<span><b>${st.audio_tokens}</b> audio</span>` +
    `<span><b>${st.pad_tokens}</b> rt_pad</span>`;
  const box = $("tokens");
  box.innerHTML =
    '<div class="legend" style="margin:0 0 8px">' +
    '<span class="item"><i class="swatch" style="background:#15803d"></i>supervised (label≠-100)</span>' +
    '<span class="item"><i class="swatch" style="background:#24304a"></i>text, not supervised (-100)</span>' +
    '<span class="item"><i class="swatch" style="background:#1e3a8a"></i>&lt;|video_pad|&gt;</span>' +
    '<span class="item"><i class="swatch" style="background:#6d28d9"></i>&lt;|audio_pad|&gt;</span>' +
    '<span class="item"><i class="swatch" style="background:#374151"></i>&lt;|rt_pad|&gt;</span>' +
    '<span class="item">连续同类显示为 &lt;tok&gt;*N</span>' +
    "</div>";
  const frag = document.createDocumentFragment();
  for (const t of data.runs) {
    const span = document.createElement("span");
    const isSup = t.kind === "supervised";
    span.className = "run tok " + t.kind;
    let text;
    if (isSup) {
      const shown = t.label_token && t.label_token !== t.token ? t.label_token : t.token;
      text = shown + (t.count > 1 ? " *" + t.count : "");
    } else {
      text = t.token + (t.count > 1 ? " *" + t.count : "");
    }
    span.textContent = text;
    span.title = isSup
      ? `supervised: input=${t.token} id=${t.id} -> label=${t.label} (${t.label_token}) x${t.count}`
      : `kind=${t.kind} id=${t.id} label=-100 (ignored) x${t.count}`;
    frag.appendChild(span);
  }
  box.appendChild(frag);
}

function renderAudio(audio) {
  $("audioSection").style.display = "block";
  const canvas = $("wave");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 600, h = 90;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 1;
  const n = audio.samples.length;
  if (!n) { ctx.fillStyle = "#8b95a5"; ctx.fillText("no audio", 8, 20); return; }
  const mid = h / 2;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * w;
    const y = mid - audio.samples[i] * (h / 2 - 4);
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.strokeStyle = "#333a45";
  ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid); ctx.stroke();
}

function escapeHtml(s) { return String(s).replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c])); }

$("loadBtn").onclick = loadRows;
$("genBtn").onclick = generateFrames;
$("prevBtn").onclick = () => { const i = Math.max(0, parseInt($("index").value || "0", 10) - 1); loadSample(i); };
$("nextBtn").onclick = () => { const i = Math.min(TOTAL - 1, parseInt($("index").value || "0", 10) + 1); loadSample(i); };
$("secondPrev").onclick = () => showSecond(SECOND_INDEX - 1);
$("secondNext").onclick = () => showSecond(SECOND_INDEX + 1);
$("secondSelect").onchange = (e) => showSecond(parseInt(e.target.value, 10));
$("jumpBtn").onclick = () => showSecond(parseInt($("secondJump").value, 10));
$("secondJump").onkeydown = (e) => { if (e.key === "Enter") $("jumpBtn").click(); };
$("playSecond").onclick = () => {
  const second = SECONDS[SECOND_INDEX];
  if (!second || second.frame_indices.length < 2) return;
  if (PLAY_TIMER !== null) { stopSecondPlayback(); return; }
  showFrame(0);
  $("playSecond").textContent = "⏸ Pause";
  PLAY_TIMER = setInterval(() => {
    if (CUR >= second.frame_indices.length - 1) { stopSecondPlayback(); return; }
    showFrame(CUR + 1);
  }, 250);
};
$("scrub").oninput = (e) => { if (FRAMES) { stopSecondPlayback(); showFrame(parseInt(e.target.value, 10)); } };
$("framePrev").onclick = () => { if (FRAMES) { stopSecondPlayback(); showFrame(CUR - 1); } };
$("frameNext").onclick = () => { if (FRAMES) { stopSecondPlayback(); showFrame(CUR + 1); } };
$("rowSelect").onchange = (e) => { if (e.target.value !== "") loadSample(parseInt(e.target.value, 10)); };
$("index").onchange = (e) => loadSample(parseInt(e.target.value || "0", 10));

$("parquet").value = "";
$("dataFolder").value = "/sn-post/kckczhang/data/LLaVA-Video-178K";
</script>
</body>
</html>
"""
INDEX_HTML = INDEX_HTML.replace(
    "__DEFAULT_CODEC_YAML__", yaml.safe_dump({"codec": DEFAULT_CODEC_CONFIG}, sort_keys=False)
)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Aero Realtime data visualizer")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--parquet", default="", help="prefill the parquet path in the UI")
    args = parser.parse_args()

    global INDEX_HTML
    if args.parquet:
        INDEX_HTML = INDEX_HTML.replace(
            '$("parquet").value = "";', f'$("parquet").value = {json.dumps(args.parquet)};'
        )

    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    print(f"[viz] serving on http://{args.host}:{args.port}  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[viz] stopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
