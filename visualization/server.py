#!/usr/bin/env python3
# coding=utf-8
"""Interactive visualizer for Aero Realtime training parquet.

Serves a web page that loads a parquet, shows the formatted messages of a row
by default, and on demand runs the real stream/codec processor to render:

* one frame per second of the clip (codec selected patches highlighted),
* the clip audio waveform,
* the resulting ``input_ids`` / ``labels`` with supervision colouring.

Run:
    python visualization/server.py --port 8000

Zero third-party web dependencies (stdlib ``http.server``).
"""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import traceback

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for _p in (
    _REPO_ROOT,
    os.path.join(_REPO_ROOT, "src"),
    os.path.join(_REPO_ROOT, "scripts", "data"),
    os.path.join(_REPO_ROOT, "scripts", "data", "streaming_qa"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import llava_video as LV  # noqa: E402  (sets its own sys.path on import)

DEFAULT_CODEC_CKPT = "/sn-post/kckczhang/checkpoints/aero-realtime-codec-8B-init"
DEFAULT_STREAM_CKPT = "/sn-post/kckczhang/checkpoints/aero-realtime-stream-qwen3-vl-8B-init"
DEFAULT_DATA_ROOT = "/sn-post/kckczhang/data/LLaVA-Video-178K"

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


def _get_processor(model_type: str, processor_name: str):
    key = (model_type, processor_name)
    with _LOCK:
        proc = _PROC_CACHE.get(key)
        if proc is not None:
            return proc
        extra = {"rt_pad_label_mask_ratio": 0.0, "codec_patch_size": 16, "codec_block_size": 2}
        if model_type == "stream":
            extra["default_text_hz"] = 13
            proc = LV._build_processor("aero_realtime_stream", processor_name, extra)
        else:
            proc = LV._build_processor("aero_realtime_codec", processor_name, extra)
        _PROC_CACHE[key] = proc
        return proc


def _get_sparse(video_path: str, duration):
    key = (os.path.abspath(video_path), round(float(duration or 0.0), 3))
    with _LOCK:
        cached = _SPARSE_CACHE.get(key)
    if cached is not None:
        return cached
    sparse, waveform = LV._load_video_inputs(video_path, duration)
    with _LOCK:
        _SPARSE_CACHE[key] = (sparse, waveform)
    return sparse, waveform


def _build_sample(row: dict, data_folder: str, model_type: str, processor_name: str, text_hz):
    messages = _parse_messages(row.get("messages"))
    url = _video_url(messages)
    if not url:
        raise ValueError("row has no video_url")
    abs_url = url if os.path.isabs(url) else os.path.join(data_folder, url)
    if not os.path.exists(abs_url):
        raise FileNotFoundError(f"video not found: {abs_url}")
    sparse, waveform = _get_sparse(abs_url, row.get("duration"))
    proc = _get_processor(model_type, processor_name)
    sample = proc.process_prepared(
        messages_json=row["messages"] if isinstance(row["messages"], str) else json.dumps(row["messages"]),
        realtime=bool(row["realtime"]),
        sparse_patches=sparse.patches,
        sparse_positions=sparse.patch_positions,
        frame_pts=sparse.frame_pts,
        frame_patch_counts=sparse.frame_patch_counts,
        frame_grid_hw=sparse.frame_grid_hw,
        frame_gop_ids=sparse.frame_gop_ids,
        audio_waveform=waveform,
        audio_sampling_rate=16000,
        text_hz=int(text_hz) if text_hz else None,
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


def _decode_frames(video_path: str, max_side: int, max_frames: int = 600) -> list:
    """Decode the clip at a constant stride and return ``[(sec, jpeg_b64), ...]``.

    The frame list is aligned to the clip's own frames, so a codec source-frame
    index maps to a list position by ``stride``.
    """
    import base64

    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-i", video_path,
            "-vf", f"scale='min({max_side},iw)':-2",
            os.path.join(tmp, "f_%06d.jpg"),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        files = sorted(name for name in os.listdir(tmp) if name.endswith(".jpg"))
        total = len(files)
        if total == 0:
            return [], 0.0, 1
        stride = max(1, math.ceil(total / max_frames)) if max_frames else 1
        fps = _probe_fps(video_path)
        out = []
        for i in range(0, total, stride):
            with open(os.path.join(tmp, files[i]), "rb") as handle:
                out.append((i / fps if fps else float(i), base64.b64encode(handle.read()).decode("ascii")))
        return out, fps, stride


def _probe_fps(video_path: str) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "default=nw=1:nk=1", video_path],
            capture_output=True, text=True,
        ).stdout.strip()
        num, _, den = out.partition("/")
        return float(num) / float(den) if den else float(num or 0)
    except Exception:  # noqa: BLE001
        return 0.0


def _ensure_frames(video_path: str, max_side: int):
    """Decode (once) and cache frames for a video at a display size."""
    import base64

    key = (os.path.abspath(video_path), int(max_side))
    with _LOCK:
        cached = _FRAME_CACHE.get(key)
    if cached is None:
        cached = _decode_frames(video_path, max_side)
        with _LOCK:
            _FRAME_CACHE[key] = cached
    return cached


def _thumb_jpeg(b64: str, max_side: int) -> str:
    """Downscale a cached JPEG for the thumbnail strip."""
    import base64
    import io

    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(b64))) as image:
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=70)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _frame_patches(sparse) -> list:
    """Per source frame: its own selected (grid_h, grid_w) cells (not a union)."""
    frames = []
    offset = 0
    for count, pts in zip(sparse.frame_patch_counts, sparse.frame_pts):
        count = int(count)
        cells = []
        if count:
            block = sparse.patch_positions[offset : offset + count]
            for h, w in zip(block[:, 1].tolist(), block[:, 2].tolist()):
                cells.append([int(h), int(w)])
        frames.append({"pts": float(pts), "count": count, "patches": cells})
        offset += count
    return frames


# --- request handling ------------------------------------------------------


def _build_frames_response(body: dict) -> dict:
    parquet = body["parquet"]
    index = int(body["index"])
    data_folder = body.get("data_folder") or DEFAULT_DATA_ROOT
    model_type = body.get("model_type") or "codec"
    processor_name = body.get("processor_name") or (
        DEFAULT_STREAM_CKPT if model_type == "stream" else DEFAULT_CODEC_CKPT
    )
    text_hz = body.get("text_hz")
    max_frames = int(body.get("max_frames") or 120)
    frame_side = int(body.get("frame_side") or 512)

    row = _row(parquet, index)
    proc, sparse, waveform, sample, abs_url = _build_sample(
        row, data_folder, model_type, processor_name, text_hz
    )
    grid_hw = tuple(int(x) for x in sparse.frame_grid_hw[0]) if sparse.frame_grid_hw else (0, 0)
    frame_patches = _frame_patches(sparse)

    # Metadata only; the browser fetches each frame image lazily from /api/frame,
    # so a long clip does not dump hundreds of images into one response.
    decoded, fps, stride = _ensure_frames(abs_url, frame_side)
    if max_frames and len(decoded) > max_frames:
        step = math.ceil(len(decoded) / max_frames)
        decoded = decoded[::step]
        stride = stride * step
    frames_payload = []
    for order, (sec, _b64) in enumerate(decoded):
        src_index = order * stride
        meta = frame_patches[src_index] if src_index < len(frame_patches) else {"patches": [], "count": 0}
        frames_payload.append(
            {
                "sec": round(sec, 3),
                "src_index": src_index,
                "selected": meta["patches"],
                "selected_count": meta.get("count", 0),
            }
        )

    return {
        "model_type": model_type,
        "processor_name": processor_name,
        "grid_hw": list(grid_hw),
        "num_source_frames": len(sparse.frame_pts),
        "fps": fps,
        "stride": stride,
        "frame_side": frame_side,
        "num_frames": len(frames_payload),
        "frames": frames_payload,
        "audio": _audio_payload(waveform),
        **_tokens_payload(proc, sample),
    }


def _frame_image(parquet: str, index: int, frame_side: int, order: int, thumb: bool, data_folder: str) -> str:
    row = _row(parquet, index)
    messages = _parse_messages(row.get("messages"))
    url = _video_url(messages)
    abs_url = url if url and os.path.isabs(url) else os.path.join(data_folder or DEFAULT_DATA_ROOT, url or "")
    decoded, _fps, stride = _ensure_frames(abs_url, frame_side)
    if order < 0 or order >= len(decoded):
        raise IndexError(f"frame {order} out of range (0..{len(decoded) - 1})")
    b64 = decoded[order][1]
    return _thumb_jpeg(b64, 96) if thumb else b64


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
        self.end_headers()
        self.wfile.write(data)

    def _send_jpeg(self, b64: str) -> None:
        import base64

        data = base64.b64decode(b64)
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        try:
            if parsed.path in ("/", "/index.html"):
                self._send_html(INDEX_HTML)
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
                    int(query.get("order", 0)),
                    query.get("thumb") == "1",
                    query.get("data_folder") or DEFAULT_DATA_ROOT,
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
  .strip { display: flex; gap: 4px; overflow-x: auto; margin-top: 8px; padding-bottom: 4px; }
  .strip img { height: 54px; border: 2px solid transparent; border-radius: 4px;
               cursor: pointer; opacity: .75; }
  .strip img:hover { opacity: 1; }
  .strip img.active { border-color: #22c55e; opacity: 1; }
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
  <h1>Aero Realtime Data Visualizer</h1>
  <div class="controls">
    <label>parquet</label>
    <input class="wide" id="parquet" type="text" placeholder="/path/to/qa.parquet"/>
    <label>data&nbsp;folder</label>
    <input class="wide" id="dataFolder" type="text"/>
    <label>model</label>
    <select id="modelType">
      <option value="codec">codec</option>
      <option value="stream">stream</option>
    </select>
    <label>text_hz</label>
    <select id="textHz">
      <option value="">default</option>
      <option value="13">13</option>
      <option value="25">25</option>
    </select>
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
</header>

<div class="main">
  <div class="left">
    <section>
      <h2>Formatted messages</h2>
      <div id="messages" class="muted">Load a parquet and pick a row.</div>
    </section>
    <section id="framesSection" style="display:none">
      <h2>Frames &amp; codec-selected patches <span class="muted" id="frameMeta"></span></h2>
      <div class="legend">
        <span class="item"><i class="swatch" style="background:#22c55e"></i>kept patch (codec)</span>
        <span class="item"><i class="swatch" style="background:#101216;border:1px solid #555"></i>dropped patch (dimmed)</span>
      </div>
      <div class="scrub-top">
        <button id="framePrev">&#8592;</button>
        <input id="scrub" type="range" min="0" max="0" value="0"/>
        <button id="frameNext">&#8594;</button>
        <span id="frameInfo" class="muted"></span>
      </div>
      <canvas id="mainFrame"></canvas>
      <div class="strip" id="thumbStrip"></div>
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
      <div id="decoded" class="muted"></div>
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
    $("decoded").innerHTML = "";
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
      text_hz: $("textHz").value || null,
    };
    const data = await postJSON("/api/frames", body);
    CTX = {
      parquet, index,
      data_folder: $("dataFolder").value.trim(),
      frame_side: data.frame_side,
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
let CUR = 0;            // current frame index
let CTX = {};           // params needed to fetch frame images

function imgUrl(order, thumb) {
  return "/api/frame?parquet=" + encodeURIComponent(CTX.parquet)
       + "&data_folder=" + encodeURIComponent(CTX.data_folder || "")
       + "&frame_side=" + CTX.frame_side
       + "&index=" + CTX.index
       + "&order=" + order
       + (thumb ? "&thumb=1" : "");
}

function renderFrames(data) {
  $("framesSection").style.display = "block";
  FRAMES = data;
  CUR = 0;
  $("frameMeta").textContent =
    `(model=${data.model_type}, grid ${data.grid_hw.join("x")}, ${data.num_frames} shown / ${data.num_source_frames} src frames @ ${data.fps || "?"} fps, stride ${data.stride})`;
  const scrub = $("scrub");
  scrub.min = "0";
  scrub.max = String(Math.max(0, data.frames.length - 1));
  scrub.value = "0";
  buildStrip();
  showFrame(0);
}

function buildStrip() {
  const strip = $("thumbStrip");
  strip.innerHTML = "";
  for (let i = 0; i < FRAMES.frames.length; i++) {
    const img = document.createElement("img");
    img.loading = "lazy";
    img.src = imgUrl(i, true);
    img.dataset.order = String(i);
    img.onclick = () => { $("scrub").value = String(i); showFrame(i); };
    strip.appendChild(img);
  }
}

function showFrame(order) {
  CUR = order;
  const meta = FRAMES.frames[order];
  $("scrub").value = String(order);
  $("frameInfo").textContent =
    `${meta.sec}s · src#${meta.src_index} · ${meta.selected_count}/${FRAMES.grid_hw[0] * FRAMES.grid_hw[1]} kept`;
  for (const el of $("thumbStrip").children) {
    el.classList.toggle("active", Number(el.dataset.order) === order);
  }
  const canvas = $("mainFrame");
  const img = new Image();
  img.onload = () => {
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
  img.src = imgUrl(order, false);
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
  $("decoded").innerHTML =
    `<div class="muted" style="margin-bottom:6px">decoded input (no video/audio pads):</div>` +
    `<pre>${escapeHtml(data.decoded_input || "")}</pre>` +
    (data.decoded_labels ? `<div class="muted" style="margin:8px 0 6px">decoded labels (supervised only):</div><pre>${escapeHtml(data.decoded_labels)}</pre>` : "");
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
$("scrub").oninput = (e) => { if (FRAMES) showFrame(parseInt(e.target.value, 10)); };
$("framePrev").onclick = () => { if (FRAMES) showFrame(Math.max(0, CUR - 1)); };
$("frameNext").onclick = () => { if (FRAMES) showFrame(Math.min(FRAMES.frames.length - 1, CUR + 1)); };
$("rowSelect").onchange = (e) => { if (e.target.value !== "") loadSample(parseInt(e.target.value, 10)); };
$("index").onchange = (e) => loadSample(parseInt(e.target.value || "0", 10));

$("parquet").value = "";
$("dataFolder").value = "/sn-post/kckczhang/data/LLaVA-Video-178K";
</script>
</body>
</html>
"""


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
