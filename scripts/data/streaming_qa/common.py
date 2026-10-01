# coding=utf-8
"""Shared helpers for the streaming QA data pipeline.

Kept deliberately small: LLaVA-Video annotation parsing, the evidence-table
schema and its JSON/parquet IO, and a minimal OpenAI-compatible text client.
Dataset-specific prompt/flow lives in ``llava_video.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional

EVIDENCE_FIELDS = [
    "evidence_id",
    "video_id",
    "time_sec",
    "time_end_sec",
    "modality",
    "fact",
    "entities",
    "source_annotation_id",
    "source_text",
    "provenance",
    "supported_tasks",
]

MODALITIES = ("visual", "audio", "audio_visual", "text")
TASKS = ("A", "B", "C", "caption")


def video_key(video_path: str) -> str:
    """Stable per-source-video key, matching codec_prep's ``_video_key``."""
    return hashlib.sha1(video_path.encode("utf-8")).hexdigest()[:16]


@dataclass
class Annotation:
    """One source turn (or structured record) attached to a video."""

    annotation_id: str
    video_id: str
    video_url: str
    duration: Optional[float]
    realtime: bool
    source_file: str
    source_row_id: str
    role: str
    time_sec: Optional[float]
    text: str
    qa_group: int = 0


@dataclass
class Evidence:
    evidence_id: str
    video_id: str
    time_sec: Optional[float]
    time_end_sec: Optional[float]
    modality: str
    fact: str
    entities: List[str] = field(default_factory=list)
    source_annotation_id: str = ""
    source_text: str = ""
    provenance: str = "text_extractor"
    supported_tasks: List[str] = field(default_factory=list)

    def as_row(self) -> Dict[str, Any]:
        return asdict(self)


# --- messages parsing ------------------------------------------------------


def parse_messages(raw: Any) -> List[Dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    return raw if isinstance(raw, list) else []


def message_video_url(messages: Iterable[Dict[str, Any]]) -> Optional[str]:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "video_url":
                value = item.get("video_url")
                if isinstance(value, dict):
                    return value.get("url")
                return value
    return None


def message_text(message: Dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = [
        item["text"]
        for item in content
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    ]
    return "\n".join(parts)


def is_realtime_row(row: Dict[str, Any], messages: List[Dict[str, Any]]) -> bool:
    if row.get("realtime") is not None:
        return bool(row["realtime"])
    return any(
        message.get("role") in ("user", "assistant") and message.get("time") is not None
        for message in messages
    )


# --- reading source parquet ------------------------------------------------


def iter_parquet_rows(path: str, columns: Optional[List[str]] = None) -> Iterable[Dict[str, Any]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for rg in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(rg, columns=columns)
        for row in table.to_pylist():
            yield row


def annotations_from_row(
    row: Dict[str, Any],
    source_file: str,
    data_root: str,
) -> List[Annotation]:
    """Flatten one parquet row into per-turn annotations sharing one video_id."""
    messages = parse_messages(row.get("messages"))
    video_url = message_video_url(messages)
    if not video_url:
        return []
    abs_path = video_url if os.path.isabs(video_url) else os.path.join(data_root, video_url)
    abs_path = os.path.abspath(abs_path)
    vid = video_key(abs_path)
    realtime = is_realtime_row(row, messages)
    source_row_id = str(row.get("id", ""))
    # Several parquet rows (and shards) can carry the same video, each restarting
    # its turn ordinal. Mix the row identity in so annotation ids stay unique and
    # source_text maps back to the right turn.
    row_tag = hashlib.sha1(f"{source_file}:{source_row_id}".encode("utf-8")).hexdigest()[:8]
    annotations = []
    ordinal = 0
    for message in messages:
        role = message.get("role")
        if role not in ("user", "assistant"):
            continue
        text = message_text(message).strip()
        if not text:
            continue
        ordinal += 1
        annotations.append(
            Annotation(
                annotation_id=f"{vid}-{row_tag}-a{ordinal:04d}",
                video_id=vid,
                video_url=abs_path,
                duration=row.get("duration"),
                realtime=realtime,
                source_file=source_file,
                source_row_id=source_row_id,
                role=role,
                time_sec=message.get("time"),
                text=text,
            )
        )
    return annotations


# --- evidence IO -----------------------------------------------------------


def evidence_path(out_dir: str, vid: str) -> str:
    return os.path.join(out_dir, "evidence", f"{vid}.json")


def write_video_evidence(out_dir: str, vid: str, evidence: List[Any], meta: Dict[str, Any]) -> None:
    path = evidence_path(out_dir, vid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = [e.as_row() if isinstance(e, Evidence) else e for e in evidence]
    payload = {"video_id": vid, **meta, "evidence": rows}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_video_evidence(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_evidence_parquet(out_dir: str, rows: List[Dict[str, Any]]) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "evidence.parquet")
    if not rows:
        return path
    table = pa.Table.from_pylist(rows)
    tmp = path + ".tmp"
    pq.write_table(table, tmp)
    os.replace(tmp, path)
    return path


def load_evidence_parquet(path: str) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


# --- OpenAI-compatible text client -----------------------------------------


_POLARIS_CACHE: Dict[str, bool] = {}
_POLARIS_CACHE_LOCK = threading.Lock()


def is_polaris_endpoint(base_url: str) -> bool:
    """Probe whether ``base_url`` is a Polaris service-discovery endpoint.

    Detection is behavioral, not name-based: Polaris answers
    ``GET {base}/instances?server_name=...`` with ``{"status": "success", ...}``
    while an OpenAI-compatible API 404s. Replicas discovered this way are cached
    per base URL so later calls skip the probe.
    """
    import httpx

    root = base_url.rstrip("/")
    with _POLARIS_CACHE_LOCK:
        if root in _POLARIS_CACHE:
            return _POLARIS_CACHE[root]
    verdict = False
    try:
        with httpx.Client(timeout=httpx.Timeout(10.0, connect=5.0)) as client:
            response = client.get(
                f"{root}/instances", params={"server_name": "__probe__", "count": 1}
            )
            if response.status_code == 200:
                data = response.json()
                verdict = data.get("status") == "success" and isinstance(data.get("instances"), list)
    except (httpx.HTTPError, ValueError):
        verdict = False
    with _POLARIS_CACHE_LOCK:
        _POLARIS_CACHE[root] = verdict
    return verdict


def discover_polaris_instances(
    polaris_url: str,
    model: str,
    probes: int = 5,
    batch: int = 50,
    scheme: str = "http",
    port: int = 8501,
) -> List[str]:
    """Resolve a Polaris service URL to per-instance ``/v1`` base URLs.

    ``/instances`` returns a random batch (50) of the registered replicas, so it
    is called ``probes`` times and the union is used. The service name is matched
    case-insensitively against the services Polaris reports in ``/metrics``.
    """
    import httpx

    root = polaris_url.rstrip("/")
    with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
        services = []
        try:
            metrics = client.get(f"{root}/metrics").json()
            services = list(((metrics.get("cache") or {}).get("services") or {}).keys())
        except (httpx.HTTPError, ValueError):
            pass
        wanted = model.lower()
        server_name = next((s for s in services if s.lower() == wanted), model)
        found: List[str] = []
        seen = set()
        for _ in range(max(1, probes)):
            response = client.get(f"{root}/instances", params={"server_name": server_name, "count": batch})
            response.raise_for_status()
            data = response.json()
            if data.get("status") != "success":
                hint = f" (known services: {services})" if services else ""
                raise RuntimeError(f"polaris error for server_name={server_name}: {data}{hint}")
            for host_port in data.get("instances") or []:
                host, _, found_port = str(host_port).partition(":")
                chosen_port = int(found_port) if found_port else port
                base = f"{scheme}://{host}:{chosen_port}/v1"
                if base not in seen:
                    seen.add(base)
                    found.append(base)
    return found


class TextClient:
    """Minimal synchronous OpenAI-compatible chat client over httpx.

    Only ``base_url`` and ``model`` change between servers (CodeBuddy, Polaris,
    local vLLM). ``stream=False`` uses the non-stream endpoint, which some
    servers (Polaris/sglang) need to report ``usage``; CodeBuddy requires
    ``stream=True``.

    When ``base_url`` is a Polaris service-discovery endpoint (probed via
    ``/instances``), the replicas are discovered and requests round-robin
    across them.
    """

    def __init__(
        self,
        base_url: str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 600.0,
        retries: int = 3,
        reasoning_effort: Optional[str] = None,
        max_tokens: int = 8192,
        stream: bool = True,
        no_thinking: bool = False,
        max_connections: int = 512,
    ) -> None:
        import httpx

        self.model = model
        self.stream = stream
        self._retries = retries
        self.reasoning_effort = None if reasoning_effort in (None, "", "off") else reasoning_effort
        self.no_thinking = no_thinking
        self.max_tokens = max_tokens
        self._urls: List[str] = []
        if model and is_polaris_endpoint(base_url):
            self._urls = discover_polaris_instances(base_url, model)
            if self._urls:
                print(f"[client] polaris {base_url} -> {len(self._urls)} replica(s)", flush=True)
        if not self._urls:
            self._urls = [base_url.rstrip("/")]
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        # A small default pool throttles high-concurrency runs: long generations
        # pin a connection for the whole request, so max_connections caps cps.
        limits = httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections)
        self._client = httpx.Client(headers=headers, timeout=timeout, limits=limits)
        self._lock = threading.Lock()
        self._cursor = 0
        self.usage: Dict[str, int] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def _next_url(self) -> str:
        with self._lock:
            url = self._urls[self._cursor % len(self._urls)]
            self._cursor += 1
        return url

    def _add_usage(self, usage: Dict[str, Any]) -> None:
        with self._lock:
            self.usage["calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, (int, float)):
                    self.usage[key] += int(value)

    def snapshot_usage(self) -> Dict[str, int]:
        with self._lock:
            return dict(self.usage)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "TextClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def chat(self, system: str, user: str, temperature: float = 0.0, max_tokens: Optional[int] = None) -> str:
        return self.chat_content(system, user, temperature=temperature, max_tokens=max_tokens)

    def chat_content(
        self,
        system: str,
        user: Any,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Chat where ``user`` may be a string or an OpenAI content-part list."""
        user_content = user if isinstance(user, list) else [{"type": "text", "text": user}]
        body: Dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": self.stream,
        }
        if self.model:
            body["model"] = self.model
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.no_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        last_error: Optional[Exception] = None
        for attempt in range(self._retries):
            try:
                url = self._next_url()
                if self.stream:
                    return self._stream(url, body)
                return self._complete(url, body)
            except Exception as error:  # noqa: BLE001 - surfaced after retries
                last_error = error
                time.sleep(min(2.0 * (attempt + 1), 10.0))
        raise RuntimeError(f"chat request failed after {self._retries} tries: {last_error}")

    def chat_vision(
        self,
        system: str,
        user: str,
        images: List[str],
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Chat with base64 JPEG data URLs prepended to the user turn."""
        content: List[Dict[str, Any]] = [{"type": "text", "text": user}]
        for image_b64 in images:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
        return self.chat_content(system, content, temperature=temperature, max_tokens=max_tokens)

    def _complete(self, url: str, body: Dict[str, Any]) -> str:
        response = self._client.post(f"{url}/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        if isinstance(data.get("usage"), dict):
            self._add_usage(data["usage"])
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("response has no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not content:
            raise ValueError("empty content")
        return content

    def _stream(self, url: str, body: Dict[str, Any]) -> str:
        parts: List[str] = []
        usage: Optional[Dict[str, Any]] = None
        with self._client.stream("POST", f"{url}/chat/completions", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:") :].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    if isinstance(choice, dict):
                        delta = choice.get("delta") or {}
                        chunk = delta.get("content")
                        if chunk:
                            parts.append(chunk)
        self._add_usage(usage or {})
        text = "".join(parts)
        if not text:
            raise ValueError("empty content")
        return text

    def chat_json(self, system: str, user: str, temperature: float = 0.0, max_tokens: Optional[int] = None) -> Any:
        raw = self.chat(system, user, temperature=temperature, max_tokens=max_tokens)
        return parse_json_response(raw)

    def chat_vision_json(
        self,
        system: str,
        user: str,
        images: List[str],
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> Any:
        raw = self.chat_vision(system, user, images, temperature=temperature, max_tokens=max_tokens)
        return parse_json_response(raw)


def extract_frames_b64(
    video_path: str,
    start_sec: float,
    end_sec: Optional[float],
    num_frames: Optional[int] = None,
    fps: Optional[float] = None,
    max_side: int = 448,
) -> List[str]:
    """Sample JPEG frames in [start_sec, end_sec] as base64 strings.

    ``fps`` samples at a fixed rate; otherwise ``num_frames`` are spread evenly.
    """
    import base64
    import subprocess
    import tempfile

    if end_sec is None or end_sec <= start_sec:
        end_sec = start_sec + 2.0
    span = max(end_sec - start_sec, 0.001)
    if fps and fps > 0:
        count = max(1, int(round(span * fps)))
        step = 1.0 / fps
    else:
        count = num_frames or 8
        step = span / max(count, 1)
    images: List[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(count):
            ts = start_sec + i * step
            if ts >= end_sec:
                break
            out = os.path.join(tmp, f"f{i:02d}.jpg")
            cmd = [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                "-ss", f"{ts:.3f}", "-i", video_path, "-frames:v", "1",
                "-vf", f"scale='min({max_side},iw)':-2", out,
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
            except subprocess.CalledProcessError:
                continue
            if os.path.exists(out):
                with open(out, "rb") as f:
                    images.append(base64.b64encode(f.read()).decode("ascii"))
    return images


def report_usage(stage: str, usage: Dict[str, int], out_path: Optional[str] = None) -> None:
    line = (
        f"[usage:{stage}] calls={usage.get('calls', 0)} "
        f"prompt_tokens={usage.get('prompt_tokens', 0)} "
        f"completion_tokens={usage.get('completion_tokens', 0)} "
        f"total_tokens={usage.get('total_tokens', 0)}"
    )
    print(line, flush=True)
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"stage": stage, **usage}, f, ensure_ascii=False, indent=2)


def parse_json_response(text: str) -> Any:
    """Parse a model reply that should be JSON, tolerating code fences."""
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        for opener, closer in (("[", "]"), ("{", "}")):
            start = stripped.find(opener)
            end = stripped.rfind(closer)
            if start != -1 and end > start:
                try:
                    return json.loads(stripped[start : end + 1])
                except json.JSONDecodeError:
                    continue
    raise ValueError(f"model reply is not valid JSON: {stripped[:400]}")
