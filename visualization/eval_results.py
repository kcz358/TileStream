"""Read saved evaluation runs and preview their sparse codec caches."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import struct
import threading
from pathlib import Path

_SAMPLES = {}
_CACHE_INDEX = {}
_PREVIEWS = {}
_LOCK = threading.Lock()
_BASE_KEYS = {"doc", "doc_id", "doc_hash", "target", "resps", "filtered_resps"}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def catalog(root):
    import yaml

    directory = Path(root).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"results directory not found: {directory}")
    runs = {}
    errors = []
    for path in sorted(directory.rglob("*.json*")):
        if "submissions" in path.relative_to(directory).parts or any(p.startswith(".") for p in path.relative_to(directory).parts):
            continue
        match = re.fullmatch(r"(.+)_samples_(.+)\.jsonl", path.name)
        result = re.fullmatch(r"(.+)_results(_judged)?\.json", path.name)
        if not match and not result:
            continue
        stamp = (match or result).group(1)
        judged = path.stem.endswith("_judged")
        run_id = str(path.parent.relative_to(directory) / stamp) + ("_judged" if judged else "")
        run = runs.setdefault(run_id, {"id": run_id, "date": stamp, "directory": str(path.parent), "samples": {}, "metrics": {}})
        if match:
            task = match.group(2)
            if judged:
                task = task.removesuffix("_judged")
            run["samples"][task] = str(path)
        else:
            try:
                payload = _read_json(path)
                if isinstance(payload, dict):
                    run["metrics"].update(payload.get("results", {}))
                    run["model"] = payload.get("config", {}).get("model")
            except (OSError, ValueError) as error:
                errors.append(f"{path}: {error}")
    for run in runs.values():
        config_path = Path(run["directory"]) / f"{run['date']}_config.yaml"
        try:
            config = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
            backend = (config or {}).get("eval_config", config or {}).get("backend", {})
            run["model"] = backend.get("model") or run.get("model") or Path(run["directory"]).name
            run["codec"] = backend.get("codec", {})
            run["cache_root"] = backend.get("codec_cache_root") or ""
        except (OSError, ValueError, yaml.YAMLError) as error:
            errors.append(f"{config_path}: {error}")
            run.update(model=run.get("model") or run["id"], codec={}, cache_root="")
        run["tasks"] = sorted(set(run["samples"]) | set(run["metrics"]))
    return {"root": str(directory), "runs": list(runs.values()), "errors": errors}


def _sample_key(sample):
    doc = sample.get("doc") or {}
    for key in ("question_id", "id"):
        if doc.get(key) is not None:
            return json.dumps([key, doc[key]], ensure_ascii=False)
    if doc.get("video_id") is not None and doc.get("qid") is not None:
        return json.dumps([doc["video_id"], doc["qid"]], ensure_ascii=False)
    return sample.get("doc_hash") or hashlib.sha256(json.dumps(doc, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _samples(path):
    stat = Path(path).stat()
    signature = (path, stat.st_mtime_ns, stat.st_size)
    with _LOCK:
        cached = _SAMPLES.get(signature)
    if cached is not None:
        return cached
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                sample = json.loads(line)
                key = _sample_key(sample)
                if key in rows:
                    raise ValueError(f"duplicate sample identity in {path}: {key}")
                rows[key] = sample
    with _LOCK:
        _SAMPLES[signature] = rows
    return rows


def _selected(body):
    available = {run["id"]: run for run in catalog(body["root"])["runs"]}
    return [available[run_id] for run_id in body["runs"]]


def _prediction(sample):
    payload = {k: v for k, v in sample.items() if k not in _BASE_KEYS}
    return json.dumps([sample.get("filtered_resps", sample.get("resps")), payload], sort_keys=True, ensure_ascii=False)


def comparison(body):
    runs = _selected(body)
    task = body["task"]
    aligned = {}
    for run in runs:
        path = run["samples"].get(task)
        for key, sample in (_samples(path) if path else {}).items():
            entry = aligned.setdefault(key, {"key": key, "doc": sample.get("doc", {}), "present": [], "predictions": []})
            entry["present"].append(run["id"])
            entry["predictions"].append(_prediction(sample))
    rows = []
    for entry in aligned.values():
        doc = entry["doc"]
        rows.append({
            "key": entry["key"],
            "label": str(doc.get("question_id", doc.get("id", doc.get("video", doc.get("video_id", entry["key"]))))),
            "question": str(doc.get("question", "")),
            "present": len(entry["present"]),
            "different": len(entry["present"]) != len(runs) or len(set(entry["predictions"])) > 1,
        })
    return {"rows": rows, "runs": [{k: r[k] for k in ("id", "model", "date", "metrics")} for r in runs]}


def _cache_index(root, codec):
    fingerprint = hashlib.sha256(json.dumps(codec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    directory = Path(root).expanduser() / fingerprint
    if not directory.is_dir():
        return []
    signature = (str(directory.resolve()), directory.stat().st_mtime_ns)
    with _LOCK:
        cached = _CACHE_INDEX.get(signature)
    if cached is not None:
        return cached
    entries = []
    for path in directory.glob("*.safetensors"):
        with path.open("rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(size))
        source = header.get("__metadata__", {}).get("source_path")
        if source:
            entries.append({"path": str(path.resolve()), "source": source})
    with _LOCK:
        _CACHE_INDEX[signature] = entries
    return entries


def _media_entries(run, doc, override):
    root = override or run.get("cache_root")
    if not root:
        return []
    task = run.get("task", "")
    candidates = []
    hf_roots = {
        Path(root).expanduser().parent / "huggingface",
        Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser(),
    }
    if task.startswith("ovo_"):
        for hf_root in hf_roots:
            base = hf_root / "ovobench/chunked_videos"
            if task == "ovo_forward":
                candidates.extend(base / f"{doc.get('id')}_{index}.mp4" for index in range(len(doc.get("test_info", []))))
            else:
                candidates.append(base / f"{doc.get('id')}.mp4")
        prefix = f"{doc.get('id')}_" if task == "ovo_forward" else None
        def matches(entry):
            path = Path(entry["source"])
            return "ovobench" in path.parts and (path.stem.startswith(prefix) if prefix else path.name == f"{doc.get('id')}.mp4")
    elif doc.get("question_id"):
        match = re.fullmatch(r"(.+)_sample_(\d+)_(\d+)", str(doc["question_id"]))
        if not match:
            return []
        from importlib.util import module_from_spec, spec_from_file_location

        media_file = Path(__file__).resolve().parents[1] / "src/aero_realtime/eval/tasks/streamingbench/media.py"
        spec = spec_from_file_location("viz_streamingbench_media", media_file)
        media = module_from_spec(spec)
        spec.loader.exec_module(media)
        family = media._ARCHIVE_STEM_BY_PREFIX.get(match.group(1), match.group(1))
        suffix = f"/streamingbench/videos/{family}/sample_{int(match.group(2))}.mp4"
        candidates.extend(hf_root / suffix.lstrip("/") for hf_root in hf_roots)
        def matches(entry):
            return entry["source"].endswith(suffix)
    else:
        video = str(doc.get("video", doc.get("video_id", "")))
        if not video:
            return []
        for hf_root in hf_roots:
            for hub in (hf_root, hf_root / "hub"):
                for snapshot in (hub / "datasets--bigai-nlco--OmniMMI/snapshots").glob("*"):
                    candidates.append(snapshot / "videos" / Path(video).name)
            for domain in ("WEB", "EGO", "TV", "VAD"):
                candidates.append(hf_root / "proactive_video_qa/videos" / domain / Path(video).name)
            candidates.append(hf_root / "streamarena/videos" / video / f"{video}.mp4")
        def matches(entry):
            source = Path(entry["source"])
            return source.name == Path(video).name or source.stem == video
    fingerprint = hashlib.sha256(json.dumps(run.get("codec", {}), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    found = []
    for source in dict.fromkeys(candidates):
        source = os.path.abspath(source)
        video_key = hashlib.sha1(source.encode()).hexdigest()[:16]
        path = Path(root).expanduser() / fingerprint / f"{video_key}.safetensors"
        if path.is_file():
            found.append({"path": str(path.resolve()), "source": source})
    if not found:
        found = [entry for entry in _cache_index(root, run.get("codec", {})) if matches(entry)]
    if task == "ovo_forward":
        found.sort(key=lambda entry: int(Path(entry["source"]).stem.rsplit("_", 1)[1]))
    else:
        found.sort(key=lambda entry: entry["source"])
    return found


def sample_detail(body):
    columns = []
    for run in _selected(body):
        path = run["samples"].get(body["task"])
        sample = _samples(path).get(body["key"]) if path else None
        run["task"] = body["task"]
        media = _media_entries(run, sample.get("doc", {}), body.get("cache_root")) if sample else []
        columns.append({"id": run["id"], "model": run["model"], "date": run["date"], "sample": sample, "media": media})
    return {"columns": columns}


def cache_metadata(path):
    from safetensors import safe_open

    with safe_open(path, framework="np") as handle:
        pts = handle.get_tensor("frame_pts").tolist()
        counts = handle.get_tensor("frame_patch_counts").tolist()
        audio_shape = handle.get_slice("audio_waveform").get_shape() if "audio_waveform" in handle.keys() else [0]
    windows = max(math.ceil(audio_shape[0] / 16000), math.floor(max(pts, default=0)) + 1)
    seconds = [{"second": second, "frames": []} for second in range(windows)]
    for index, (pts, count) in enumerate(zip(pts, counts)):
        seconds[max(0, int(pts))]["frames"].append({"index": index, "pts": pts, "patches": count})
    return {"seconds": seconds, "num_frames": len(counts)}


def cache_preview(path, second, side=384):
    import numpy as np
    from PIL import Image
    from safetensors import safe_open

    stat = Path(path).stat()
    key = (path, stat.st_mtime_ns, stat.st_size, second, side)
    with _LOCK:
        cached = _PREVIEWS.get(key)
    if cached is not None:
        return cached
    images = []
    with safe_open(path, framework="np") as handle:
        pts = handle.get_tensor("frame_pts")
        counts = handle.get_tensor("frame_patch_counts")
        grids = handle.get_tensor("source_grid_hw")
        offsets = np.concatenate(([0], np.cumsum(counts)))
        for index in np.flatnonzero((pts >= second) & (pts < second + 1)):
            start, end = int(offsets[index]), int(offsets[index + 1])
            patches = handle.get_slice("patches")[start:end]
            positions = handle.get_slice("patch_positions")[start:end]
            patch_size = handle.get_slice("patches").get_shape()[-1]
            h, w = (int(n) for n in grids[index])
            canvas = np.full((h * patch_size, w * patch_size, 3), 20, dtype=np.uint8)
            for patch, (_, row, col) in zip(patches, positions):
                if patch.ndim == 4:
                    patch = patch[0]
                y, x = int(row) * patch_size, int(col) * patch_size
                canvas[y:y + patch_size, x:x + patch_size] = patch.transpose(1, 2, 0).clip(0, 255).astype(np.uint8)
            image = Image.fromarray(canvas)
            image.thumbnail((side, side))
            images.append(image)
    if not images:
        raise ValueError(f"no cached frames in second {second}")
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    sprite = Image.new("RGB", (width, height * len(images)), (20, 20, 20))
    for index, image in enumerate(images):
        sprite.paste(image, (0, index * height))
    out = io.BytesIO()
    sprite.save(out, format="JPEG", quality=80)
    result = out.getvalue()
    with _LOCK:
        if len(_PREVIEWS) >= 64:
            _PREVIEWS.pop(next(iter(_PREVIEWS)))
        _PREVIEWS[key] = result
    return result
