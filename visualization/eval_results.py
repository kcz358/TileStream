"""Read saved evaluation runs and preview their sparse codec caches."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import os
import re
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

_SAMPLES = {}
_CACHE_INDEX = {}
_PREVIEWS = {}
_GENERATED = {}
_VIDEOS = {}
_VIDEO_LOCKS = {}
_GENERATE_LOCK = threading.Lock()
_GENERATED_DIRECTORY = tempfile.TemporaryDirectory(prefix="aero-eval-preview-")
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
            run["recent_video"] = backend.get("recent_video") or {}
        except (OSError, ValueError, yaml.YAMLError) as error:
            errors.append(f"{config_path}: {error}")
            run.update(model=run.get("model") or run["id"], codec={}, cache_root="", recent_video={})
        run["codec_yaml"] = yaml.safe_dump({"codec": run["codec"]}, sort_keys=False)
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


def _ovo_incorrect(records):
    try:
        from lmms_eval.tasks.ovobench.score_utils.score import calculate_score_backward_realtime, calculate_score_forward
    except ModuleNotFoundError as error:
        if error.name != "lmms_eval":
            raise
        root = Path(__file__).resolve().parents[1]
        code = ("import json,sys; sys.path.insert(0, sys.argv[1]); "
                "from visualization.eval_results import _ovo_incorrect; "
                "json.dump(_ovo_incorrect(json.load(sys.stdin)), sys.stdout)")
        result = subprocess.run([str(root / ".venv-eval/bin/python"), "-c", code, str(root)],
                                input=json.dumps(records), capture_output=True, text=True, check=True)
        return json.loads(result.stdout)
    errors = []
    for record in records:
        scorer = calculate_score_forward if "test_info" in record else calculate_score_backward_realtime
        _, scores = scorer([record.copy()])
        errors.append(any(not score for values in scores.values() for score in values))
    return errors


def _saved_incorrect(sample):
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in ("correct", "answer_correct", "judge_score") and child is not None and not child:
                    return True
                if key not in _BASE_KEYS and visit(child):
                    return True
        elif isinstance(value, list):
            return any(visit(child) for child in value)
        return False

    return visit(sample)


def _question_text(doc):
    if doc.get("task") == "REC":
        return f"How many times did they {doc.get('activity', '')}?"
    if doc.get("task") == "SSR":
        return "Is this step currently being performed? " + "; ".join(dict.fromkeys(
            turn.get("step", "") for turn in doc.get("test_info", [])
        ))
    if doc.get("question"):
        question = doc["question"]
        return question.get("text", "") if isinstance(question, dict) else question
    if doc.get("qa"):
        return "\n".join(turn.get("question", "") for turn in doc["qa"])
    conversation = doc.get("conversation") or []
    if conversation:
        return conversation[0].get("content") or conversation[-1].get("human", "")
    return ""


def _sample_view(sample):
    doc = sample.get("doc") or {}
    view = {
        "question": _question_text(doc),
        "reference": sample.get("target") if sample.get("target") is not None else doc.get("answer"),
        "response": sample.get("filtered_resps", sample.get("resps")),
        "options": doc.get("options") or doc.get("vocab"),
        "rounds": [],
        "note": "",
    }
    fpsbench = sample.get("fpsbench_accuracy")
    if isinstance(fpsbench, dict):
        view["options"] = fpsbench.get("presented_choices") or doc.get("question", {}).get("choices")
        view["reference"] = fpsbench.get("correct_answer")
        view["response"] = fpsbench.get("raw_response")
    forward = sample.get("forward_acc")
    if forward:
        prompts = _ovo_prompts(forward)
        view["reference"] = None
        view["response"] = None
        view["note"] = {
            "CRR": "Each round asks whether the latest video content provides enough information to answer the question. The scored reference is Yes/No.",
            "SSR": "Each round asks whether its specified step is currently being performed. The scored reference is Yes/No.",
            "REC": "Each round asks for the action count so far. The scored reference is that round's count.",
        }[forward["task"]]
        for index, turn in enumerate(forward["test_info"]):
            view["rounds"].append({
                "index": index,
                "time": turn.get("realtime"),
                "question": prompts[index],
                "reference": turn["count"] if forward["task"] == "REC" else "No" if turn["type"] == 0 else "Yes",
                "response": turn.get("response"),
                "clip": f"{forward['id']}_{index}.mp4",
            })
        return view
    for key in ("back_real_acc", "streamingbench_mcq_acc"):
        record = sample.get(key)
        if isinstance(record, dict):
            view["reference"] = record.get("ground_truth")
            view["response"] = record.get("response")
    qa = sample.get("omnimmi_qa")
    if qa:
        if qa.get("episode"):
            view["reference"] = None
            view["response"] = None
            view["note"] = "Questions and references are per turn. Model prompts below are reconstructed using saved prior predictions."
            for index, turn in enumerate(qa["qa"]):
                question = turn["question"]
                if qa["kind"] == "md" and index:
                    question = question.replace("##ANSWER##", qa["qa"][index - 1].get("pred", ""))
                if qa["kind"] == "sg":
                    context = "".join(f"user\n{prior['question']}\nassistant\n{prior.get('pred', '')}\n" for prior in qa["qa"][:index])
                    question = f"{context}user\n{question}\nassistant\n"
                view["rounds"].append({
                    "index": index, "time": turn.get("timestamp"), "question": question,
                    "reference": turn.get("answer"), "response": turn.get("pred"),
                })
        else:
            view["reference"] = qa.get("answer")
            view["response"] = qa.get("pred")
    pt = sample.get("omnimmi_proactive_turntaking")
    if pt:
        view["question"] = "\n".join(f"{key}\n{value}" for turn in pt.get("conversation", []) for key, value in turn.items())
        view["reference"] = "Remain silent (empty output or a prediction starting with <2>)."
        view["response"] = pt.get("pred")
    alert = sample.get("omnimmi_proactive_alerting")
    if alert:
        view["reference"] = alert.get("answer")
        view["response"] = alert.get("pred")
    proactive = sample.get("streamingbench_proactive")
    if proactive:
        view["reference"] = {"output": proactive.get("ground_truth_output"), "time": proactive.get("ground_truth_time")}
        view["response"] = proactive.get("answer")
        view["note"] = "Polling asks for Yes/No; the final query asks for the output. See the saved timed dialogue below."
    pvqa = sample.get("proactive_video_qa_pauc")
    if pvqa:
        view["question"] = pvqa.get("question") or view["question"]
        view["reference"] = doc.get("answer")
        view["response"] = pvqa.get("model_response_list", [])
    if isinstance(view["options"], str):
        try:
            view["options"] = ast.literal_eval(view["options"])
        except (SyntaxError, ValueError):
            pass
    if doc.get("options") and isinstance(view["options"], (list, tuple)):
        view["options"] = [
            str(option) if str(option).startswith(f"{chr(65 + index)}.") else f"{chr(65 + index)}. {option}"
            for index, option in enumerate(view["options"])
        ]
    return view


def _ovo_prompts(doc):
    try:
        from lmms_eval.tasks.ovobench.utils import build_prompt
    except ModuleNotFoundError as error:
        if error.name != "lmms_eval":
            raise
        python = Path(__file__).resolve().parents[1] / ".venv-eval/bin/python"
        result = subprocess.run(
            [str(python), "-c", ("import json, sys; from lmms_eval.tasks.ovobench.utils import build_prompt; "
             "doc = json.load(sys.stdin); json.dump([build_prompt(doc, i).strip() for i in range(len(doc['test_info']))], sys.stdout)")],
            input=json.dumps(doc), text=True, capture_output=True, check=True,
        )
        return json.loads(result.stdout)
    return [build_prompt(doc, index).strip() for index in range(len(doc["test_info"]))]


def comparison(body):
    runs = _selected(body)
    task = body["task"]
    aligned = {}
    for run in runs:
        path = run["samples"].get(task)
        samples = _samples(path) if path else {}
        ovo_records = [(key, sample.get("back_real_acc") or sample.get("forward_acc")) for key, sample in samples.items()
                       if sample.get("back_real_acc") or sample.get("forward_acc")]
        ovo_errors = dict(zip((key for key, _ in ovo_records), _ovo_incorrect([record for _, record in ovo_records]))) if ovo_records else {}
        for key, sample in samples.items():
            entry = aligned.setdefault(key, {"key": key, "doc": sample.get("doc", {}), "present": [], "predictions": [], "incorrect": False})
            entry["present"].append(run["id"])
            entry["predictions"].append(_prediction(sample))
            entry["incorrect"] |= ovo_errors.get(key, _saved_incorrect(sample))
    rows = []
    for entry in aligned.values():
        doc = entry["doc"]
        rows.append({
            "key": entry["key"],
            "label": str(doc.get("question_id", doc.get("id", doc.get("video", doc.get("video_id", entry["key"]))))),
            "question": _question_text(doc),
            "present": len(entry["present"]),
            "different": len(entry["present"]) != len(runs) or len(set(entry["predictions"])) > 1,
            "incorrect": entry["incorrect"],
        })
    return {"rows": rows, "runs": [{k: r[k] for k in ("id", "model", "date", "metrics")} for r in runs]}


def _cache_index(root, codec):
    fingerprint = _codec_fingerprint(codec)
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
        if source and "patches" in header:
            entries.append({"path": str(path.resolve()), "source": source})
    with _LOCK:
        _CACHE_INDEX[signature] = entries
    return entries


def _codec_fingerprint(codec):
    return hashlib.sha256(json.dumps(codec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _media_entries(run, doc, override):
    root = override or run.get("cache_root")
    task = run.get("task", "")
    candidates = []
    hf_roots = {
        Path(root).expanduser().parent / "huggingface" if root else Path("~/.cache/huggingface").expanduser(),
        Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser(),
    }
    if task == "fpsbench":
        start = float(doc["time"]["clip_start_sec"])
        end = float(doc["time"]["clip_end_sec"])
        filename = f"{doc['id']}_{start:g}-{end:g}.mp4"
        for hf_root in hf_roots:
            for extracted in (hf_root / "datasets/downloads/extracted").glob("*"):
                candidates.append(extracted / "videos" / filename)

        def matches(entry):
            return Path(entry["source"]).name == filename
    elif task.startswith("ovo_"):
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
    elif re.fullmatch(r"(.+)_sample_(\d+)_(\d+)", str(doc.get("question_id", ""))):
        match = re.fullmatch(r"(.+)_sample_(\d+)_(\d+)", str(doc["question_id"]))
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
            candidates.append(hf_root / "omnimmi/videos" / Path(video).name)
            for domain in ("WEB", "EGO", "TV", "VAD"):
                candidates.append(hf_root / "proactive_video_qa/videos" / domain / Path(video).name)
            candidates.append(hf_root / "streamarena/videos" / video / f"{video}.mp4")
        def matches(entry):
            source = Path(entry["source"])
            return source.name == Path(video).name or source.stem == video
    fingerprint = _codec_fingerprint(run.get("codec", {}))
    found = []
    for source in dict.fromkeys(candidates):
        source = os.path.abspath(source)
        if Path(source).is_file():
            found.append({"source": source})
    if not found:
        found = [entry for entry in _cache_index(root, run.get("codec", {})) if matches(entry)] if root else []
    found = list({entry["source"]: entry for entry in found}.values())
    if task == "ovo_forward":
        found.sort(key=lambda entry: int(Path(entry["source"]).stem.rsplit("_", 1)[1]))
    else:
        found.sort(key=lambda entry: entry["source"])
    media = []
    for entry in found:
        source = entry["source"]
        sampling = _sampling(run, doc, source) if Path(source).is_file() else {"start": 0.0, "end": None}
        video_key = hashlib.sha1(os.path.abspath(source).encode()).hexdigest()[:16]
        directory = Path(root).expanduser() / fingerprint if root else None
        target = None
        if directory and "num_frames" not in sampling:
            key = video_key
            if sampling["start"] != 0.0 or sampling["end"] is not None:
                bounds = json.dumps([float(sampling["start"]), sampling["end"]])
                key += "_" + hashlib.sha256(bounds.encode()).hexdigest()[:16]
            interval = directory / f"{key}.safetensors"
            whole = directory / f"{video_key}.safetensors"
            target = interval if interval.is_file() else whole if whole.is_file() else None
        media.append({
            "source": source, "path": str(target.resolve()) if target else None,
            "source_available": Path(source).is_file(), "sampling": sampling,
            "cache_sampling": sampling if target and target == interval else {"start": 0.0, "end": None},
            "codec": run["codec"],
        })
    return media


def _sampling(run, doc, source):
    import av

    task = run.get("task", "")
    stop = None
    if task.startswith("ovo_"):
        with av.open(source) as container:
            stop = float(container.duration or 0) / av.time_base
    elif doc.get("time_stamp") and task in ("real_time_visual_understanding", "sequential_question_answering", "contextual_understanding", "omni_source_understanding"):
        stop = sum(float(part) * 60**index for index, part in enumerate(reversed(str(doc["time_stamp"]).split(":"))))
    start = 0.0
    end = stop
    if end is not None:
        with av.open(source) as container:
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration is not None else float(container.duration or 0) / av.time_base
        stop = min(stop, duration)
        end = None if stop == duration else stop
    recent = run.get("recent_video") or {}
    if recent.get("enabled") and stop is not None and task != "sequential_question_answering":
        return {"start": max(start, stop - float(recent.get("seconds", 1))), "end": stop,
                "num_frames": int(recent.get("frames", 4)), "sample_fps": recent.get("fps")}
    return {"start": start, "end": end}


def sample_detail(body):
    columns = []
    for run in _selected(body):
        path = run["samples"].get(body["task"])
        sample = _samples(path).get(body["key"]) if path else None
        run["task"] = body["task"]
        media = _media_entries(run, sample.get("doc", {}), body.get("cache_root")) if sample else []
        for entry in media:
            entry["annotation"] = video_annotation(sample, entry["source"])
        columns.append({
            **{key: run[key] for key in ("id", "model", "date", "codec", "codec_yaml", "recent_video")},
            "cache_root": body.get("cache_root") or run["cache_root"],
            "codec_fingerprint": _codec_fingerprint(run["codec"]),
            "sample": sample,
            "view": _sample_view(sample) if sample else None,
            "media": media,
        })
    return {"columns": columns}


def video_annotation(sample, source):
    view = _sample_view(sample)
    matching = next((r for r in view["rounds"] if r.get("clip") == Path(source).name), None)
    if matching:
        return {key: matching[key] for key in ("question", "reference", "response")}
    annotation = {key: view[key] for key in ("question", "reference", "response")}
    proactive = sample.get("streamingbench_proactive")
    if proactive:
        annotation["events"] = [
            {"time": float(turn["time"]), "response": turn["content"]}
            for turn in proactive.get("dialog_history", []) if turn.get("role") == "assistant"
        ]
    elif view["rounds"]:
        annotation["events"] = [
            {"time": float(turn.get("time") or 0), **{key: turn[key] for key in ("question", "reference", "response")}}
            for turn in view["rounds"]
        ]
    return annotation


def cache_metadata(path):
    from safetensors import safe_open

    with safe_open(path, framework="np") as handle:
        required = {"patches", "patch_positions", "frame_pts", "frame_patch_counts", "source_grid_hw"}
        if not required <= set(handle.keys()):
            raise ValueError(f"incomplete codec cache: {path}")
        metadata = handle.metadata() or {}
        pts = handle.get_tensor("frame_pts").tolist()
        counts = handle.get_tensor("frame_patch_counts").tolist()
        grids = handle.get_tensor("source_grid_hw").tolist()
        patch_size = handle.get_slice("patches").get_shape()[-1]
        audio_shape = handle.get_slice("audio_waveform").get_shape() if "audio_waveform" in set(handle.keys()) else [0]
    windows = max(math.ceil(audio_shape[0] / 16000), math.floor(max(pts)) + 1 if pts else 0)
    seconds = [{"second": second, "frames": []} for second in range(windows)]
    for index, (timestamp, count, grid) in enumerate(zip(pts, counts, grids)):
        seconds[max(0, int(timestamp))]["frames"].append({
            "index": index, "pts": timestamp, "patches": count, "grid_hw": grid,
        })
    return {
        "seconds": seconds,
        "num_frames": len(counts),
        "num_patches": sum(counts),
        "patch_size": patch_size,
        "audio_duration": audio_shape[0] / 16000,
        "codec_fingerprint": metadata.get("codec_fingerprint"),
        "source": metadata.get("source_path"),
    }


def _prepare_preview(body):
    import numpy as np
    from safetensors import safe_open

    entry = body["media"]
    mode = body.get("mode", "cache")
    if mode not in ("cache", "online"):
        raise ValueError("preview mode must be cache or online")
    path = entry.get("path") if mode == "cache" else None
    if mode == "cache" and (not path or not Path(path).is_file()):
        raise FileNotFoundError("No codec cache for this clip; select online generation.")
    merge = entry["codec"].get("mode") == "merge"
    regions_path = None
    if path:
        with safe_open(path, framework="np") as handle:
            if "merge_regions" in set(handle.keys()):
                regions_path = path
    if not path or (merge and regions_path is None):
        source = Path(entry["source"])
        if not source.is_file():
            raise FileNotFoundError(f"Source video unavailable: {source}")
        stat = source.stat()
        sampling = entry["sampling"]
        if path:
            with safe_open(path, framework="np") as cached:
                saved = cached.metadata() or {}
            sampling = entry.get("cache_sampling", sampling)
            if "video_start" in saved:
                sampling = {"start": float(saved["video_start"]), "end": None if saved.get("video_end", "None") == "None" else float(saved["video_end"])}
        key = hashlib.sha256(json.dumps([2, str(source), stat.st_mtime_ns, stat.st_size,
            entry["codec"], sampling], sort_keys=True).encode()).hexdigest()
        with _GENERATE_LOCK:
            generated = _GENERATED.get(key)
            if generated is None:
                generated = str(Path(_GENERATED_DIRECTORY.name) / f"{key}.safetensors")
                request = {**entry, "sampling": sampling, "output": generated}
                python = Path(__file__).resolve().parents[1] / ".venv-eval/bin/python"
                process = subprocess.run(
                    [str(python), str(Path(__file__).with_name("eval_preview.py"))],
                    input=json.dumps(request), capture_output=True, text=True, check=False,
                )
                if process.returncode:
                    raise RuntimeError((process.stderr or process.stdout)[-4000:])
                _GENERATED[key] = generated
        if path:
            with safe_open(path, framework="np") as cached, safe_open(generated, framework="np") as fresh:
                aligned = (
                    cached.get_tensor("frame_pts").shape == fresh.get_tensor("frame_pts").shape
                    and np.allclose(cached.get_tensor("frame_pts"), fresh.get_tensor("frame_pts"), atol=1e-4, rtol=0)
                    and np.array_equal(cached.get_tensor("patch_positions"), fresh.get_tensor("patch_positions"))
                    and np.array_equal(cached.get_tensor("frame_patch_counts"), fresh.get_tensor("frame_patch_counts"))
                )
            if not aligned:
                raise ValueError("Cached tiles do not match regions generated with this run's configuration. Use online generation to preview the configured sampling.")
        else:
            path = generated
        regions_path = generated if merge else None
    return {**cache_metadata(path), "path": path, "regions_path": regions_path,
            "source": entry["source"], "mode": mode, "codec_mode": entry["codec"].get("mode", "select")}


def prepare_preview(body):
    try:
        return _prepare_preview(body)
    except (OSError, ValueError, RuntimeError) as error:
        entry = body["media"]
        path = entry.get("path")
        if body.get("mode", "cache") != "cache" or not path or not Path(path).is_file():
            raise
        return {**cache_metadata(path), "path": path, "regions_path": None,
                "source": entry["source"], "mode": "cache",
                "codec_mode": entry["codec"].get("mode", "select"),
                "regions_error": str(error)}


def prepare_video(body):
    from safetensors import safe_open
    from visualization.preview_video import render_cache_video

    entry = body["media"]
    source = Path(entry["source"])
    stat = source.stat()
    key = hashlib.sha256(json.dumps([3, str(source), stat.st_mtime_ns, stat.st_size,
                                    entry["codec"], entry["sampling"], entry.get("annotation")], sort_keys=True).encode()).hexdigest()
    with _LOCK:
        if key in _VIDEOS:
            return _VIDEOS[key]
        video_lock = _VIDEO_LOCKS.setdefault(key, threading.Lock())
    started = time.perf_counter()
    path = entry.get("path")
    sampling = entry["sampling"]
    if path and Path(path).is_file():
        with safe_open(path, framework="np") as handle:
            metadata = handle.metadata() or {}
        saved_start = float(metadata.get("video_start", 0.0))
        saved_end = metadata.get("video_end", "None")
        saved_end = None if saved_end == "None" else float(saved_end)
        matches = (
            metadata.get("codec_fingerprint") == _codec_fingerprint(entry["codec"])
            and os.path.abspath(metadata.get("source_path", "")) == str(source.absolute())
            and saved_start == float(sampling.get("start", 0.0))
            and saved_end == sampling.get("end")
            and "num_frames" not in sampling
            and sampling.get("sample_fps") is None
        )
        if not matches:
            path = None
    else:
        path = None
    prepared = _prepare_preview({"media": {**entry, "path": path}, "mode": "cache" if path else "online"})
    codec_seconds = time.perf_counter() - started
    with video_lock:
        if key not in _VIDEOS:
            prefix = Path(_GENERATED_DIRECTORY.name) / key
            started = time.perf_counter()
            start = float(sampling.get("start", 0.0))
            stop = sampling.get("end")
            _VIDEOS[key] = render_cache_video(
                prepared["path"], str(source), str(prefix) + ".mp4", mode=prepared["codec_mode"],
                regions_path=prepared["regions_path"], start=start,
                duration=float(stop) - start if stop is not None else None,
                annotation=entry.get("annotation"),
            )
            _VIDEOS[key]["timings"] = {"codec": codec_seconds, "video": time.perf_counter() - started}
        return _VIDEOS[key]


def _iter_original_frames(source, timestamps, sizes):
    import av
    from PIL import Image

    with av.open(source) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate)
        origin = stream.start_time or 0
        decoded = None
        frame = None
        previous = None
        for timestamp, size in zip(timestamps, sizes):
            target = round(float(timestamp) * rate)
            if previous is None or timestamp < previous or timestamp - previous > 2.0:
                container.seek(max(0, int(float(timestamp) / stream.time_base) + origin), stream=stream, backward=True)
                decoded = iter(container.decode(stream))
                frame = None
            while True:
                if frame is None:
                    frame = next(decoded, None)
                if frame is None:
                    raise ValueError(f"Source video has no frame at {timestamp:.3f}s")
                if round(float((frame.pts - origin) * stream.time_base) * rate) >= target:
                    break
                frame = None
            yield frame.to_image().resize(size, Image.Resampling.BILINEAR)
            previous = timestamp


def _original_frames(source, timestamps, sizes):
    return list(_iter_original_frames(source, timestamps, sizes))


def cache_preview(path, second, side=384, *, variant="codec", regions_path=None, source=None):
    import numpy as np
    from PIL import Image
    from safetensors import safe_open

    stat = Path(path).stat()
    if variant not in ("codec", "upsample", "original"):
        raise ValueError("unknown frame view")
    source_stat = Path(source).stat() if source and variant == "original" else None
    key = (path, stat.st_mtime_ns, stat.st_size, second, side, variant, regions_path,
           source, source_stat.st_mtime_ns if source_stat else None)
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
        selected = np.flatnonzero((pts >= second) & (pts < second + 1))
        regions = None
        if regions_path and variant == "upsample":
            with safe_open(regions_path, framework="np") as region_file:
                regions = region_file.get_tensor("merge_regions")
        if variant == "upsample" and regions is None:
            raise ValueError("Merge regions are required to upsample pooled tiles")
        if variant == "original":
            source = source or (handle.metadata() or {}).get("source_path")
            if not source or not Path(source).is_file():
                raise FileNotFoundError(f"Source video unavailable: {source}")
            patch_size = handle.get_slice("patches").get_shape()[-1]
            sizes = [(int(grids[index][1]) * patch_size, int(grids[index][0]) * patch_size) for index in selected]
            images = _original_frames(source, pts[selected], sizes)
        for index in selected if variant != "original" else []:
            start, end = int(offsets[index]), int(offsets[index + 1])
            patches = handle.get_slice("patches")[start:end]
            positions = handle.get_slice("patch_positions")[start:end]
            patch_size = handle.get_slice("patches").get_shape()[-1]
            h, w = (int(n) for n in grids[index])
            canvas = np.full((h * patch_size, w * patch_size, 3), 20, dtype=np.uint8)
            if variant == "upsample" and regions is not None:
                patch_map = {(int(row), int(col)): patch for patch, (_, row, col) in zip(patches, positions)}
                for _, row, col, y, x, height, width in regions[regions[:, 0] == index]:
                    tile = np.zeros((patch_size * 2, patch_size * 2, 3), dtype=np.uint8)
                    for dh in range(2):
                        for dw in range(2):
                            patch = patch_map[(int(row) + dh, int(col) + dw)]
                            if patch.ndim == 4:
                                patch = patch[0]
                            tile[dh*patch_size:(dh+1)*patch_size, dw*patch_size:(dw+1)*patch_size] = patch.transpose(1, 2, 0)
                    restored = Image.fromarray(tile).resize((int(width), int(height)), Image.Resampling.BILINEAR)
                    canvas[int(y):int(y+height), int(x):int(x+width)] = np.asarray(restored)
            else:
                for patch, (_, row, col) in zip(patches, positions):
                    if patch.ndim == 4:
                        patch = patch[0]
                    y, x = int(row) * patch_size, int(col) * patch_size
                    canvas[y:y + patch_size, x:x + patch_size] = patch.transpose(1, 2, 0).clip(0, 255).astype(np.uint8)
            image = Image.fromarray(canvas)
            images.append(image)
    if not images:
        raise ValueError(f"no cached frames in second {second}")
    for image in images:
        image.thumbnail((side, side))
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
