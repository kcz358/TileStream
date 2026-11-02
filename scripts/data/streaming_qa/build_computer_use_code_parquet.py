"""Build experimental high-level JavaScript action labels from CAD and PSAI."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
import json
import math
from pathlib import Path
from urllib.parse import unquote

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
import yaml

from build_computer_use_actions_parquet import (
    Actions, SCHEMA, convert_cad, convert_psai, text_message,
)


PROMPT = (
    "Describe recorded computer interactions as executable JavaScript using await app "
    "calls, without markdown or explanation. Coordinates in these training labels are "
    "absolute screen positions normalized to integers from 0 to 1000; the execution "
    "adapter must convert them to its coordinate space. Available calls: "
    "app.click([x,y],options), app.drag([x1,y1],[x2,y2]), "
    "app.scroll([x,y],direction,amount), app.pressKey(keyOrChord), app.typeText(text). "
    "click options can include mouseButton, clickCount, key, and durationMs. "
    "Default clicks use the left button; durationMs is included for holds of at least "
    "500 ms. A drag is one left-button gesture summarized by its endpoints. "
    "scroll directions are up, down, left, right and amount preserves the source "
    "scroll magnitude, without claiming calibration to UI scroll units. Chords join "
    "ctrl, shift, alt, or super and a key with +. Preserve text case and punctuation. "
    "Output void 0; in seconds without a supported high-level action. "
    "Actions are reported once in the second where they finish; an action may start "
    "in an earlier observation. Calls are ordered by their source start times. "
    "Continuous cursor motion, exact within-second delays, short click hold times, "
    "and exact drag paths are not reproduced."
)
MODIFIERS = {
    "SHIFT": "shift", "LSHIFT": "shift", "RSHIFT": "shift",
    "CTRL": "ctrl", "LCTRL": "ctrl", "RCTRL": "ctrl",
    "ALT": "alt", "LALT": "alt", "RALT": "alt",
    "LWIN": "super", "RWIN": "super", "SUPER": "super",
}
KEYS = {
    "BACKSPACE": "backspace", "TAB": "tab", "ENTER": "enter", "ESCAPE": "escape",
    "SPACE": "space", "DELETE": "delete", "INSERT": "insert", "HOME": "home",
    "END": "end", "PGUP": "pageup", "PGDN": "pagedown", "LEFT": "left",
    "RIGHT": "right", "UP": "up", "DOWN": "down", "CAPSLOCK": "capslock",
    "NUMLOCK": "numlock", "SCROLLLOCK": "scrolllock", "PRINTSCREEN": "printscreen",
    "PAUSE": "pause", "MENU": "menu", "COMMA": ",", "PERIOD": ".",
    "SEMICOLON": ";", "QUOTE": "'", "SLASH": "/", "BACKSLASH": "\\",
    "MINUS": "-", "EQUAL": "=", "BACKQUOTE": "`", "LBRACKET": "[",
    "RBRACKET": "]",
}
BUTTONS = {"L": "left", "R": "right", "M": "middle", "X1": "back", "X2": "forward"}
MODIFIER_ORDER = ("ctrl", "shift", "alt", "super")
TOKENIZER_PATH = (
    "/frankweiliu/kckczhang/output/"
    "aero_realtime_stream_qwen3_5_unfrizlm_v8_merge_256frames_2600steps/tokenizer.json"
)


def call(method, *args):
    arguments = ",".join(json.dumps(a, ensure_ascii=False, separators=(",", ":")) for a in args)
    return f"await app.{method}({arguments});"


@dataclass
class Operation:
    start: float
    end: float
    method: str
    args: list

    def code(self):
        return call(self.method, *self.args)


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(TOKENIZER_PATH)


def token_histogram(texts):
    counts = Counter()
    for start in range(0, len(texts), 512):
        counts.update(len(e.ids) for e in tokenizer().encode_batch(
            texts[start:start + 512], add_special_tokens=False,
        ))
    return counts


class CodeActions(Actions):
    def __init__(self, duration, width, height):
        super().__init__(duration, width, height)
        self.pending_mouse = {}
        self.held_keys = set()
        self.modifiers = set()
        self.cad_mask = 0
        self.operations = []
        self.code_stats = Counter()
        self.token_stats = {"raw": Counter(), "code": Counter(), "active_code": Counter()}

    def cad_frame(self, frame):
        for event in frame["events"]:
            if event["type"] == "active_app":
                timestamp = float(event["video_t_ms"]) / 1000
                self.operations.append(Operation(timestamp, timestamp, "barrier", []))
        super().cad_frame(frame)

    def psai_event(self, event, start):
        if event.get("action") == "window_focus":
            timestamp = float(event["time_stamp"]) - start
            self.operations.append(Operation(timestamp, timestamp, "barrier", []))
        super().psai_event(event, start)

    def reject(self, start, end, reason):
        self.code_stats[f"excluded_{reason}"] += 1
        first = max(0, math.floor(start + 1e-7))
        last = min(self.seconds - 1, math.floor(end + 1e-7))
        self.invalid.update(range(first, last + 1))

    def current_modifiers(self, event):
        if "type" in event:
            mask = int(event.get("modifiers", self.cad_mask))
            if mask & ~3:
                return None
            return tuple(m for bit, m in ((2, "ctrl"), (1, "shift")) if mask & bit)
        return tuple(m for m in MODIFIER_ORDER if m in self.modifiers)

    def emit(self, timestamp, mouse, key, position, event=None):
        super().emit(timestamp, mouse, key, position, event)
        if not 0 <= timestamp < self.seconds or self.masked or event is None:
            return
        if mouse != "none":
            self.mouse(timestamp, mouse, position, event)
        elif key != "none":
            self.keyboard(timestamp, key, event)

    def mouse(self, timestamp, mouse, position, event):
        if mouse in ("move",) or mouse.startswith("drag:"):
            for gesture in self.pending_mouse.values():
                if gesture["points"][-1] != position:
                    gesture["points"].append(position)
            self.code_stats["cursor_samples_absorbed"] += 1
            return
        if mouse.startswith("down:"):
            button = mouse.split(":", 1)[1]
            if button in self.pending_mouse:
                previous = self.pending_mouse.pop(button)
                self.reject(previous["start"], timestamp, "unmatched_mouse_down")
            modifiers = self.current_modifiers(event)
            self.pending_mouse[button] = {
                "start": timestamp, "points": [position], "modifiers": modifiers,
                "interleaved": bool(self.pending_mouse),
            }
            for other, gesture in self.pending_mouse.items():
                if other != button:
                    gesture["interleaved"] = True
            return
        if mouse.startswith("up:"):
            button = mouse.split(":", 1)[1]
            gesture = self.pending_mouse.pop(button, None)
            if gesture is None:
                self.code_stats["unmatched_mouse_releases"] += 1
                self.reject(timestamp, timestamp, "unmatched_mouse_release")
                return
            start = gesture["start"]
            points = gesture["points"] + [position]
            modifiers = gesture["modifiers"]
            if (gesture["interleaved"] or modifiers is None or timestamp - start > 10
                    or any(p is None for p in points)):
                self.reject(start, timestamp, "unsupported_mouse_gesture")
                return
            origin = points[0]
            moved = max(math.dist(origin, p) for p in points) > 3
            if moved:
                if button != "L" or modifiers or math.dist(origin, position) <= 3:
                    self.reject(start, timestamp, "unsupported_drag")
                    return
                self.operations.append(Operation(start, timestamp, "drag", [list(origin), list(position)]))
                self.code_stats["drag_pairs"] += 1
            else:
                options = {}
                if button != "L":
                    if button not in ("R", "M"):
                        self.reject(start, timestamp, "unsupported_mouse_button")
                        return
                    options["mouseButton"] = BUTTONS[button]
                if modifiers:
                    options["key"] = "+".join(modifiers)
                duration_ms = round((timestamp - start) * 1000)
                if duration_ms >= 500:
                    options["durationMs"] = duration_ms
                args = [list(origin)] + ([options] if options else [])
                self.operations.append(Operation(start, timestamp, "click", args))
                self.code_stats["click_pairs"] += 1
                self.code_stats["long_click_holds"] += duration_ms >= 500
                self.code_stats["clicks_crossing_seconds"] += int(start) != int(timestamp)
            return
        if mouse.startswith("scroll:"):
            for gesture in self.pending_mouse.values():
                gesture["interleaved"] = True
            modifiers = self.current_modifiers(event)
            if modifiers is None or modifiers:
                self.reject(timestamp, timestamp, "modified_scroll")
                return
            _, dx, dy = mouse.split(":")
            for axis, delta in (("horizontal", float(dx)), ("vertical", float(dy))):
                if not delta:
                    continue
                direction = (("right" if delta > 0 else "left") if axis == "horizontal"
                             else ("down" if delta > 0 else "up"))
                amount = abs(delta)
                if amount.is_integer():
                    amount = int(amount)
                self.operations.append(Operation(timestamp, timestamp, "scroll", [list(position), direction, amount]))

    def keyboard(self, timestamp, key, event):
        for gesture in self.pending_mouse.values():
            gesture["interleaved"] = True
        if key.startswith("mods:"):
            self.cad_mask = int(event["modifiers"])
            return
        name = unquote(key.split(":", 1)[1].split("@", 1)[0])
        raw_name = event.get("name", "")
        if ("type" not in event and "ctrl" in self.modifiers
                and isinstance(raw_name, str) and len(raw_name) == 1
                and 1 <= ord(raw_name) <= 26):
            name = chr(ord(raw_name) + 64)
            self.code_stats["control_characters_decoded"] += 1
        down = key.startswith("down:")
        if name in MODIFIERS:
            modifier = MODIFIERS[name]
            if down:
                self.held_keys.add(name)
            else:
                self.held_keys.discard(name)
            self.modifiers = {MODIFIERS[k] for k in self.held_keys if k in MODIFIERS}
            self.code_stats["modifier_events_absorbed"] += 1
            return
        if down:
            self.held_keys.add(name)
        else:
            if name in self.held_keys:
                self.held_keys.discard(name)
                self.code_stats["matched_key_releases_absorbed"] += 1
                return
            if "type" in event:
                self.code_stats["unmatched_cad_key_releases"] += 1
                self.reject(timestamp, timestamp, "unmatched_cad_key_release")
                return
            self.code_stats["psai_release_only_keys"] += 1
        modifiers = self.current_modifiers(event)
        if modifiers is None:
            self.reject(timestamp, timestamp, "unknown_modifier_mask")
            return
        if "type" in event:
            character = event.get("characters", "")
            self.cad_mask = int(event.get("modifiers", self.cad_mask))
        else:
            character = event.get("name", "")
        if len(character) == 1 and character.isprintable() and not set(modifiers) - {"shift"}:
            if "type" in event or not modifiers:
                self.operations.append(Operation(timestamp, timestamp, "character", [character]))
                return
        app_key = KEYS.get(name)
        if app_key is None and (len(name) == 1 or name.startswith("NUMPAD")
                                or (name.startswith("F") and name[1:].isdigit())):
            app_key = name.lower()
        if app_key is None or app_key == "+" or not app_key.isprintable():
            self.reject(timestamp, timestamp, "unsupported_key_name")
            return
        self.operations.append(Operation(timestamp, timestamp, "pressKey", ["+".join((*modifiers, app_key))]))

    def merged_operations(self):
        for gesture in self.pending_mouse.values():
            self.reject(gesture["start"], self.seconds - 1, "unfinished_mouse_gesture")
        clean = []
        for op in sorted(self.operations, key=lambda op: (op.start, op.end)):
            if op.method == "barrier":
                clean.append(op)
                continue
            first, last = int(op.start), int(op.end)
            if any(s in self.invalid for s in range(first, last + 1)):
                self.code_stats["operations_in_invalid_seconds"] += 1
                continue
            previous = clean[-1] if clean else None
            same_second = previous is not None and int(previous.end) == int(op.end)
            close = same_second and 0 <= op.start - previous.end <= .35
            if close and op.method == previous.method == "character":
                previous.args[0] += op.args[0]
                previous.end = op.end
                self.code_stats["text_characters_merged"] += 1
            elif close and op.method == previous.method == "scroll" and op.args[1] == previous.args[1]:
                if math.dist(op.args[0], previous.args[0]) <= 10:
                    previous.args[2] += op.args[2]
                    previous.end = op.end
                    self.code_stats["scroll_events_merged"] += 1
                else:
                    clean.append(op)
            elif (close and op.method == previous.method == "click"
                  and len(op.args) == len(previous.args) == 1
                  and math.dist(op.args[0], previous.args[0]) <= 3):
                previous.args.append({"clickCount": 2})
                previous.end = op.end
                self.code_stats["double_clicks_merged"] += 1
            else:
                clean.append(op)
        for op in clean:
            if op.method == "character":
                if op.args[0] == " ":
                    op.method, op.args = "pressKey", ["space"]
                else:
                    op.method = "typeText"
        return [op for op in clean if op.method != "barrier"]

    def rows(self, source, identity, video, goal, clip_seconds):
        operations = self.merged_operations()
        grouped = [[] for _ in range(self.seconds)]
        for op in operations:
            grouped[int(op.end)].append(op)
        rows = []
        second = 0
        raw_texts, code_texts, active_texts = [], [], []
        while second < self.seconds:
            if second in self.invalid:
                second += 1
                continue
            first = second
            while second < self.seconds and second not in self.invalid and second - first < clip_seconds:
                second += 1
            selected = [op for bucket in grouped[first:second] for op in bucket]
            if not selected:
                self.code_stats["clips_without_high_level_actions"] += 1
                self.code_stats["seconds_without_high_level_clips"] += second - first
                continue
            start = min(first, min(int(op.start) for op in selected))
            messages = [text_message("system", PROMPT, None), {
                "role": "user", "time": None,
                "content": [{"type": "video_url", "text": None, "video_url": {
                    "url": video, "video_start": float(start), "video_end": float(second),
                }}],
            }, text_message("user", goal or "Describe the recorded computer interactions.", 0.0)]
            for index in range(first, second):
                text = "".join(op.code() for op in grouped[index]) or "void 0;"
                messages.append(text_message("assistant", text, float(index - start)))
                code_texts.append(text)
                raw_texts.append(";".join(e[1] for e in sorted(self.buckets[index])) or "none,none,null,null")
                if grouped[index]:
                    active_texts.append(text)
                self.code_stats["high_level_operations"] += len(grouped[index])
                self.code_stats["active_seconds"] += bool(grouped[index])
                self.code_stats.update(f"calls_{op.method}" for op in grouped[index])
            rows.append({
                "id": f"{source}-code-{identity}-{first}-{second}", "realtime": True,
                "duration": float(second - start), "user_audio": None,
                "messages": json.dumps(messages, ensure_ascii=False, separators=(",", ":")),
            })
            self.code_stats["context_seconds"] += first - start
            self.code_stats["retained_seconds"] += second - first
            self.code_stats["video_seconds"] += second - start
        self.stats["rows"] = len(rows)
        self.stats["invalid_seconds"] = len(self.invalid)
        self.stats["full_source_seconds"] = self.seconds
        self.token_stats["raw"] = token_histogram(raw_texts)
        self.token_stats["code"] = token_histogram(code_texts)
        self.token_stats["active_code"] = token_histogram(active_texts)
        self.stats.update({f"code_{k}": v for k, v in self.code_stats.items()})
        for name, histogram in self.token_stats.items():
            self.stats.update({f"tokens_{name}_{length}": count for length, count in histogram.items()})
        return rows


def token_summary(histogram):
    total = sum(histogram.values())
    if not total:
        return {"seconds": 0}
    items = sorted(histogram.items())
    quantiles = {}
    for label, q in (("p50", .5), ("p90", .9), ("p99", .99), ("max", 1)):
        cumulative = 0
        for length, count in items:
            cumulative += count
            if cumulative >= q * total:
                quantiles[label] = length
                break
    token_total = sum(length * count for length, count in items)
    return {"seconds": total, "tokens": token_total, "mean": round(token_total / total, 3),
            "over50_fraction": round(sum(c for n, c in items if n > 50) / total, 4), **quantiles}


def build(args):
    if args.workers <= 0 or args.clip_seconds <= 0 or args.limit < 0:
        raise ValueError("Invalid conversion settings")
    if len(args.sources) != len(set(args.sources)):
        raise ValueError("Repeated dataset source")
    global TOKENIZER_PATH
    TOKENIZER_PATH = str(args.tokenizer.resolve())
    if not Path(TOKENIZER_PATH).is_file():
        raise FileNotFoundError(TOKENIZER_PATH)
    tokenizer.cache_clear()
    roots = {s: (args.cad_root if s == "cad" else args.psai_root).resolve() for s in args.sources}
    outputs = {s: (args.output_dir.resolve() if args.output_dir else root / "parquet")
               / f"{s}_actions_code.parquet" for s, root in roots.items()}
    for path in outputs.values():
        for artifact in (path, path.with_suffix(".yaml"), path.with_suffix(".stats.json")):
            if artifact.exists():
                raise FileExistsError(f"Refusing to overwrite {artifact}")
    datasets = []
    for source, root in roots.items():
        duplicates = 0
        if source == "cad":
            tasks = sorted(str(p.parent.relative_to(root)) for p in root.glob("*/*/metadata.json"))
            convert = partial(convert_cad, action_class=CodeActions)
        else:
            records = {}
            for p in sorted((root / "data").glob("*.parquet")):
                for record in pq.read_table(p, columns=[
                    "unique_data_id", "task_name", "metadata", "events", "video_file",
                ]).to_pylist():
                    if record["unique_data_id"] in records:
                        duplicates += 1
                    else:
                        records[record["unique_data_id"]] = record
            tasks = list(records.values())
            convert = partial(convert_psai, action_class=CodeActions)
        if args.limit:
            tasks = tasks[:args.limit]
        if not tasks:
            raise ValueError(f"No tasks in {root}")
        output = outputs[source]
        output.parent.mkdir(parents=True, exist_ok=True)
        counts = Counter()
        histograms = {"raw": Counter(), "code": Counter(), "active_code": Counter()}
        task_reports = []
        jobs = ((str(root), task, args.clip_seconds) for task in tasks)
        with output.open("xb") as handle, pq.ParquetWriter(handle, SCHEMA, compression="zstd") as writer:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for ordinal, (rows, report) in enumerate(pool.map(convert, jobs, chunksize=1), 1):
                    task_reports.append(report)
                    if "error" in report:
                        counts["skipped_tasks"] += 1
                    else:
                        task_counts = report["counts"]
                        for key in list(task_counts):
                            if key.startswith("tokens_"):
                                name, length = key[7:].rsplit("_", 1)
                                histograms[name][int(length)] += task_counts.pop(key)
                        counts.update(task_counts)
                        counts["converted_tasks"] += bool(rows)
                    if rows:
                        writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                    if ordinal % 25 == 0 or ordinal == len(tasks):
                        print(json.dumps({"source": source, "tasks": f"{ordinal}/{len(tasks)}",
                                          "rows": counts["rows"], "code_hours": round(
                                              counts["code_retained_seconds"] / 3600, 3)}), flush=True)
        dataset = {"path": str(output), "data_folder": str(root), "data_type": "parquet"}
        datasets.append(dataset)
        summary = {name: token_summary(h) for name, h in histograms.items()}
        with output.with_suffix(".yaml").open("x") as handle:
            yaml.safe_dump({"datasets": [dataset]}, handle, sort_keys=False)
        with output.with_suffix(".stats.json").open("x") as handle:
            json.dump({
                "datasets": [dataset], "counts": dict(counts), "tokens_per_second": summary,
                "tokenizer": TOKENIZER_PATH, "duplicate_tasks_removed": duplicates,
                "rules": {
                    "format": "JavaScript app calls; void 0; for no supported action",
                    "coordinate_space": "0-1000 absolute; runtime adapter required",
                    "schedule": "completion second; extra media context includes gesture start",
                    "gesture_pairing": "same button; reject interleaved or unfinished gestures",
                    "click": "movement <=3 normalized units; durationMs only for holds >=500ms",
                    "double_click": "adjacent unmodified left clicks within 350ms in one completion second",
                    "drag": "left button, no modifiers, endpoints only; maximum duration 10s",
                    "text": "consecutive printable keys within 350ms and the same second; preserve raw case",
                    "psai_release_only": "infer a high-level key action at the observed release time",
                    "psai_control_characters": "decode Ctrl+A-Z control codes while Ctrl is held",
                    "cad_modifiers": "only verified shift=1 and ctrl=2 bits; exclude other masks",
                    "scroll": "combine adjacent same-direction events; source magnitude is not UI-calibrated",
                    "omitted": "cursor-only movement, key-up events, subsecond delays, exact drag trajectory",
                    "filtering": "invalid source/action seconds excluded; no token truncation",
                    "baseline": "raw mkxy re-encoded on the same retained labeled seconds",
                    "runtime_validation": "mock API only; no real desktop execution",
                }, "tasks": task_reports,
            }, handle, ensure_ascii=False, indent=2)
        print(json.dumps({"source": source, "rows": counts["rows"], "tokens_per_second": summary}), flush=True)
    print(yaml.safe_dump({"datasets": datasets}, sort_keys=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", choices=("cad", "psai"), nargs="+", default=["cad", "psai"])
    parser.add_argument("--cad-root", type=Path, default=Path("/frankweiliu/kckczhang/data/cad-1000-hours"))
    parser.add_argument("--psai-root", type=Path, default=Path("/frankweiliu/kckczhang/data/computer-use-data-psai"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=Path(TOKENIZER_PATH))
    parser.add_argument("--clip-seconds", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    build(parser.parse_args())
