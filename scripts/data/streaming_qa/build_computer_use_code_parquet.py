"""Build merged JavaScript computer-use actions from CAD and PSAI."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from build_computer_use_actions_parquet import (
    SCHEMA,
    decode_json,
    key_name,
    probe_video,
    text_message,
)
from tokenizers import Tokenizer

PROMPT = (
    "Operate the computer to complete the user's request. Output executable JavaScript "
    "using await app calls, without markdown or explanation. Calls: app.click([x,y],options), "
    "app.drag([x1,y1],[x2,y2],options), app.scroll([x,y],direction,amount,options), "
    "app.pressKey(keyOrChord,options), app.typeText(text). Coordinates are normalized "
    "to 0-1000 from the screen's top-left. Options are optional: mouseButton selects "
    "left, middle, right, back or forward; key specifies held modifiers; modifiers "
    "specifies a native modifier mask; durationMs specifies a hold; clickCount specifies "
    "repeated clicks; repeat specifies repeated key presses; path specifies drag waypoints. Scroll directions are up, down, "
    "left or right. Join keys with + for chords. For overlapping inputs use "
    "app.mouseDown([x,y],options), app.mouseMove([x,y]), app.mouseUp([x,y],options), "
    "app.keyDown(key), app.keyUp(key). Output void 0; when no action is needed."
)
TOKENIZER_PATH = (
    "/frankweiliu/kckczhang/output/"
    "aero_realtime_stream_qwen3_5_unfrizlm_v8_merge_256frames_2600steps/tokenizer.json"
)
MODIFIERS = {
    "SHIFT": "shift", "LSHIFT": "shift", "RSHIFT": "shift",
    "CTRL": "ctrl", "LCTRL": "ctrl", "RCTRL": "ctrl",
    "ALT": "alt", "LALT": "alt", "RALT": "alt",
    "LWIN": "super", "RWIN": "super", "SUPER": "super",
    "ALT_GR": "altgr",
}
KEYS = {
    "BACKSPACE": "backspace", "TAB": "tab", "ENTER": "enter", "ESCAPE": "escape",
    "SPACE": "space", "DELETE": "delete", "INSERT": "insert", "HOME": "home", "END": "end",
    "PGUP": "pageup", "PGDN": "pagedown", "LEFT": "left", "RIGHT": "right", "UP": "up",
    "DOWN": "down", "CAPSLOCK": "capslock", "NUMLOCK": "numlock", "SCROLLLOCK": "scrolllock",
    "PRINTSCREEN": "printscreen", "PAUSE": "pause", "MENU": "menu", "COMMA": "comma",
    "PERIOD": "period", "SEMICOLON": "semicolon", "QUOTE": "apostrophe", "SLASH": "slash",
    "BACKSLASH": "backslash", "MINUS": "minus", "EQUAL": "equal", "BACKQUOTE": "grave",
    "LBRACKET": "bracketleft", "RBRACKET": "bracketright", "+": "plus",
    "CAPS_LOCK": "capslock", "NUM_LOCK": "numlock", "SCROLL_LOCK": "scrolllock",
    "PRINT_SCREEN": "printscreen", "MEDIA_VOLUME_MUTE": "volume_mute",
    "MEDIA_VOLUME_DOWN": "volume_down", "MEDIA_VOLUME_UP": "volume_up",
    "VK_173": "volume_mute", "VK_174": "volume_down", "VK_175": "volume_up",
    "VK_12": "clear", "VK_106": "numpad_multiply", "VK_170": "browser_search",
    "VK_176": "media_next", "VK_177": "media_previous", "VK_179": "media_play_pause",
    "VK_181": "launch_media", "VK_183": "launch_app2",
}


@dataclass
class Operation:
    start: float
    end: float
    method: str
    args: list
    events: list[int] = field(default_factory=list)

    def code(self):
        return f"await app.{self.method}({','.join(dumps(arg) for arg in self.args)});"


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(TOKENIZER_PATH)


class CodeActions:
    def __init__(self, source, duration, screen):
        self.source = source
        self.duration = duration
        self.screen = screen
        self.stats = Counter()
        self.operations = []
        self.pending_mouse = {}
        self.held_keys = {}
        self.modifiers = set()
        self.cad_mask = 0
        self.cursor = None
        self.event_count = 0

    def point(self, event):
        if event.get("x") is None or event.get("y") is None:
            return self.cursor
        screen = self.screen[0]
        x = (event["x"] - screen.get("originX", 0)) * 1000 / screen["width"]
        y = (event["y"] - screen.get("originY", 0)) * 1000 / screen["height"]
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Non-finite cursor position")
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            self.stats["out_of_bounds_samples"] += 1
        return [min(1000, max(0, round(x))), min(1000, max(0, round(y)))]

    def options(self, event):
        if self.source == "cad":
            mask = int(event.get("modifiers", self.cad_mask))
            if mask & ~3:
                return {"modifiers": mask}
            key = "+".join(name for bit, name in ((2, "ctrl"), (1, "shift")) if mask & bit)
        else:
            key = "+".join(name for name in ("ctrl", "shift", "alt", "super", "altgr") if name in self.modifiers)
        return {"key": key} if key else {}

    def operation(self, start, end, method, args, events=()):
        op = Operation(start, end, method, args, list(events))
        self.operations.append(op)
        return op

    def move(self, point):
        if point is None:
            return
        self.cursor = point
        for gesture in self.pending_mouse.values():
            gesture["last"] = point
            distance = math.dist(gesture["origin"], point)
            if distance > gesture["distance"]:
                gesture["distance"] = distance
                gesture["furthest"] = point

    def finish_mouse(self, button, gesture, timestamp, point, events):
        options = dict(gesture["options"])
        if button != "left":
            options["mouseButton"] = button
        origin = gesture["origin"]
        point = point or gesture["last"]
        if gesture["overlap"]:
            self.operation(gesture["start"], gesture["start"], "mouseDown", [origin, options], gesture["events"])
            if point != origin:
                self.operation(timestamp, timestamp, "mouseMove", [point])
            self.operation(timestamp, timestamp, "mouseUp", [point, {"mouseButton": button}], events)
            self.stats["overlapping_gestures"] += 1
            return
        held = round((timestamp - gesture["start"]) * 1000)
        if held >= 500:
            options["durationMs"] = held
        if gesture["distance"] > 3:
            if math.dist(origin, point) <= 3:
                options["path"] = [gesture["furthest"], point]
            args = [origin, point] + ([options] if options else [])
            method = "drag"
        else:
            args = [origin] + ([options] if options else [])
            method = "click"
        self.operation(gesture["start"], timestamp, method, args, [*gesture["events"], *events])

    def mouse(self, event, timestamp, point, event_id):
        button = {"x1": "back", "x2": "forward"}.get(event["button"], event["button"])
        down = event.get("isDown", event.get("pressed"))
        if down:
            if button in self.pending_mouse:
                previous = self.pending_mouse.pop(button)
                self.operation(previous["start"], previous["start"], "mouseDown",
                               [previous["origin"], {"mouseButton": button}], previous["events"])
                self.stats["repeated_mouse_down"] += 1
            for gesture in self.pending_mouse.values():
                gesture["overlap"] = True
            self.pending_mouse[button] = {"start": timestamp, "origin": point, "last": point,
                                          "furthest": point, "distance": 0, "options": self.options(event),
                                          "overlap": bool(self.pending_mouse), "events": [event_id]}
        else:
            gesture = self.pending_mouse.pop(button, None)
            if gesture is None:
                options = self.options(event)
                if button != "left":
                    options["mouseButton"] = button
                self.operation(timestamp, timestamp, "click", [point] + ([options] if options else []), [event_id])
                self.stats["release_only_clicks"] += 1
            else:
                self.finish_mouse(button, gesture, timestamp, point, [event_id])

    def keyboard(self, event, timestamp, event_id):
        raw_name = event.get("name", event.get("characters"))
        if (not raw_name or raw_name == "unknown") and event.get("keyCode") is None:
            self.stats["unnamed_key_events"] += 1
            return
        name = unquote(key_name(raw_name, event.get("keyCode")))
        if name in ("VK_0", "VK_255"):
            self.stats["unnamed_key_events"] += 1
            return
        ctrl_held = "ctrl" in self.modifiers or (
            self.source == "cad" and int(event.get("modifiers", self.cad_mask)) & 2
        )
        if isinstance(raw_name, str) and len(raw_name) == 1 and 1 <= ord(raw_name) <= 26 and ctrl_held:
            name = chr(ord(raw_name) + 64)
        elif raw_name == "\x1c" and ctrl_held:
            name = "BACKSLASH"
        down = event.get("isDown", event.get("action") == "press")
        if name in MODIFIERS:
            modifier = MODIFIERS[name]
            if down:
                self.modifiers.add(modifier)
            else:
                self.modifiers.discard(modifier)
            self.stats["modifier_key_events_absorbed"] += 1
            return
        self.event_count += 1
        if not down and name in self.held_keys:
            op = self.held_keys.pop(name)
            op.events.append(event_id)
            op.end = timestamp
            if op.method == "pressKey" and timestamp - op.start >= .5:
                if len(op.args) == 1:
                    op.args.append({})
                op.args[1]["durationMs"] = round((timestamp - op.start) * 1000)
            self.stats["key_releases_paired"] += 1
            return
        options = self.options(event)
        character = event.get("characters", event.get("macos_raw_chars", event.get("name", ""))) or ""
        if name == "SPACE" and options.get("key", "") in ("", "shift") and "modifiers" not in options:
            character = " "
        printable = bool(character) and character.isprintable() and (
            "characters" in event or "macos_raw_chars" in event or len(character) == 1
        )
        if (printable and "modifiers" not in options
                and options.get("key", "") in ("", "shift")):
            op = self.operation(timestamp, timestamp, "character", [character], [event_id])
        else:
            key = KEYS.get(name, name.lower())
            if options.get("key"):
                key = options.pop("key") + "+" + key
            op = self.operation(timestamp, timestamp, "pressKey", [key] + ([options] if options else []), [event_id])
        if down:
            self.held_keys[name] = op
        else:
            self.stats["release_only_keys"] += 1

    def add(self, event, timestamp_ms):
        kind = event.get("type", event.get("action"))
        if not math.isfinite(timestamp_ms):
            raise ValueError("Input event has a non-finite timestamp")
        if timestamp_ms < 0 or timestamp_ms >= self.duration * 1000:
            self.stats["events_before_video" if timestamp_ms < 0 else "events_after_video"] += 1
            return
        timestamp = timestamp_ms / 1000
        if kind == "screen_config":
            self.screen = event["screens"]
            return
        if kind in ("active_app", "window_focus"):
            self.operation(timestamp, timestamp, "barrier", [])
            return
        if kind == "mouse_delta":
            self.stats["relative_mouse_samples_absorbed"] += 1
            return
        if kind == "modifier_change":
            if self.source == "cad":
                self.cad_mask = int(event["modifiers"])
            else:
                modifier = MODIFIERS.get(unquote(key_name(event["name"])))
                if modifier:
                    if event["state"] == "pressed":
                        self.modifiers.add(modifier)
                    else:
                        self.modifiers.discard(modifier)
            self.stats["modifier_changes_absorbed"] += 1
            return
        if kind not in ("move", "mouse_move", "drag", "click", "scroll", "key", "press", "release"):
            return
        point = self.point(event)
        if kind in ("move", "mouse_move", "drag"):
            self.move(point)
            self.stats["cursor_samples_absorbed"] += 1
            return
        event_id = sum(self.stats[f"source_{k}"] for k in ("click", "scroll", "key", "press", "release"))
        self.stats[f"source_{kind}"] += 1
        if kind == "click":
            self.event_count += 1
            self.move(point)
            self.mouse(event, timestamp, point, event_id)
        elif kind == "scroll":
            self.event_count += 1
            self.move(point)
            dx, dy = event.get("deltaX", event.get("dx", 0)), event.get("deltaY", event.get("dy", 0))
            for axis, delta in (("horizontal", dx), ("vertical", dy)):
                if delta:
                    direction = (("right" if delta > 0 else "left") if axis == "horizontal"
                                 else ("down" if delta > 0 else "up"))
                    amount = abs(delta)
                    if float(amount).is_integer():
                        amount = int(amount)
                    options = self.options(event)
                    self.operation(timestamp, timestamp, "scroll", [point, direction, amount] + ([options] if options else []), [event_id])
            if not dx and not dy:
                self.event_count -= 1
        else:
            for gesture in self.pending_mouse.values():
                gesture["overlap"] = True
            self.keyboard(event, timestamp, event_id)

    def merged_operations(self):
        for button, gesture in self.pending_mouse.items():
            options = dict(gesture["options"])
            options["mouseButton"] = button
            self.operation(gesture["start"], gesture["start"], "mouseDown", [gesture["origin"], options], gesture["events"])
            self.stats["unfinished_mouse_holds"] += 1
        clean = []
        for op in sorted(self.operations, key=lambda item: (item.start, item.end)):
            previous = clean[-1] if clean else None
            gap = op.start - previous.end if previous else math.inf
            if op.method == "scroll":
                merged = False
                for candidate in reversed(clean):
                    if candidate.method != "scroll" or op.start - candidate.end > .35:
                        break
                    same_axis = (op.args[1] in ("up", "down")) == (candidate.args[1] in ("up", "down"))
                    if same_axis and op.args[1] != candidate.args[1]:
                        break
                    if (op.args[1] == candidate.args[1] and op.args[3:] == candidate.args[3:]
                            and math.dist(op.args[0], candidate.args[0]) <= 10):
                        candidate.args[2] += op.args[2]
                        candidate.end = op.end
                        candidate.events.extend(op.events)
                        self.stats["scroll_events_merged"] += 1
                        merged = True
                        break
                if merged:
                    continue
            if previous and op.method == previous.method == "character" and -.5 <= gap <= .8:
                previous.args[0] += op.args[0]
                previous.end = max(previous.end, op.end)
                previous.events.extend(op.events)
                self.stats["text_characters_merged"] += 1
            elif (previous and op.method == previous.method == "scroll" and 0 <= gap <= .35
                  and op.args[1] == previous.args[1] and op.args[3:] == previous.args[3:]
                  and math.dist(op.args[0], previous.args[0]) <= 10):
                previous.args[2] += op.args[2]
                previous.end = op.end
                previous.events.extend(op.events)
                self.stats["scroll_events_merged"] += 1
            elif (previous and op.method == previous.method == "click" and 0 <= gap <= .35
                  and math.dist(op.args[0], previous.args[0]) <= 3
                  and (len(op.args) == 1 and (len(previous.args) == 1 or set(previous.args[1]) == {"clickCount"}))):
                if len(previous.args) == 1:
                    previous.args.append({"clickCount": 1})
                previous.args[1]["clickCount"] += 1
                previous.end = op.end
                previous.events.extend(op.events)
                self.stats["repeated_clicks_merged"] += 1
            elif (previous and op.method == previous.method == "pressKey" and -.5 <= gap <= .35
                  and op.args[0] == previous.args[0]
                  and {k: v for k, v in (op.args[1] if len(op.args) > 1 else {}).items() if k not in ("repeat", "durationMs")}
                  == {k: v for k, v in (previous.args[1] if len(previous.args) > 1 else {}).items() if k not in ("repeat", "durationMs")}):
                if len(previous.args) == 1:
                    previous.args.append({})
                previous.args[1]["repeat"] = previous.args[1].get("repeat", 1) + 1
                previous.args[1].pop("durationMs", None)
                previous.end = max(previous.end, op.end)
                previous.events.extend(op.events)
                self.stats["repeated_keys_merged"] += 1
            else:
                clean.append(op)
        for op in clean:
            if op.method == "character":
                if op.args[0] and set(op.args[0]) == {" "}:
                    count = len(op.args[0])
                    op.method, op.args = "pressKey", ["space"] + ([{"repeat": count}] if count > 1 else [])
                else:
                    op.method = "typeText"
        clean = [op for op in clean if op.method != "barrier"]
        covered = {event for op in clean for event in op.events}
        if len(covered) != self.event_count:
            raise ValueError(f"Action coverage mismatch: {len(covered)} != {self.event_count}")
        self.stats["covered_action_events"] = len(covered)
        return clean

    def rows(self, identity, video, goal, clip_seconds):
        if not goal:
            raise ValueError("Task has no user request")
        rows = []
        histogram = Counter()
        operations = self.merged_operations()
        buckets = [[] for _ in range(math.ceil(self.duration))]
        for op in operations:
            buckets[int(op.start)].append(op)
        for first in range(0, len(buckets), clip_seconds):
            end = min(self.duration, first + clip_seconds)
            if not any(buckets[first:math.ceil(end)]):
                self.stats["idle_only_clips"] += 1
                continue
            messages = [text_message("system", PROMPT, None), {
                "role": "user", "time": None,
                "content": [{"type": "video_url", "text": None, "video_url": {
                    "url": video, "video_start": float(first), "video_end": float(end),
                }}],
            }, text_message("user", goal, 0.0)]
            for second in range(first, math.ceil(end)):
                codes = []
                for op in buckets[second]:
                    codes.append(op.code())
                    self.stats[f"calls_{op.method}"] += 1
                text = "".join(codes) or "void 0;"
                messages.append(text_message("assistant", text, float(second - first)))
                self.stats["label_windows"] += 1
                self.stats["active_windows"] += bool(codes)
            texts = [m["content"][0]["text"] for m in messages if m["role"] == "assistant"]
            histogram.update(len(item.ids) for item in tokenizer().encode_batch(texts, add_special_tokens=False))
            rows.append({"id": f"{self.source}-code-{identity}-{first}-{end:g}", "realtime": True,
                         "duration": float(end - first), "user_audio": None, "messages": dumps(messages)})
        self.stats["rows"] = len(rows)
        self.stats["high_level_operations"] = len(operations)
        self.stats["video_milliseconds"] = self.duration * 1000
        return rows, histogram

def convert_cad(job):
    root, relative, clip_seconds = job
    task = Path(root) / relative
    try:
        metadata = decode_json((task / "metadata.json").read_bytes())
        description = decode_json((task / "task_desc.json").read_bytes())
        duration, width, height = probe_video(task / "clip.mp4")
        duration = min(duration, metadata["total_duration_ms"] / 1000)
        actions = CodeActions("cad", duration, [{"originX": 0, "originY": 0, "width": width, "height": height}])
        expected_frame = 0
        with (task / "frame_events.json").open("rb") as handle:
            for line in handle:
                frame = decode_json(line)
                if frame["frame"] != expected_frame:
                    raise ValueError("Nonconsecutive CAD frame grid")
                expected_frame += 1
                for event in sorted(frame["events"], key=lambda e: e["video_t_ms"]):
                    if event["type"] == "screen_config" and frame["frame"] == 0:
                        actions.screen = event["screens"]
                    actions.add(event, float(event["video_t_ms"]))
        if expected_frame != metadata["total_frames"]:
            raise ValueError("CAD frame count differs from metadata")
        rows, histogram = actions.rows(relative.replace("/", "-"), f"{relative}/clip.mp4",
                                       description.get("task", ""), clip_seconds)
        return rows, {"task": relative, "counts": dict(actions.stats),
                      "token_histogram": histogram}
    except (ValueError, KeyError, TypeError, OSError) as error:
        return [], {"task": relative, "error": f"{type(error).__name__}: {error}"}


def convert_psai(job):
    root, record, clip_seconds = job
    identity = record["unique_data_id"]
    try:
        metadata = decode_json(record["metadata"] or "{}")
        events = decode_json(record["events"] or "[]")
        timings = metadata.get("obs_record_state_timings") or {}
        starts = timings.get("OBS_WEBSOCKET_OUTPUT_STARTED") or []
        stops = timings.get("OBS_WEBSOCKET_OUTPUT_STOPPING") or []
        if len(starts) != 1 or len(stops) > 1:
            raise ValueError("Recording start alignment is missing or ambiguous")
        start = float(starts[0])
        duration, _, _ = probe_video(Path(root) / record["video_file"])
        if stops:
            duration = min(duration, float(stops[0]) - start)
        if duration <= 0:
            raise ValueError("Recording has no positive video duration")
        screen = [{"originX": 0, "originY": 0, "width": metadata["screen_width"], "height": metadata["screen_height"]}]
        actions = CodeActions("psai", duration, screen)
        for event in sorted(events, key=lambda e: float(e["time_stamp"])):
            actions.add(event, (float(event["time_stamp"]) - start) * 1000)
        rows, histogram = actions.rows(identity, record["video_file"], record["task_name"], clip_seconds)
        return rows, {"task": identity, "counts": dict(actions.stats),
                      "token_histogram": histogram}
    except (ValueError, KeyError, TypeError, OSError) as error:
        return [], {"task": identity, "error": f"{type(error).__name__}: {error}"}


def token_summary(histogram):
    total = sum(histogram.values())
    if not total:
        return {"windows": 0}
    tokens = sum(n * c for n, c in histogram.items())
    summary = {"windows": total, "tokens": tokens, "mean": round(tokens / total, 3),
               "over50_fraction": round(sum(c for n, c in histogram.items() if n > 50) / total, 6)}
    for label, quantile in (("p50", .5), ("p90", .9), ("p99", .99), ("max", 1)):
        cumulative = 0
        for length, count in sorted(histogram.items()):
            cumulative += count
            if cumulative >= quantile * total:
                summary[label] = length
                break
    return summary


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
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    roots = {s: (args.cad_root if s == "cad" else args.psai_root).resolve() for s in args.sources}
    for source, root in roots.items():
        output = (args.output_dir.resolve() if args.output_dir else root / "parquet") / f"{source}_actions_code.parquet"
        for artifact in (output, output.with_suffix(".yaml"), output.with_suffix(".stats.json")):
            if artifact.exists() and not args.overwrite:
                raise FileExistsError(f"Refusing to overwrite {artifact}; pass --overwrite")
    datasets = []
    for source, root in roots.items():
        duplicates = 0
        if source == "cad":
            tasks = sorted(str(p.parent.relative_to(root)) for p in root.glob("*/*/metadata.json"))
            convert = convert_cad
        else:
            records = {}
            for p in sorted((root / "data").glob("*.parquet")):
                for record in pq.read_table(p, columns=["unique_data_id", "task_name", "metadata", "events", "video_file"]).to_pylist():
                    if record["unique_data_id"] in records:
                        duplicates += 1
                    else:
                        records[record["unique_data_id"]] = record
            tasks = list(records.values())
            convert = convert_psai
        if args.limit:
            tasks = tasks[:args.limit]
        if not tasks:
            raise ValueError(f"No tasks in {root}")
        output = (args.output_dir.resolve() if args.output_dir else root / "parquet") / f"{source}_actions_code.parquet"
        output.parent.mkdir(parents=True, exist_ok=True)
        counts, histogram = Counter(), Counter()
        task_reports = []
        jobs = ((str(root), task, args.clip_seconds) for task in tasks)
        staging = output.with_suffix(f".building-{os.getpid()}.parquet")
        with staging.open("xb") as handle, pq.ParquetWriter(handle, SCHEMA, compression="zstd") as writer, ProcessPoolExecutor(max_workers=args.workers) as pool:
            for ordinal, (rows, report) in enumerate(pool.map(convert, jobs, chunksize=1), 1):
                histogram.update(report.pop("token_histogram", {}))
                task_reports.append(report)
                if "error" in report:
                    counts["skipped_tasks"] += 1
                else:
                    counts.update(report["counts"])
                    counts["converted_tasks"] += bool(rows)
                if rows:
                    writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                if ordinal % 25 == 0 or ordinal == len(tasks) or "error" in report:
                    print(dumps({"source": source, "tasks": f"{ordinal}/{len(tasks)}", "rows": counts["rows"],
                                 "operations": counts["high_level_operations"], "error": report.get("error")}), flush=True)
        if not counts["converted_tasks"]:
            raise ValueError(f"No tasks converted for {source}")
        dataset = {"path": str(output), "data_folder": str(root), "data_type": "parquet"}
        datasets.append(dataset)
        metadata = {"datasets": [dataset], "counts": dict(counts), "tokens_per_second": token_summary(histogram),
                    "tokenizer": TOKENIZER_PATH, "duplicate_tasks_removed": duplicates,
                    "system_prompt": PROMPT, "rules": {
                        "format": "merged click, drag, text, key and scroll operations",
                        "coordinates": "normalized 0-1000 screen coordinates",
                        "timing": "actions scheduled by start time; final partial window retained",
                        "gestures": "all buttons and modifier states; overlapping gestures use explicit down/up",
                        "merging": "continuous typing, nearby same-direction scrolls and repeated clicks",
                        "filtering": "no gesture or whole-second filtering; cursor sampling absorbed into gestures",
                        "validation": "source action event coverage checked during conversion",
                    }, "tasks": task_reports}
        if pq.ParquetFile(staging).metadata.num_rows != counts["rows"]:
            raise ValueError("Written parquet row count does not match conversion")
        yaml_staging = staging.with_suffix(".yaml")
        stats_staging = staging.with_suffix(".stats.json")
        with yaml_staging.open("x") as handle:
            yaml.safe_dump({"datasets": [dataset]}, handle, sort_keys=False)
        with stats_staging.open("x") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(staging, output)
        os.replace(yaml_staging, output.with_suffix(".yaml"))
        os.replace(stats_staging, output.with_suffix(".stats.json"))
        print(dumps({"source": source, "output": str(output), "counts": dict(counts),
                     "tokens_per_second": token_summary(histogram)}), flush=True)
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
    parser.add_argument("--overwrite", action="store_true")
    build(parser.parse_args())
