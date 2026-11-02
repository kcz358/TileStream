"""Convert coordinate-bearing CAD and PSAI actions to realtime parquet."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from urllib.parse import quote

import av
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

try:
    from msgspec.json import decode as decode_json
except ImportError:
    decode_json = json.loads


SCHEMA = pa.schema([
    ("id", pa.string()),
    ("realtime", pa.bool_()),
    ("duration", pa.float64()),
    ("user_audio", pa.list_(pa.struct([
        ("path", pa.string()), ("start_time", pa.float64()),
    ]))),
    ("messages", pa.string()),
])
PROMPT = (
    "Report the recorded mouse and keyboard actions after each one-second video "
    "observation. Each response describes that same observation window, not the "
    "next second. Output m,k,x,y records separated by semicolons, in temporal order. "
    "m is none, move, drag:BUTTONS, down:BUTTON, up:BUTTON, or scroll:dx:dy. "
    "Buttons are L (left), R (right), M (middle), X1, or X2; combinations use +. "
    "k is none, down:KEY, up:KEY, or mods:MASK. KEY names and input characters are "
    "UTF-8 percent-encoded when necessary; VK_N denotes an unnamed Windows key. "
    "mods:MASK preserves a source modifier bitmask; a key event can include "
    "@MASK to preserve its modifier state. x and y are absolute cursor positions "
    "normalized to integers from 0 to 1000, with origin at the screen's top-left. "
    "null means the cursor position was not recorded. Keyboard events use the "
    "last recorded cursor position when available. No action is none,none,null,null. "
    "Repeated identical cursor samples are omitted. Raw relative mouse deltas "
    "are not repeated alongside absolute cursor positions. Output no explanation."
)
BUTTONS = {"left": "L", "right": "R", "middle": "M", "x1": "X1", "x2": "X2"}
VK_NAMES = {
    8: "BACKSPACE", 9: "TAB", 13: "ENTER", 16: "SHIFT", 17: "CTRL", 18: "ALT",
    19: "PAUSE", 20: "CAPSLOCK", 27: "ESCAPE", 32: "SPACE", 33: "PGUP",
    34: "PGDN", 35: "END", 36: "HOME", 37: "LEFT", 38: "UP", 39: "RIGHT",
    40: "DOWN", 44: "PRINTSCREEN", 45: "INSERT", 46: "DELETE", 91: "LWIN",
    92: "RWIN", 93: "MENU", 144: "NUMLOCK", 145: "SCROLLLOCK",
    160: "LSHIFT", 161: "RSHIFT", 162: "LCTRL", 163: "RCTRL", 164: "LALT",
    165: "RALT", 186: "SEMICOLON", 187: "EQUAL", 188: "COMMA", 189: "MINUS",
    190: "PERIOD", 191: "SLASH", 192: "BACKQUOTE", 219: "LBRACKET",
    220: "BACKSLASH", 221: "RBRACKET", 222: "QUOTE",
}
KEY_ALIASES = {
    "ctrl": "CTRL", "control": "CTRL", "esc": "ESCAPE", "return": "ENTER",
    "cmd": "LWIN", "windows": "LWIN", "page_up": "PGUP", "page_down": "PGDN",
    "shift_l": "LSHIFT", "shift_r": "RSHIFT", "ctrl_l": "LCTRL",
    "ctrl_r": "RCTRL", "alt_l": "LALT", "alt_r": "RALT", " ": "SPACE",
    "\t": "TAB", "\r": "ENTER", "\n": "ENTER", "\x08": "BACKSPACE",
    ";": "SEMICOLON", "=": "EQUAL", ",": "COMMA", "-": "MINUS",
    ".": "PERIOD", "/": "SLASH", "`": "BACKQUOTE", "[": "LBRACKET",
    "\\": "BACKSLASH", "]": "RBRACKET", "'": "QUOTE",
}


def text_message(role, text, time):
    return {"role": role, "time": time,
            "content": [{"type": "text", "text": text, "video_url": None}]}


def probe_video(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        duration = (float(stream.duration * stream.time_base) if stream.duration is not None
                    else container.duration / av.time_base)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid duration: {path}")
        return duration, stream.width, stream.height


def key_name(name=None, code=None):
    if code is not None:
        code = int(code)
        if 48 <= code <= 90 and (code <= 57 or code >= 65):
            name = chr(code)
        elif 112 <= code <= 135:
            name = f"F{code - 111}"
        elif 96 <= code <= 105:
            name = f"NUMPAD{code - 96}"
        else:
            name = VK_NAMES.get(code, name or f"VK_{code}")
    if name is None or name == "":
        raise ValueError("Keyboard event has no key")
    name = str(name)
    return quote(KEY_ALIASES.get(name.lower(), name.upper()), safe="-_.~")


class Actions:
    def __init__(self, duration, width, height):
        self.seconds = math.floor(duration + 1e-7)
        self.buckets = [[] for _ in range(self.seconds)]
        self.invalid = set()
        self.screen = (0, 0, width, height)
        self.cursor = None
        self.mouse_buttons = ""
        self.masked = False
        self.stats = Counter()

    def position(self, event):
        x, y = event.get("x"), event.get("y")
        if x is None or y is None:
            return self.cursor
        ox, oy, width, height = self.screen
        x, y = float(x) - ox, float(y) - oy
        if (not math.isfinite(x) or not math.isfinite(y)
                or not 0 <= x <= width or not 0 <= y <= height):
            raise ValueError("Cursor outside the recorded screen")
        return round(x * 1000 / width), round(y * 1000 / height)

    def emit(self, timestamp, mouse, key, position, event=None):
        second = math.floor(timestamp + 1e-7)
        if not 0 <= second < self.seconds:
            self.stats["events_outside_full_seconds"] += 1
            return
        if self.masked:
            self.invalid.add(second)
            return
        if mouse != "none" and position is None:
            self.invalid.add(second)
            self.stats["events_without_cursor"] += 1
            return
        x, y = position if position is not None else ("null", "null")
        self.buckets[second].append((timestamp, f"{mouse},{key},{x},{y}"))
        self.stats["output_events"] += 1

    def cad_frame(self, frame):
        second = math.floor(float(frame["video_t_ms"]) / 1000 + 1e-7)
        if self.masked and 0 <= second < self.seconds:
            self.invalid.add(second)
        for event in frame["events"]:
            if event["type"] != "screen_config":
                continue
            screens = event["screens"]
            if len(screens) != 1 or event["screenCount"] != 1:
                raise ValueError("Multiple displays are not supported")
            s = screens[0]
            self.screen = (float(s.get("originX", 0)), float(s.get("originY", 0)),
                           float(s["width"]), float(s["height"]))
            if self.screen[2] <= 0 or self.screen[3] <= 0:
                raise ValueError("Invalid screen dimensions")
        for event in sorted(frame["events"], key=lambda e: e["video_t_ms"]):
            kind = event["type"]
            if kind == "screen_config":
                continue
            if kind in ("privacy_mask_start", "privacy_mask_end"):
                self.masked = kind == "privacy_mask_start"
                if 0 <= second < self.seconds:
                    self.invalid.add(second)
                continue
            if kind not in ("mouse_move", "drag", "click", "scroll", "key", "modifier_change"):
                continue
            timestamp = float(event["video_t_ms"]) / 1000
            self.stats[f"source_{kind}"] += 1
            try:
                position = self.position(event)
            except ValueError:
                self.stats["out_of_bounds_events"] += 1
                bad = math.floor(timestamp + 1e-7)
                if 0 <= bad < self.seconds:
                    self.invalid.add(bad)
                self.cursor = None
                continue
            mouse, key = "none", "none"
            if kind in ("mouse_move", "drag"):
                buttons = "+".join(BUTTONS[b] for b, held in event.get("buttons", {}).items()
                                   if held and b in BUTTONS)
                if position == self.cursor and buttons == self.mouse_buttons:
                    self.stats["repeated_cursor_samples"] += 1
                    continue
                mouse = f"drag:{buttons}" if buttons else "move"
                self.mouse_buttons = buttons
                if event.get("synthetic"):
                    self.stats["changed_synthetic_cursor_samples"] += 1
            elif kind == "click":
                button = BUTTONS[event["button"]]
                mouse = f"{'down' if event['isDown'] else 'up'}:{button}"
            elif kind == "scroll":
                mouse = f"scroll:{float(event.get('deltaX', 0)):g}:{float(event.get('deltaY', 0)):g}"
            elif kind == "key":
                name = key_name(event.get("characters"), event.get("keyCode"))
                key = f"{'down' if event['isDown'] else 'up'}:{name}"
                if event.get("modifiers"):
                    key += f"@{int(event['modifiers'])}"
            else:
                key = f"mods:{int(event['modifiers'])}"
            self.cursor = position
            self.emit(timestamp, mouse, key, position, event)

    def psai_event(self, event, start):
        kind = event.get("action")
        if kind not in ("move", "click", "scroll", "press", "release", "modifier_change", "pause"):
            return
        timestamp = float(event["time_stamp"]) - start
        if kind == "pause":
            self.invalid.update(range(max(0, math.floor(timestamp)), self.seconds))
            return
        self.stats[f"source_{kind}"] += 1
        try:
            position = self.position(event)
        except ValueError:
            self.stats["out_of_bounds_events"] += 1
            second = math.floor(timestamp + 1e-7)
            if 0 <= second < self.seconds:
                self.invalid.add(second)
            self.cursor = None
            return
        mouse, key = "none", "none"
        if kind == "move":
            if position == self.cursor:
                self.stats["repeated_cursor_samples"] += 1
                return
            mouse = "move"
        elif kind == "click":
            mouse = f"{'down' if event['pressed'] else 'up'}:{BUTTONS[event['button']]}"
        elif kind == "scroll":
            mouse = f"scroll:{float(event.get('dx', 0)):g}:{float(event.get('dy', 0)):g}"
        else:
            down = kind == "press" or (kind == "modifier_change" and event["state"] == "pressed")
            key = f"{'down' if down else 'up'}:{key_name(event.get('name'))}"
        self.cursor = position
        self.emit(timestamp, mouse, key, position, event)

    def rows(self, source, identity, video, goal, clip_seconds):
        rows = []
        self.stats["invalid_seconds"] = len(self.invalid)
        self.stats["full_source_seconds"] = self.seconds
        if not any(self.buckets):
            self.stats["tasks_without_supported_actions"] += 1
            return rows
        second = 0
        while second < self.seconds:
            if second in self.invalid:
                second += 1
                continue
            start = second
            while (second < self.seconds and second not in self.invalid
                   and second - start < clip_seconds):
                second += 1
            messages = [text_message("system", PROMPT, None), {
                "role": "user", "time": None,
                "content": [{"type": "video_url", "text": None,
                             "video_url": {"url": video, "video_start": float(start),
                                           "video_end": float(second)}}],
            }, text_message("user", goal or "Report the recorded computer interactions.", 0.0)]
            active = False
            for index in range(start, second):
                bucket = sorted(self.buckets[index], key=lambda item: item[0])
                active |= bool(bucket)
                text = ";".join(item[1] for item in bucket) or "none,none,null,null"
                messages.append(text_message("assistant", text, float(index - start)))
            if not active:
                self.stats["idle_only_clips_skipped"] += 1
                continue
            rows.append({
                "id": f"{source}-actions-{identity}-{start}-{second}", "realtime": True,
                "duration": float(second - start), "user_audio": None,
                "messages": json.dumps(messages, ensure_ascii=False, separators=(",", ":")),
            })
            self.stats["retained_seconds"] += second - start
            self.stats["retained_events"] += sum(len(self.buckets[i]) for i in range(start, second))
        self.stats["rows"] = len(rows)
        return rows


def convert_cad(job, action_class=Actions):
    root, relative, clip_seconds = job
    task = Path(root) / relative
    try:
        metadata = decode_json((task / "metadata.json").read_bytes())
        description = decode_json((task / "task_desc.json").read_bytes())
        duration, width, height = probe_video(task / "clip.mp4")
        duration = min(duration, metadata["total_duration_ms"] / 1000)
        actions = action_class(duration, width, height)
        frames_per_second = Counter()
        expected_frame = 0
        with (task / "frame_events.json").open("rb") as handle:
            for line in handle:
                frame = decode_json(line)
                if frame["frame"] != expected_frame:
                    raise ValueError("Nonconsecutive CAD frame grid")
                expected_frame += 1
                second = math.floor(float(frame["video_t_ms"]) / 1000 + 1e-7)
                frames_per_second[second] += 1
                actions.cad_frame(frame)
        if expected_frame != metadata["total_frames"]:
            raise ValueError("CAD frame count differs from metadata")
        fps = metadata["fps"]
        actions.invalid.update(s for s in range(actions.seconds) if frames_per_second[s] != fps)
        video = f"{relative}/clip.mp4"
        rows = actions.rows("cad", relative.replace("/", "-"), video,
                            description.get("task", ""), clip_seconds)
        return rows, {"task": relative, "counts": dict(actions.stats)}
    except (ValueError, KeyError, TypeError, OSError) as error:
        return [], {"task": relative, "error": f"{type(error).__name__}: {error}"}


def convert_psai(job, action_class=Actions):
    root, record, clip_seconds = job
    identity = record["unique_data_id"]
    try:
        metadata = decode_json(record["metadata"] or "{}")
        events = decode_json(record["events"] or "[]")
        if not events:
            raise ValueError("No action annotations")
        timings = metadata.get("obs_record_state_timings") or {}
        starts = timings.get("OBS_WEBSOCKET_OUTPUT_STARTED") or []
        stops = timings.get("OBS_WEBSOCKET_OUTPUT_STOPPING") or []
        if len(starts) != 1 or len(stops) != 1:
            raise ValueError("Recording start/stop alignment is missing or ambiguous")
        start, stop = float(starts[0]), float(stops[0])
        duration, _, _ = probe_video(Path(root) / record["video_file"])
        duration = min(duration, stop - start)
        width, height = float(metadata["screen_width"]), float(metadata["screen_height"])
        if width <= 0 or height <= 0:
            raise ValueError("Invalid screen dimensions")
        actions = action_class(duration, width, height)
        events.sort(key=lambda event: float(event["time_stamp"]))
        for event in events:
            actions.psai_event(event, start)
        rows = actions.rows("psai", identity, record["video_file"], record["task_name"], clip_seconds)
        return rows, {"task": identity, "counts": dict(actions.stats)}
    except (ValueError, KeyError, TypeError, OSError) as error:
        return [], {"task": identity, "error": f"{type(error).__name__}: {error}"}


def build(args):
    if args.clip_seconds <= 0 or args.workers <= 0 or args.limit < 0:
        raise ValueError("Invalid clip duration, worker count, or task limit")
    if len(args.sources) != len(set(args.sources)):
        raise ValueError("Source datasets must not be repeated")
    roots = {source: (args.cad_root if source == "cad" else args.psai_root).resolve()
             for source in args.sources}
    output_dirs = {source: args.output_dir.resolve() if args.output_dir else root / "parquet"
                   for source, root in roots.items()}
    paths = {source: directory / f"{source}_actions.parquet"
             for source, directory in output_dirs.items()}
    config_paths = {source: path.with_suffix(".yaml") for source, path in paths.items()}
    report_paths = {source: path.with_suffix(".stats.json") for source, path in paths.items()}
    for path in [*paths.values(), *config_paths.values(), *report_paths.values()]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    for directory in output_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    datasets = []
    for source in args.sources:
        root = roots[source]
        duplicates = 0
        if source == "cad":
            tasks = sorted(str(p.parent.relative_to(root)) for p in root.glob("*/*/metadata.json"))
            if args.limit:
                tasks = tasks[:args.limit]
            jobs = ((str(root), task, args.clip_seconds) for task in tasks)
            convert = convert_cad
            total = len(tasks)
        else:
            columns = ["unique_data_id", "task_name", "metadata", "events", "video_file"]
            records = {}
            for path in sorted((root / "data").glob("*.parquet")):
                for record in pq.read_table(path, columns=columns).to_pylist():
                    identity = record["unique_data_id"]
                    if identity in records:
                        duplicates += 1
                    else:
                        records[identity] = record
            tasks = list(records.values())
            if args.limit:
                tasks = tasks[:args.limit]
            jobs = ((str(root), task, args.clip_seconds) for task in tasks)
            convert = convert_psai
            total = len(tasks)
        if not total:
            raise ValueError(f"No {source} tasks found in {root}")
        counts = Counter()
        task_reports = []
        path = paths[source]
        with path.open("xb") as handle, pq.ParquetWriter(handle, SCHEMA, compression="zstd") as writer:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for ordinal, (rows, report) in enumerate(pool.map(convert, jobs, chunksize=1), 1):
                    task_reports.append(report)
                    if "error" in report:
                        counts["skipped_tasks"] += 1
                    else:
                        counts.update(report["counts"])
                        counts["converted_tasks"] += bool(rows)
                    if rows:
                        writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                    if ordinal % 10 == 0 or ordinal == total or "error" in report:
                        print(json.dumps({"source": source, "tasks": f"{ordinal}/{total}",
                                          "rows": counts["rows"], "retained_hours": round(
                                              counts["retained_seconds"] / 3600, 3),
                                          "error": report.get("error")}), flush=True)
        dataset = {"path": str(path), "data_folder": str(root), "data_type": "parquet"}
        datasets.append(dataset)
        with config_paths[source].open("x") as handle:
            yaml.safe_dump({"datasets": [dataset]}, handle, sort_keys=False)
        with report_paths[source].open("x") as handle:
            json.dump({"format": "m,k,x,y;m,k,x,y", "clip_seconds": args.clip_seconds,
                       "alignment": "assistant time s describes source [clip_start+s, clip_start+s+1)",
                       "coordinates": "round(1000 * (position - screen_origin) / screen_dimension)",
                       "rules": {"partial_final_seconds": "excluded", "idle_only_clips": "excluded",
                                 "invalid_or_masked_seconds": "excluded; split clips at gaps",
                                 "raw_hid_deltas": "excluded; use absolute cursor samples",
                                 "cursor_samples": "retain changed positions, including synthetic CAD samples",
                                 "subsecond_timing": "order retained; exact event delays not serialized",
                                 "token_limits": "no truncation or token-length filtering"},
                       "datasets": [dataset], "sources": {source: {
                           "counts": dict(counts), "duplicate_tasks_removed": duplicates,
                           "tasks": task_reports}}}, handle, indent=2)
    print(yaml.safe_dump({"datasets": datasets}, sort_keys=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=("cad", "psai"), default=["cad", "psai"])
    parser.add_argument("--cad-root", type=Path, default=Path("/frankweiliu/kckczhang/data/cad-1000-hours"))
    parser.add_argument("--psai-root", type=Path,
                        default=Path("/frankweiliu/kckczhang/data/computer-use-data-psai"))
    parser.add_argument("--output-dir", type=Path,
                        help="Override the default output directory: DATA_ROOT/parquet for each source")
    parser.add_argument("--clip-seconds", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    build(parser.parse_args())
