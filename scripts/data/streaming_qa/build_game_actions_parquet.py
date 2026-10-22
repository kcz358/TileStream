"""Build consecutive game-action clips using the Aero realtime parquet schema."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from numba import njit
from tokenizers import Tokenizer


SCHEMA = pa.schema([
    ("id", pa.string()),
    ("realtime", pa.bool_()),
    ("duration", pa.float64()),
    ("user_audio", pa.list_(pa.struct([
        ("path", pa.string()), ("start_time", pa.float64()),
    ]))),
    ("messages", pa.string()),
])
BUTTONS = ("L", "R", "M", "X1", "X2")


@njit
def merge_actions(keys, buttons, dx, dy, units, width, height, idle_frames):
    count = len(keys)
    starts = np.empty(count, np.int64)
    ends = np.empty(count, np.int64)
    totals_x = np.empty(count, np.int64)
    totals_y = np.empty(count, np.int64)
    output_count = 0
    index = 0
    while index < count:
        boundary = index + 1
        while (boundary < count and boundary // 60 == index // 60
               and keys[boundary] == keys[index]
               and buttons[boundary] == buttons[index]
               and units[boundary] == units[index]):
            boundary += 1
        start = index
        total_x = total_y = sign_x = sign_y = 0
        cursor = index
        while cursor < boundary:
            if dx[cursor] == 0 and dy[cursor] == 0:
                zero_end = cursor + 1
                while zero_end < boundary and dx[zero_end] == 0 and dy[zero_end] == 0:
                    zero_end += 1
                if zero_end - cursor > idle_frames:
                    if start < cursor:
                        starts[output_count] = start
                        ends[output_count] = cursor
                        totals_x[output_count] = total_x
                        totals_y[output_count] = total_y
                        output_count += 1
                    starts[output_count] = cursor
                    ends[output_count] = zero_end
                    totals_x[output_count] = totals_y[output_count] = 0
                    output_count += 1
                    start = zero_end
                    total_x = total_y = sign_x = sign_y = 0
                cursor = zero_end
                continue
            next_x = 1 if dx[cursor] > 0 else (-1 if dx[cursor] < 0 else 0)
            next_y = 1 if dy[cursor] > 0 else (-1 if dy[cursor] < 0 else 0)
            reverse = ((next_x != 0 and sign_x != 0 and next_x != sign_x)
                       or (next_y != 0 and sign_y != 0 and next_y != sign_y))
            overflow = (abs(total_x + dx[cursor]) > width / 2
                        or abs(total_y + dy[cursor]) > height / 2)
            if start < cursor and (reverse or overflow):
                starts[output_count] = start
                ends[output_count] = cursor
                totals_x[output_count] = total_x
                totals_y[output_count] = total_y
                output_count += 1
                start = cursor
                total_x = total_y = sign_x = sign_y = 0
            total_x += dx[cursor]
            total_y += dy[cursor]
            if next_x != 0:
                sign_x = next_x
            if next_y != 0:
                sign_y = next_y
            cursor += 1
        if start < boundary:
            starts[output_count] = start
            ends[output_count] = boundary
            totals_x[output_count] = total_x
            totals_y[output_count] = total_y
            output_count += 1
        index = boundary
    return (starts[:output_count], ends[:output_count],
            totals_x[:output_count], totals_y[:output_count])


def system_prompt(key_names: list[str], game: str, max_action_tokens: int = 200) -> str:
    return (
        f"You control {game} using keyboard and mouse actions. After each one-second "
        "video/audio observation, output only the actions for the NEXT 1000 ms. "
        "Format: duration_ms,keys,buttons,[x,y];duration_ms,keys,buttons,[x,y]. "
        "Segments execute consecutively; positive integer durations must sum to 1000. "
        "keys is 0 for no held keys, or names joined by + in this order: "
        + ",".join(key_names)
        + ". A-Z are letter keys; D0-D9 are digit keys; SPACE, TAB, ENTER, ESCAPE, "
        "CAPSLOCK and BACKSPACE name those keys; LSHIFT/RSHIFT, LCTRL/RCTRL and "
        "LALT/RALT are left/right modifiers; SHIFT/CTRL/ALT are generic modifiers; "
        "LEFT/UP/RIGHT/DOWN are arrow keys; F1-F5 are function keys; "
        "PGUP/PGDN/HOME/END are navigation keys. buttons is 0 or names joined by + "
        "in L,R,M,X1,X2 order: left, right, middle, first side, second side button. "
        "keys/buttons are complete held states; unlisted inputs are released. "
        "x and y are integers from 0 to 1000, encoding THIS segment's total relative "
        "mouse displacement around neutral [500,500], not absolute cursor positions. "
        "x=500+1000*total_dx/video_width; y=500+1000*total_dy/video_height, rounded. "
        "Positive dx is right; positive dy is down. Spread total displacement across "
        "the segment duration; do not repeat it every frame. [500,500] means no "
        "mouse movement. Adjacent neutral segments can hold keys/buttons. "
        "A whole second with no input is 1000,0,0,[500,500]. "
        f"Output at most {max_action_tokens} Qwen3.5 tokens, without whitespace or explanation."
    )


def load_session(session: Path, duration: float):
    columns = ["frame_idx", "act_valid", "act_keys_bitmask", "act_mouse_buttons",
               "act_mouse_dx", "act_mouse_dy", "act_mouse_units"]
    table = pq.read_table(session / "tables/frames.parquet", columns=columns)
    frames = table["frame_idx"].to_numpy().astype(np.int64)
    valid = table["act_valid"].fill_null(False).to_numpy()
    seconds = frames // 60
    complete = np.bincount(seconds[valid], minlength=int(seconds.max()) + 1) == 60
    source_seconds = np.flatnonzero(complete & (np.arange(len(complete)) + 1 <= duration))
    indices = (np.searchsorted(frames, source_seconds * 60)[:, None]
               + np.arange(60)[None, :]).ravel()
    expected = (source_seconds[:, None] * 60 + np.arange(60)[None, :]).ravel()
    if not np.array_equal(frames[indices], expected):
        raise ValueError(f"Nonconsecutive frame grid in {session}")
    arrays = [table[name].fill_null(0).to_numpy().astype(dtype)[indices]
              for name, dtype in [("act_keys_bitmask", np.uint64),
                                  ("act_mouse_buttons", np.uint8),
                                  ("act_mouse_dx", np.int64),
                                  ("act_mouse_dy", np.int64)]]
    units = table["act_mouse_units"].dictionary_encode().combine_chunks()
    arrays.append(units.indices.fill_null(-1).to_numpy().astype(np.int8)[indices])
    return source_seconds, complete, arrays


def build(args):
    max_action_tokens = args.max_action_tokens
    if max_action_tokens <= 0:
        raise ValueError("max_action_tokens must be positive")
    context_seconds = args.context_seconds
    if context_seconds < 0:
        raise ValueError("context_seconds must be nonnegative")
    root = args.data_root.resolve()
    suffix = f"_context{context_seconds}s" if context_seconds else ""
    output = args.output or root / f"parquet/game_actions_{max_action_tokens}tokens{suffix}.parquet"
    output = output.resolve()
    config_path = output.with_suffix(".yaml")
    report_path = output.with_suffix(".stats.json")
    for path in (output, config_path, report_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    tokenizer = Tokenizer.from_file(hf_hub_download(args.tokenizer, "tokenizer.json"))
    metadata = pq.read_table(root / "metadata/sessions.parquet").to_pylist()
    if args.sessions:
        metadata = [r for r in metadata if r["session_uuid"] in args.sessions]
        if len(metadata) != len(set(args.sessions)):
            raise ValueError("Unknown session requested")
    mappings = [json.loads((root / "sessions" / r["session_uuid"]
                           / "tables/conversion_manifest.json").read_text())["vk_bit_map"]
                for r in metadata]
    if any(m != mappings[0] for m in mappings):
        raise ValueError("Session key maps differ")
    key_names = {r["bit"]: r["name"] for r in mappings[0]}

    @lru_cache(maxsize=None)
    def symbols(keys, buttons):
        if buttons >= 32:
            raise ValueError(f"Unknown mouse button bits: {buttons}")
        return ("+".join(key_names[i] for i in range(64) if keys & (1 << i)) or "0",
                "+".join(BUTTONS[i] for i in range(5) if buttons & (1 << i)) or "0")

    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    session_stats = []
    row_lengths = []
    action_lengths = []
    buffer = []
    with output.open("xb") as handle, pq.ParquetWriter(handle, SCHEMA, compression="zstd") as writer:
        for ordinal, meta in enumerate(metadata, 1):
            session = root / "sessions" / meta["session_uuid"]
            if meta["fps"] != 60:
                raise ValueError(f"Unsupported FPS in {session}")
            seconds, complete, arrays = load_session(session, meta["duration_seconds"])
            if not len(seconds):
                counts["sessions_without_valid_actions"] += 1
                continue
            rgb = json.loads((session / "depth/decode_contract.json").read_text())["signals"]["rgb"]
            width, height = int(rgb["width"]), int(rgb["height"])
            keys, buttons, dx, dy, units = arrays
            starts, ends, totals_x, totals_y = merge_actions(
                keys, buttons, dx, dy, units, width, height, 3,
            )
            if not np.array_equal(np.bincount(starts // 60, weights=totals_x), dx.reshape(-1, 60).sum(1)):
                raise ValueError("Merged horizontal displacement differs")
            if not np.array_equal(np.bincount(starts // 60, weights=totals_y), dy.reshape(-1, 60).sum(1)):
                raise ValueError("Merged vertical displacement differs")
            x = np.rint(500 + totals_x * 1000 / width).astype(np.int64)
            y = np.rint(500 + totals_y * 1000 / height).astype(np.int64)
            durations = (np.rint((ends % 60 + (ends % 60 == 0) * 60) * 1000 / 60)
                         - np.rint(starts % 60 * 1000 / 60)).astype(np.int64)
            if not np.all(np.bincount(starts // 60, weights=durations) == 1000):
                raise ValueError("Action durations do not cover one second")
            ranges = np.searchsorted(starts // 60, np.arange(len(seconds) + 1))
            texts = []
            out_of_range = np.zeros(len(seconds), bool)
            for i in range(len(seconds)):
                parts = []
                for j in range(ranges[i], ranges[i + 1]):
                    if not (0 <= x[j] <= 1000 and 0 <= y[j] <= 1000):
                        out_of_range[i] = True
                    keyboard, mouse = symbols(int(keys[starts[j]]), int(buttons[starts[j]]))
                    parts.append(f"{durations[j]},{keyboard},{mouse},[{x[j]},{y[j]}]")
                texts.append(";".join(parts))
            token_counts = np.array([len(e.ids) for e in tokenizer.encode_batch(
                texts, add_special_tokens=False,
            )])
            previous_valid = (seconds > 0) & complete[np.maximum(0, seconds - 1)]
            keep = (token_counts <= max_action_tokens) & ~out_of_range & previous_valid
            counts["complete_action_seconds"] += len(seconds)
            counts[f"over{max_action_tokens}_seconds"] += int((token_counts > max_action_tokens).sum())
            counts["out_of_range_seconds"] += int(out_of_range.sum())
            counts["without_valid_previous_second"] += int((~previous_valid).sum())
            counts["kept_action_seconds"] += int(keep.sum())
            selected = np.flatnonzero(keep)
            cuts = np.flatnonzero(np.diff(seconds[selected]) != 1) + 1
            prompt = system_prompt(list(key_names.values()), meta["game_label"], max_action_tokens)
            session_rows = 0
            for run in np.split(selected, cuts):
                if not len(run):
                    continue
                action_start, action_end = int(seconds[run[0]]), int(seconds[run[-1]]) + 1
                video_start = max(0, action_start - 1 - context_seconds)
                video_end = min(meta["duration_seconds"], action_end - 1 + context_seconds)
                video_url = f"sessions/{session.name}/video/prehud.mp4"
                messages = [
                    {"role": "system", "time": None,
                     "content": [{"type": "text", "text": prompt, "video_url": None}]},
                    {"role": "user", "time": None, "content": [{"type": "video_url", "text": None,
                     "video_url": {"url": video_url, "video_start": float(video_start),
                                   "video_end": float(video_end)}}]},
                ]
                messages.extend({
                    "role": "assistant", "time": float(seconds[i] - video_start - 1),
                    "content": [{"type": "text", "text": texts[i], "video_url": None}],
                } for i in run)
                buffer.append({
                    "id": f"game-actions-{session.name}-{action_start}-{action_end}",
                    "realtime": True, "duration": float(video_end - video_start),
                    "user_audio": None, "messages": json.dumps(messages, separators=(",", ":")),
                })
                row_lengths.append(video_end - video_start)
                action_lengths.append(len(run))
                counts["rows"] += 1
                session_rows += 1
                if len(buffer) >= 512:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                    buffer.clear()
            session_stats.append({"session": session.name, "game": meta["game_label"],
                                  "rows": session_rows, "kept_seconds": int(keep.sum())})
            print(f"[{ordinal}/{len(metadata)}] {session.name}: {session_rows} rows, "
                  f"{int(keep.sum())} action seconds", flush=True)
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
    config = f"datasets:\n  - path: {output}\n    data_folder: {root}\n    data_type: parquet\n"
    with config_path.open("x") as handle:
        handle.write(config)
    report = {
        "counts": dict(counts), "tokenizer": args.tokenizer,
        "source": str(root), "output": str(output),
        "row_length_seconds_quantiles": dict(zip(["min", "p50", "p90", "p95", "p99", "max"],
            np.quantile(row_lengths, [0, .5, .9, .95, .99, 1]).tolist())) if row_lengths else {},
        "action_length_seconds_quantiles": dict(zip(["min", "p50", "p90", "p95", "p99", "max"],
            np.quantile(action_lengths, [0, .5, .9, .95, .99, 1]).tolist())) if action_lengths else {},
        "retained_hours": counts["kept_action_seconds"] / 3600,
        "video_hours_including_context": sum(row_lengths) / 3600,
        "rules": {"max_action_tokens_per_second": max_action_tokens, "merge_pause_ms": 50,
                  "context_seconds_each_side": context_seconds,
                  "context_annotations": "media only; shift original action times without adding targets",
                  "split_on": "key/button/unit changes or mouse axis reversal",
                  "normalization": "500+1000*segment_total_delta/video_dimension",
                  "out_of_range": "split merged moves; reject any remaining out-of-range second",
                  "row": "maximal consecutive accepted action seconds within one session",
                  "alignment": "assistant at local time t follows observation [t,t+1) and targets [t+1,t+2)",
                  "excluded": "Game19 invalid tables, wheel, sub-frame events, invalid preceding observations"},
        "limitation": "Raw/pixel mouse units are not calibrated across games; this is the agreed first-pass encoding.",
        "sessions": session_stats,
    }
    with report_path.open("x") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"output": str(output), "config": str(config_path), **dict(counts)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path("/frankweiliu/kckczhang/data/game-recordings-v4"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--max-action-tokens", type=int, default=200)
    parser.add_argument("--context-seconds", type=int, default=0)
    parser.add_argument("--sessions", nargs="+")
    build(parser.parse_args())
