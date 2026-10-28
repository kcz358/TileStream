"""Render sampled original and codec frames on one continuous video timeline."""

from __future__ import annotations

import subprocess
import tempfile
import json
import textwrap
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def merge_regions(result, frame_ids):
    if result is None or result.regions is None:
        return np.empty((0, 7), dtype=np.int64)
    h, w = result.summary["hb_wb"]
    anchors = result.src_patch_positions.reshape(-1, h, w, 3)[:, ::2, ::2].reshape(-1, 3)
    mapping = {int(region): anchor for anchor, region in zip(anchors, result.src_region_indices) if region >= 0}
    ordinals = {int(frame): index for index, frame in enumerate(frame_ids)}
    return np.asarray([
        [ordinals[int(mapping[index][0])], *mapping[index][1:], *box[1:]]
        for index, box in enumerate(result.regions) if int(mapping[index][0]) in ordinals
    ], dtype=np.int64).reshape(-1, 7)


def codec_frame(patches, positions, grid, regions=None):
    patches = np.asarray(patches)
    if patches.ndim == 5:
        patches = patches[:, 0]
    size = patches.shape[-1]
    height, width = (int(n) * size for n in grid)
    if regions is None:
        tiles = np.full((int(grid[0]), int(grid[1]), size, size, 3), 20, dtype=np.uint8)
        cells = np.asarray(positions, dtype=np.int64).reshape(-1, 3)
        tiles[cells[:, 1], cells[:, 2]] = patches.transpose(0, 2, 3, 1)
        return Image.fromarray(tiles.transpose(0, 2, 1, 3, 4).reshape(height, width, 3))
    canvas = Image.new("RGB", (width, height), (20, 20, 20))
    patch_map = {(int(row), int(col)): patch.transpose(1, 2, 0) for patch, (_, row, col) in zip(patches, positions)}
    for _, row, col, y, x, h, w in regions:
        tile = np.concatenate([
            np.concatenate([patch_map[(int(row) + dh, int(col) + dw)] for dw in range(2)], axis=1)
            for dh in range(2)
        ], axis=0)
        canvas.paste(Image.fromarray(tile).resize((int(w), int(h)), Image.Resampling.BILINEAR), (int(x), int(y)))
    return canvas


def render_video(source, patches, positions, pts, counts, grids, output, *,
                 mode, regions=None, start=0.0, duration=None, relative_pts=False,
                 waveform=None, side=512, annotation=None, annotation_start=None):
    from visualization.eval_results import _iter_original_frames

    if not len(pts):
        raise ValueError("Codec produced no sampled frames")
    timeline = np.asarray(pts, dtype=float) - (0.0 if relative_pts else start)
    source_pts = np.asarray(pts, dtype=float) + (start if relative_pts else 0.0)
    if duration is None:
        import av
        with av.open(source) as container:
            duration = float(container.duration or 0) / av.time_base - start
    duration = max(float(duration), float(timeline[-1]) + 0.001)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    sizes = [(int(w) * patches.shape[-1], int(h) * patches.shape[-1]) for h, w in grids]
    originals = _iter_original_frames(source, source_pts, sizes)
    if mode == "merge" and (regions is None or not len(regions)):
        raise ValueError("Merge regions are required to reconstruct pooled frames")
    with tempfile.TemporaryDirectory(prefix="aero-viz-frames-") as temporary:
        directory = Path(temporary)
        entries = []
        annotation_frames = None
        for index, original in enumerate(originals):
            selected_regions = regions[regions[:, 0] == index] if mode == "merge" else None
            processed = codec_frame(patches[offsets[index]:offsets[index + 1]],
                                    positions[offsets[index]:offsets[index + 1]], grids[index], selected_regions)
            original.thumbnail((side, side))
            processed = processed.resize(original.size, Image.Resampling.BILINEAR)
            width, height = original.size
            width += width % 2
            height += height % 2
            image = Image.new("RGB", (2 * width, height + 48), (20, 20, 20))
            image.paste(original, (0, 48))
            image.paste(processed, (width, 48))
            draw = ImageDraw.Draw(image)
            draw.text((8, 6), "Original", fill="white")
            label = "Merge: pooled + upsampled" if mode == "merge" else "Select: retained patches" if mode == "select" else "Full frames"
            draw.text((width + 8, 6), label, fill="white")
            draw.text((8, 25), f"Source {source_pts[index]:.3f}s | frame {index + 1}/{len(pts)}", fill="#b7c0cd")
            draw.text((width + 8, 25), f"{int(counts[index])} patches", fill="#b7c0cd")
            timestamp = 0.0 if index == 0 else max(0.0, float(timeline[index]))
            stop = max(timestamp + 0.001, float(timeline[index + 1])) if index + 1 < len(pts) else duration
            if annotation and annotation_frames is None:
                annotation_frames = _annotation_frames(annotation, image.width, image.height, duration, directory,
                    start=start if annotation_start is None else annotation_start)
            changes = [timestamp]
            if annotation_frames:
                changes.extend(time for time, _ in annotation_frames if timestamp < time < stop)
            for event_index, time in enumerate(changes):
                rendered = image
                if annotation_frames:
                    footer = next(footer for event_time, footer in reversed(annotation_frames) if event_time <= time)
                    rendered = Image.new("RGB", (image.width, image.height + footer.height), (20, 22, 26))
                    rendered.paste(image, (0, 0))
                    rendered.paste(footer, (0, image.height))
                name = f"frame_{index:06d}_{event_index:04d}.png"
                rendered.save(directory / name, compress_level=1)
                end = changes[event_index + 1] if event_index + 1 < len(changes) else stop
                hold = end - time - (0.001 if index + 1 == len(pts) and event_index + 1 == len(changes) else 0.0)
                entries.extend([f"file {name}", "option framerate 1000", f"duration {max(0.001, hold):.6f}"])
        entries.extend([f"file {name}", "option framerate 1000"])
        concat = directory / "frames.txt"
        concat.write_text("\n".join(entries) + "\n")
        command = ["ffmpeg", "-nostdin", "-n", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat)]
        if waveform is not None:
            audio = directory / "audio.wav"
            pcm = np.asarray(waveform, dtype=np.float32).reshape(-1)
            with wave.open(str(audio), "wb") as handle:
                handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                handle.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
            command.extend(["-i", str(audio)])
        else:
            command.extend(["-ss", str(start), "-i", source])
        if annotation_frames:
            command.extend(["-vf", f"ass={directory / 'answers.ass'}"])
        command.extend(["-map", "0:v:0", "-map", "1:a:0?", "-t", str(duration),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-threads", "2",
                        "-fps_mode", "vfr", "-enc_time_base", "1:1000", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-movflags", "+faststart", str(output)])
        process = subprocess.run(command, capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError(process.stderr[-4000:])
    return {"video_path": str(output), "duration": duration, "num_frames": len(pts),
            "num_patches": int(sum(counts)), "codec_mode": mode}


def render_cache_video(path, source, output, *, mode, start=0.0, duration=None, annotation=None, regions_path=None):
    from safetensors import safe_open
    with safe_open(path, framework="np") as handle:
        values = {key: handle.get_tensor(key) for key in
                  ("patches", "patch_positions", "frame_pts", "frame_patch_counts", "source_grid_hw")}
        regions = handle.get_tensor("merge_regions") if "merge_regions" in handle.keys() else None
    if regions_path and regions_path != path:
        with safe_open(regions_path, framework="np") as handle:
            regions = handle.get_tensor("merge_regions")
    return render_video(source, values["patches"], values["patch_positions"],
                        values["frame_pts"], values["frame_patch_counts"], values["source_grid_hw"],
                        output, mode=mode, regions=regions, start=start, duration=duration, annotation=annotation)


def _annotation_frames(annotation, width, height, duration, directory, *, start=0.0):
    states = [(0.0, {key: annotation.get(key) for key in ("question", "reference", "response")})]
    events = sorted(annotation.get("events", []), key=lambda event: event["time"])
    if events:
        states[0][1]["response"] = annotation.get("initial_response", "Waiting for model output…")
    elif "initial_response" in annotation:
        states[0][1]["response"] = annotation["initial_response"]
    for event in events:
        time = max(0.0, float(event["time"]) - start)
        if time >= duration:
            continue
        state = {**states[-1][1], **{key: event[key] for key in ("question", "reference", "response") if key in event}}
        if time == states[-1][0]:
            states[-1] = (time, state)
        else:
            states.append((time, state))

    def lines(state):
        result = []
        labels = annotation.get("labels", {"question": "Question", "reference": "Reference", "response": "Model answer"})
        for key, label in labels.items():
            value = state.get(key)
            if isinstance(value, list):
                value = " | ".join(str(item) for item in value)
            elif not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False) if value is not None else ""
            if annotation.get("omit_empty") and not value.strip():
                continue
            wrapped = textwrap.wrap(f"{label}: {value or '(empty output)'}", width=max(30, width // 10))
            if key == "question" and len(wrapped) > 3:
                wrapped = wrapped[:3]
                wrapped[-1] += "…"
            result.extend(wrapped)
        return result

    footer = max(len(lines(state)) for _, state in states) * 24 + 24
    footer += footer % 2

    def stamp(seconds):
        centiseconds = round(seconds * 100)
        return f"{centiseconds // 360000}:{centiseconds // 6000 % 60:02}:{centiseconds // 100 % 60:02}.{centiseconds % 100:02}"

    script = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height + footer}",
              "WrapStyle: 2", "[V4+ Styles]",
              "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
              "Style: Default,DejaVu Sans,18,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,12,12,12,1",
              "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    frames = []
    image = Image.new("RGB", (width, footer), (20, 22, 26))
    for index, (time, state) in enumerate(states):
        stop = states[index + 1][0] if index + 1 < len(states) else duration
        text = r"\N".join(line.replace("\\", "＼").replace("{", "｛").replace("}", "｝") for line in lines(state))
        script.append(f"Dialogue: 0,{stamp(time)},{stamp(stop)},Default,,0,0,0,,{{\\pos(12,{height + 12})}}{text}")
        frames.append((round(round(time * 100) / 100, 3), image))
    (directory / "answers.ass").write_text("\n".join(script), encoding="utf-8")
    return frames
