import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from tokenizers import Tokenizer

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("realtime", pa.bool_()),
        ("duration", pa.float64()),
        (
            "user_audio",
            pa.list_(pa.struct([("path", pa.string()), ("start_time", pa.float64())])),
        ),
        ("messages", pa.string()),
    ]
)
PROMPT = (
    "Control the computer from the observed screen and task instruction. "
    "Output executable JavaScript await app calls, without markdown or explanation. "
    "Coordinates are absolute full-screen integers normalized to 0..1000. "
    "Calls: app.click([x,y],options), app.drag([x1,y1],[x2,y2]), "
    "app.scroll([x,y],direction,amount), app.pressKey(keyOrChord), app.typeText(text). "
    "Click options: mouseButton, clickCount, key, durationMs. "
    "Scroll amount is integer wheel ticks, not CAD/PSAI source scroll magnitude. "
    "Use void 0; only for no action. Output the next action from the current "
    "observation, not a description of an action already performed. "
    "Repeated frames hold the pre-action observation while action code streams; "
    "buffer code until a complete statement is available before execution."
)


def message(role, text, time):
    return {
        "role": role,
        "time": time,
        "content": [{"type": "text", "text": text, "video_url": None}],
    }


def build(directory, tokenizer_path):
    report = json.loads((directory / "verification.json").read_text())
    run = json.loads((directory / "run.json").read_text())
    if (
        not report["task_success"]
        or report["execution_error_count"]
        or run.get("smoke")
        or not report["cua_mcp_tool_exposed"]
        or not report["model_observation_count"]
    ):
        raise ValueError(
            "Only verified successful model runs without execution errors can be exported"
        )
    events = [
        json.loads(line)
        for line in (directory / "execution.jsonl").read_text().splitlines()
    ]
    observations = {
        event["id"]: event for event in events if event["type"] == "observation"
    }
    actions = [event for event in events if event["type"] == "action"]
    if not actions or any(not action["ok"] for action in actions):
        raise ValueError("No complete successful action sequence")
    groups = []
    for action in actions:
        obs = observations[action["observation_id"]]
        digest = hashlib.sha256((directory / obs["path"]).read_bytes()).hexdigest()
        if not (directory / "observations" / (digest + ".png")).is_file():
            raise ValueError("Training observation was not sent to the model")
        if int(obs["ended"]["monotonic_ns"]) > int(action["started"]["monotonic_ns"]):
            raise ValueError("Observation contains future information")
        if not groups or groups[-1]["observation_id"] != obs["id"]:
            groups.append(
                {
                    "observation_id": obs["id"],
                    "observation_path": obs["path"],
                    "actions": [],
                }
            )
        groups[-1]["actions"].append(action["code"])
    destination = directory / "policy"
    destination.mkdir(exist_ok=False)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    timeline = []
    second = 0
    labels = []
    for group in groups:
        code = "".join(group.pop("actions"))
        tokens = len(tokenizer.encode(code, add_special_tokens=False).ids)
        seconds = max(1, math.ceil(tokens / 50))
        timeline.append(
            {
                **group,
                "time": second,
                "seconds": seconds,
                "tokens": tokens,
                "code": code,
            }
        )
        labels.append(message("assistant", code, float(second)))
        second += seconds
    width, height = (
        observations[groups[0]["observation_id"]]["width"],
        observations[groups[0]["observation_id"]]["height"],
    )
    # Keep pre-action frames visible for every token chunk in the existing 50 Hz stream.
    from PIL import Image

    process = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            "1",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv444p",
            str(destination / "observations.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for entry in timeline:
            with Image.open(directory / entry["observation_path"]) as image:
                frame = image.convert("RGB").tobytes()
            for _ in range(entry["seconds"]):
                process.stdin.write(frame)
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("Policy observation video encoding failed")
    messages = [
        message("system", PROMPT, None),
        {
            "role": "user",
            "time": None,
            "content": [
                {
                    "type": "video_url",
                    "text": None,
                    "video_url": {
                        "url": "policy/observations.mp4",
                        "video_start": 0.0,
                        "video_end": float(second),
                    },
                }
            ],
        },
        message("user", run["task_prompt"], 0.0),
        *labels,
    ]
    row = {
        "id": "cua-policy-" + directory.name,
        "realtime": True,
        "duration": float(second),
        "user_audio": None,
        "messages": json.dumps(messages, ensure_ascii=False, separators=(",", ":")),
    }
    parquet = destination / "cua_actions_code.parquet"
    pq.write_table(
        pa.Table.from_pylist([row], schema=SCHEMA), parquet, compression="zstd"
    )
    config = {
        "datasets": [
            {
                "path": str(parquet),
                "data_folder": str(directory),
                "data_type": "parquet",
            }
        ]
    }
    (destination / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (destination / "alignment.json").write_text(
        json.dumps(
            {
                "mode": "decision_timeline_pre_action_only",
                "text_hz": 50,
                "tokenizer": str(tokenizer_path),
                "raw_video": "recording.mp4",
                "timeline": timeline,
                "note": "Derived video repeats actual pre-action observations. Original wall-clock video remains unchanged.",
            },
            indent=2,
        )
    )
    print(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    build(args.directory.resolve(), args.tokenizer.resolve())
