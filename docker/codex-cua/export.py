import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def sse_events(path):
    data = []
    with path.open() as stream:
        for line in stream:
            if line.startswith("data:"):
                data.append(line[5:].strip())
            elif not line.strip() and data:
                value = "\n".join(data)
                if value != "[DONE]":
                    yield json.loads(value)
                data = []
        if data and "\n".join(data) != "[DONE]":
            yield json.loads("\n".join(data))


def tool_names(tools, prefix=""):
    for tool in tools:
        name = tool.get("name", tool.get("type", "unknown"))
        if tool.get("type") == "namespace":
            yield from tool_names(tool.get("tools", []), prefix + name + ".")
        else:
            yield prefix + name


def export(directory):
    result_path = directory / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    start = result.get("recording_started_utc")
    start = dt.datetime.fromisoformat(start) if start else None
    trajectory = []
    actions = []
    exposed = set()
    provider_models = set()
    requested_models = set()
    for path in sorted((directory / "model_io").glob("*.request.json")):
        request = json.loads(path.read_text())
        names = list(tool_names(request["body"].get("tools", [])))
        exposed.update(names)
        requested_models.add(request["body"]["model"])
        stamp = dt.datetime.fromisoformat(request["received_utc"])
        record = {
            "kind": "model_request",
            "request_id": path.name.split(".")[0],
            "received_utc": request["received_utc"],
            "video_seconds": (stamp - start).total_seconds() if start else None,
            "artifact": str(path.relative_to(directory)),
            "tools": names,
        }
        trajectory.append(record)
        response_path = path.with_name(
            path.name.replace(".request.json", ".response.sse")
        )
        if not response_path.exists():
            continue
        for event in sse_events(response_path):
            model = event.get("response", {}).get("model")
            if model:
                provider_models.add(model)
            if event.get("type") != "response.output_item.done":
                continue
            item = event["item"]
            if item.get("type") == "reasoning":
                continue
            record = {
                "kind": "model_output",
                "request_id": record["request_id"],
                "item": item,
            }
            trajectory.append(record)
            if item.get("type") in (
                "function_call",
                "custom_tool_call",
                "computer_call",
            ):
                actions.append(record)
    for name, records in (
        ("trajectory.jsonl", trajectory),
        ("tool_calls.jsonl", actions),
    ):
        with (directory / name).open("w") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    execution_path = directory / "execution.jsonl"
    execution = (
        [json.loads(line) for line in execution_path.read_text().splitlines()]
        if execution_path.exists()
        else []
    )
    dispatched = []
    for event in execution:
        if event["type"] == "action":
            if start:
                event["video_start_seconds"] = (
                    dt.datetime.fromisoformat(event["started"]["utc"]) - start
                ).total_seconds()
                event["video_end_seconds"] = (
                    dt.datetime.fromisoformat(event["ended"]["utc"]) - start
                ).total_seconds()
            dispatched.append(event)
    with (directory / "actions.jsonl").open("w") as stream:
        for event in dispatched:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    evidence = {
        "requested_models": sorted(requested_models),
        "provider_reported_models": sorted(provider_models),
        "exposed_tools": sorted(exposed),
        "backend": result.get("backend"),
        "cua_mcp_tool_exposed": any("cua_repl" in name.lower() for name in exposed),
        "tool_call_count": len(actions),
        "executed_action_count": sum(event.get("ok", False) for event in dispatched),
        "execution_error_count": sum(
            event["type"] == "tool_end" and bool(event.get("error"))
            for event in execution
        ),
        "model_observation_count": len(list((directory / "observations").glob("*"))),
        "task_success": result.get("task_success", False),
        "status": result.get("status", "missing_worker_report"),
        "video_decodable": result.get("video_decodable", False),
        "timing_note": "Actual action start/end and observation capture timestamps are in execution.jsonl; video offsets use recorder launch UTC.",
    }
    write_json(directory / "verification.json", evidence)
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name != "checksums.json":
            with path.open("rb") as stream:
                hashes[str(path.relative_to(directory))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    write_json(directory / "checksums.json", hashes)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(json.dumps(export(parser.parse_args().directory), indent=2))
