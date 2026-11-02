import argparse
import base64
import datetime as dt
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import tomllib
from export import export
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path.home() / ".codex/config.toml"
    )
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--image", default="codex-cua:streaming-v1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--relay-host")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--task", choices=("form", "nba"), default="form")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--date", default=dt.datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    )
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--build-network", default="default")
    parser.add_argument("--apt-mirror", default="deb.debian.org")
    parser.add_argument("--dependency-image")
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    provider = cfg["model_providers"][cfg["model_provider"]]
    if provider.get("wire_api") != "responses":
        raise SystemExit("This probe requires the existing Responses provider")
    catalog = Path(cfg["model_catalog_json"])
    if not catalog.is_absolute():
        catalog = args.config.parent / catalog
    model = next(
        (
            m
            for m in json.loads(catalog.read_text())["models"]
            if m["slug"] == args.model
        ),
        None,
    )
    if model is None:
        raise SystemExit("Requested model is absent from the configured catalog")
    token = provider.get("experimental_bearer_token") or os.environ.get(
        provider.get("env_key", "")
    )
    if not token:
        raise SystemExit("Provider credential not found; no credentials were changed")
    output = args.output or HERE.parents[1] / "outputs/codex-cua" / dt.datetime.now(
        ZoneInfo("Asia/Shanghai")
    ).strftime("%Y%m%d-%H%M%S")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    output.chmod(0o700)
    (output / "model_io").mkdir()
    (output / "observations").mkdir()
    if not args.skip_build:
        with (output / "build.log").open("w") as log:
            extra = []
            if args.dependency_image:
                extra = [
                    "--build-arg",
                    "BASE_IMAGE=" + args.dependency_image,
                    "--build-arg",
                    "PREINSTALLED=1",
                ]
            result = subprocess.run(
                [
                    "docker",
                    "build",
                    "--network",
                    args.build_network,
                    "--build-arg",
                    "APT_MIRROR=" + args.apt_mirror,
                    *extra,
                    "-t",
                    args.image,
                    str(HERE),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            raise SystemExit("Docker build failed; see " + str(output / "build.log"))
    host = args.relay_host
    if not host:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("1.1.1.1", 53))
            host = sock.getsockname()[0]
    address = ipaddress.ip_address(host)
    if not address.is_private or address.is_loopback:
        raise SystemExit(
            "Use --relay-host with a private server IP reachable by the Docker worker"
        )
    relay_token = secrets.token_urlsafe(32)
    lock = threading.Lock()
    request_index = 0
    observations = {}
    started = time.monotonic()

    def externalize(value):
        if (
            isinstance(value, str)
            and value.startswith("data:image/")
            and ";base64," in value
        ):
            prefix, encoded = value.split(";base64,", 1)
            image = base64.b64decode(encoded)
            digest = hashlib.sha256(image).hexdigest()
            extension = {
                "image/png": "png",
                "image/jpeg": "jpg",
                "image/webp": "webp",
            }.get(prefix[5:], "bin")
            relative = f"observations/{digest}.{extension}"
            with lock:
                if digest not in observations:
                    (output / relative).write_bytes(image)
                    observations[digest] = relative
            return {"artifact": relative, "sha256": digest, "mime_type": prefix[5:]}
        if isinstance(value, list):
            return [externalize(item) for item in value]
        if isinstance(value, dict):
            return {key: externalize(item) for key, item in value.items()}
        return value

    class Relay(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *unused):
            pass

        def do_POST(self):
            nonlocal request_index
            if not hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + relay_token
            ):
                self.send_error(401)
                return
            if self.path != "/v1/responses":
                self.send_error(404)
                return
            try:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                payload = json.loads(body)
                if payload.get("model") != args.model:
                    self.send_error(403)
                    return
                with lock:
                    request_index += 1
                    index = request_index
                stem = output / "model_io" / f"{index:04d}"
                write_json(
                    stem.with_suffix(".request.json"),
                    {
                        "received_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "elapsed_seconds": time.monotonic() - started,
                        "body": externalize(payload),
                    },
                )
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + token,
                    "Accept": "text/event-stream",
                    "Accept-Encoding": "identity",
                }
                headers.update(provider.get("http_headers", {}))
                request = urllib.request.Request(
                    provider["base_url"].rstrip("/") + "/responses",
                    data=body,
                    headers=headers,
                )
                try:
                    response = urllib.request.urlopen(request, timeout=120)
                except urllib.error.HTTPError as exc:
                    response = exc
                self.send_response(response.status)
                self.send_header(
                    "Content-Type",
                    response.headers.get("Content-Type", "text/event-stream"),
                )
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                with response, stem.with_suffix(".response.sse").open(
                    "wb"
                ) as transcript:
                    while chunk := response.read1(65536):
                        transcript.write(chunk)
                        transcript.flush()
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (OSError, ValueError, KeyError, TypeError) as exc:
                with lock, (output / "relay-errors.log").open("a") as log:
                    log.write(
                        type(exc).__name__
                        + ": "
                        + str(exc).replace(token, "[REDACTED]")
                        + "\n"
                    )
                self.close_connection = True

    server = ThreadingHTTPServer((host, 0), Relay)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://{host}:{server.server_port}/v1"
    runtime = (
        "\n".join(
            [
                f"model = {json.dumps(args.model)}",
                'model_provider = "capture"',
                'model_catalog_json = "models.json"',
                'model_reasoning_effort = "high"',
                'approval_policy = "never"',
                'sandbox_mode = "read-only"',
                'web_search = "disabled"',
                "[features]",
                "computer_use = true",
                "shell_tool = false",
                "multi_agent = false",
                "enable_request_compression = false",
                "unbounded_connection_retries = false",
                "[mcp_servers.cua_repl]",
                'default_tools_approval_mode = "approve"',
                'command = "node"',
                'args = ["/opt/codex-cua/cua-mcp.mjs"]',
                "startup_timeout_sec = 30",
                "tool_timeout_sec = 90",
                'enabled_tools = ["js", "js_reset", "turn_ended"]',
                "[mcp_servers.cua_repl.env]",
                'DISPLAY = ":99"',
                'CUA_ARTIFACT_DIR = "/artifacts"',
                "[model_providers.capture]",
                'name = "CC Switch capture relay"',
                f"base_url = {json.dumps(url)}",
                'wire_api = "responses"',
                f"experimental_bearer_token = {json.dumps(relay_token)}",
                "stream_max_retries = 0",
                "request_max_retries = 0",
                "stream_idle_timeout_ms = 120000",
            ]
        )
        + "\n"
    )
    task_prompt = (
        "In the open browser form, enter streaming cua verified in Search query, check Confirm task, "
        "and click Save. Verify Saved successfully is visible."
        if args.task == "form"
        else f"Today is {args.date} in Asia/Shanghai. This task runs entirely in a Linux Docker desktop. "
        "Operate the Chromium window and search for todays NBA results. "
        "Read the visible results and report matchups, final scores or current game status, and the source. "
        "Distinguish the Asia/Shanghai date from the US game date."
    )
    prompt = task_prompt + (
        " Use the cua_repl MCP js tool. Start with await app.screenshot();. "
        "Use await app.click/drag/scroll/pressKey/typeText with normalized full-screen coordinates 0..1000. "
        "Read the tool description. Each call returns a screenshot; inspect it before the next decision. "
        "Use only screenshot-based CUA interactions; "
        "do not use web_search, shell commands, HTTP clients, DOM extraction, Playwright, or install alternative tools. "
        "If no computer-use tool is actually available, immediately return CUA_UNAVAILABLE and explain "
        "which tools are available. Do not invent a tool or claim you performed the task."
    )
    spec = {
        "config": runtime,
        "model_info": model,
        "model": args.model,
        "date": args.date,
        "prompt": prompt,
        "task_prompt": task_prompt,
        "task": args.task,
        "smoke": args.smoke,
        "timeout": args.timeout,
    }
    name = "codex-cua-" + secrets.token_hex(5)
    write_json(
        output / "run.json",
        {
            "container": name,
            "image": args.image,
            "model": args.model,
            "source_provider": cfg["model_provider"],
            "date": args.date,
            "timezone": "Asia/Shanghai",
            "backend": "linux_action_mcp",
            "task": args.task,
            "task_prompt": task_prompt,
            "smoke": args.smoke,
        },
    )
    print(f"Artifacts: {output}\nContainer: {name}\nModel: {args.model}", flush=True)
    try:
        with (output / "container.log").open("w") as log:
            run = subprocess.run(
                [
                    "docker",
                    "run",
                    "--name",
                    name,
                    "--init",
                    "--cap-drop",
                    "ALL",
                    "--security-opt",
                    "no-new-privileges",
                    "--shm-size",
                    "512m",
                    "--memory",
                    "4g",
                    "--cpus",
                    "2",
                    "--pids-limit",
                    "256",
                    "-i",
                    args.image,
                ],
                input=json.dumps(spec),
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=args.timeout + 180,
                check=False,
            )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "stop", "--time", "20", name], check=False)
        raise
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        subprocess.run(
            ["docker", "cp", name + ":/artifacts/.", str(output)], check=False
        )
    write_json(
        output / "capture.json",
        {
            "model_requests": request_index,
            "observation_images": list(observations.values()),
            "container_exit_code": run.returncode,
        },
    )
    print(json.dumps(export(output), indent=2))
    return run.returncode


if __name__ == "__main__":
    raise SystemExit(main())
