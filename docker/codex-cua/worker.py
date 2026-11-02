import datetime as dt
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

ROOT = Path("/artifacts")

task_module = importlib.util.spec_from_file_location(
    "cua_test_task", "/opt/codex-cua/test-task.py"
)
task_api = importlib.util.module_from_spec(task_module)
task_module.loader.exec_module(task_api)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def stop(process, sig=signal.SIGTERM):
    if process.poll() is None:
        process.send_signal(sig)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    spec = json.load(sys.stdin)
    home = Path(os.environ["CODEX_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(spec.get("config", ""))
    (home / "config.toml").chmod(0o600)
    if spec.get("model_info"):
        write_json(home / "models.json", {"models": [spec["model_info"]]})
    (ROOT / "screenshots").mkdir()
    (ROOT / "logs").mkdir()
    (ROOT / "task.txt").write_text(spec["prompt"] + "\n")
    processes = []
    logs = []

    def start(name, args):
        log = (ROOT / "logs" / (name + ".log")).open("wb")
        logs.append(log)
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        processes.append(proc)
        return proc

    report = {
        "model": spec["model"],
        "date": spec["date"],
        "timezone": "Asia/Shanghai",
        "backend": "linux_action_mcp",
        "task_success": False,
        "status": "starting",
        "screen": {"width": 1440, "height": 900},
    }
    recorder = None
    agent = None
    task_server = None
    task_thread = None
    task_state = None
    try:
        start(
            "xvfb", ["Xvfb", ":99", "-screen", "0", "1440x900x24", "-nolisten", "tcp"]
        )
        for _ in range(60):
            ready = subprocess.run(
                ["xdpyinfo"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if ready.returncode == 0:
                break
            time.sleep(0.25)
        else:
            raise RuntimeError("Virtual display did not become ready")
        start("openbox", ["openbox"])
        time.sleep(1)
        recording_start = time.monotonic()
        report["recording_started_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        report["recording_started_monotonic"] = recording_start
        recorder = start(
            "ffmpeg",
            [
                "ffmpeg",
                "-nostdin",
                "-n",
                "-f",
                "x11grab",
                "-draw_mouse",
                "1",
                "-framerate",
                "15",
                "-video_size",
                "1440x900",
                "-i",
                ":99.0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(ROOT / "recording.mp4"),
            ],
        )
        url = "about:blank"
        if spec.get("task") == "form":
            task_server, task_thread, task_state = task_api.start_task(ROOT)
            url = f"http://127.0.0.1:{task_server.server_port}/"
        start(
            "chromium",
            [
                "dbus-run-session",
                "--",
                "chromium",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-session-crashed-bubble",
                "--password-store=basic",
                "--window-size=1440,900",
                "--start-maximized",
                "--user-data-dir=/tmp/browser-profile",
                url,
            ],
        )
        time.sleep(4)
        subprocess.run(["scrot", str(ROOT / "screenshots" / "initial.png")], check=True)
        command = [
            "codex",
            "exec",
            "--skip-git-repo-check",
            "--color",
            "never",
            "--json",
            "--ignore-rules",
            "--model",
            spec["model"],
            "--output-last-message",
            str(ROOT / "answer.txt"),
            spec["prompt"],
        ]
        if spec.get("smoke"):
            command = ["node", "/opt/codex-cua/smoke.mjs"]
        report["codex_version"] = subprocess.check_output(
            ["codex", "--version"], text=True
        ).strip()
        features = subprocess.check_output(["codex", "features", "list"], text=True)
        (ROOT / "features.txt").write_text(features)
        report["computer_use_feature"] = next(
            line for line in features.splitlines() if line.startswith("computer_use ")
        )
        report["agent_started_video_seconds"] = time.monotonic() - recording_start
        with (ROOT / "events.jsonl").open("wb") as events, (
            ROOT / "logs" / "codex.log"
        ).open("wb") as error:
            agent = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=events, stderr=error
            )
            try:
                report["codex_exit_code"] = agent.wait(timeout=spec["timeout"])
            except subprocess.TimeoutExpired:
                report["status"] = "timeout"
                stop(agent)
                report["codex_exit_code"] = agent.returncode
        report["agent_finished_video_seconds"] = time.monotonic() - recording_start
        time.sleep(1)
        subprocess.run(["scrot", str(ROOT / "screenshots" / "final.png")], check=True)
        if report["status"] != "timeout":
            if report["codex_exit_code"]:
                report["status"] = "codex_error"
            elif task_state is not None:
                submissions = task_state["submissions"]
                report["task_success"] = bool(
                    submissions
                    and submissions[-1]
                    == {
                        "query": "streaming cua verified",
                        "confirmed": True,
                    }
                )
                report["status"] = (
                    "task_passed" if report["task_success"] else "task_failed"
                )
                report["evaluator"] = {
                    "type": "form_final_state",
                    "submissions": submissions,
                }
            else:
                report["status"] = "requires_evidence_review"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report["status"] = "infrastructure_error"
        report["error"] = str(exc)
    finally:
        if agent is not None:
            stop(agent)
        if recorder is not None:
            stop(recorder, signal.SIGINT)
            report["recorder_exit_code"] = recorder.returncode
        for process in reversed(processes):
            stop(process)
        for log in logs:
            log.close()
        if task_server is not None:
            task_server.shutdown()
            task_server.server_close()
            task_thread.join()
        video = ROOT / "recording.mp4"
        if video.exists():
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_format",
                    "-show_streams",
                    "-of",
                    "json",
                    str(video),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode == 0:
                write_json(ROOT / "video.json", json.loads(probe.stdout))
                report["video_decodable"] = (
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-i",
                            str(video),
                            "-f",
                            "null",
                            "-",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        check=False,
                    ).returncode
                    == 0
                )
        images = [ROOT / "screenshots" / name for name in ("initial.png", "final.png")]
        if all(path.exists() for path in images):
            first, last = [Image.open(path).convert("RGB") for path in images]
            report["final_screen_stddev"] = ImageStat.Stat(last).stddev
            report["initial_final_pixel_difference"] = sum(
                ImageStat.Stat(ImageChops.difference(first, last)).mean
            )
        write_json(ROOT / "result.json", report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["status"] in ("requires_evidence_review", "task_passed") else 2


if __name__ == "__main__":
    sys.exit(main())
