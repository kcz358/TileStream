"""Resolve and materialize video files needed by non-background JoyAI rows."""

from __future__ import annotations

import argparse
import bisect
import csv
import glob
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tarfile
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, get_token, hf_hub_download
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from build_joyai_parquet import DATA_ROOT, HF_SNAPSHOT, JSON_FILES, iter_rows


class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.session = requests.Session()
        retry = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        headers = {"Range": "bytes=0-0"}
        token = get_token()
        if token and url.startswith("https://huggingface.co/"):
            headers["Authorization"] = f"Bearer {token}"
        with self.session.get(url, headers=headers, stream=True, timeout=60) as response:
            response.raise_for_status()
            self.url = response.url
            self.size = int(response.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.cache_start = 0
        self.cache = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def read(self, size=-1):
        size = min(self.size - self.pos, size if size >= 0 else self.size)
        if size <= 0:
            return b""
        offset = self.pos - self.cache_start
        if offset >= 0 and offset + size <= len(self.cache):
            self.pos += size
            return self.cache[offset:offset + size]
        fetch_size = min(self.size - self.pos, max(size, 16 * 1024 * 1024))
        for attempt in range(4):
            try:
                with self.session.get(
                    self.url, headers={"Range": f"bytes={self.pos}-{self.pos + fetch_size - 1}"},
                    timeout=120,
                ) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or len(response.content) != fetch_size:
                        raise OSError("Incomplete HTTP range")
                    self.cache_start = self.pos
                    self.cache = response.content
                    self.pos += size
                    return self.cache[:size]
            except (requests.RequestException, OSError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    def close(self):
        self.session.close()
        super().close()


def copy_new(stream, destination, size):
    destination = Path(destination)
    if destination.exists():
        if destination.stat().st_size != size:
            raise ValueError(f"Unexpected existing file size: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".joyai-partial")
    mode = "xb"
    if partial.exists():
        remaining = partial.stat().st_size
        if remaining > size:
            raise ValueError(f"Unexpected partial file size: {partial}")
        if isinstance(stream, RemoteFile):
            stream.seek(remaining)
        else:
            while remaining:
                data = stream.read(min(remaining, 1024 * 1024))
                if not data:
                    raise OSError(f"Cannot resume extracted file: {partial}")
                remaining -= len(data)
        mode = "ab"
    with partial.open(mode) as handle:
        shutil.copyfileobj(stream, handle, length=1024 * 1024)
    if partial.stat().st_size != size:
        raise OSError(f"Incomplete extracted file: {partial}")
    os.link(partial, destination)


def hf_url(repo, filename, revision, repo_type="dataset"):
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{filename}"


def extract_remote_member(remote, member, span, destination):
    if member.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
        raise ValueError("Unsupported remote ZIP compression")
    for attempt in range(5):
        try:
            with remote.session.get(
                remote.url,
                headers={"Range": f"bytes={member.header_offset}-{member.header_offset + span - 1}"},
                timeout=(30, 120),
            ) as response:
                response.raise_for_status()
                data = response.content
                if response.status_code != 206 or len(data) != span:
                    raise OSError("Incomplete ZIP member range")
            if data[:4] != b"PK\x03\x04":
                raise ValueError("Invalid ZIP member header")
            name_size, extra_size = struct.unpack_from("<HH", data, 26)
            offset = 30 + name_size + extra_size
            payload = data[offset:offset + member.compress_size]
            if member.compress_type == zipfile.ZIP_DEFLATED:
                payload = zlib.decompress(payload, -15)
            if len(payload) != member.file_size or zlib.crc32(payload) != member.CRC:
                raise ValueError("ZIP member checksum mismatch")
            copy_new(io.BytesIO(payload), destination, member.file_size)
            return
        except (requests.RequestException, OSError, zlib.error):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def gif_frames(path):
    import av

    with av.open(str(path), metadata_errors="replace") as source:
        for frame in source.decode(video=0):
            delay = round(frame.duration * frame.time_base * 100)
            yield frame, delay if 0 < delay < 65535 else 10


def gif_to_mp4(path):
    import av

    path = Path(path)
    destination = path.with_name(path.name + ".mp4")
    if destination.is_file():
        return destination
    partial = destination.with_name(destination.name + ".joyai-partial")
    if partial.exists():
        partial = destination.with_name(destination.name + f".joyai-partial-{time.time_ns()}")
    durations = {}
    total = 0
    with av.open(str(partial), "w", format="mp4", options={"movflags": "+faststart", "video_track_timescale": "100"}) as output:
        stream = output.add_stream("libx264", rate=25)
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 100)
        stream.codec_context.thread_count = 1
        stream.options = {"preset": "fast", "crf": "18", "bf": "0"}

        def mux(packets):
            for packet in packets:
                index = round(packet.pts * packet.time_base * 100)
                packet.duration = round(Fraction(durations.pop(index), 100) / packet.time_base)
                output.mux(packet)

        for frame, delay in gif_frames(path):
            if not total:
                stream.width, stream.height = frame.width // 2 * 2, frame.height // 2 * 2
            frame = frame.reformat(width=stream.width, height=stream.height, format="yuv420p")
            frame.pts, frame.time_base, frame.duration = total, Fraction(1, 100), delay
            durations[total] = delay
            total += delay
            mux(stream.encode(frame))
        if not total:
            raise ValueError(f"No frames in GIF: {path}")
        mux(stream.encode())
    partial.rename(destination)
    return destination


def rebuild_tgif(args):
    import av
    import pyarrow as pa

    parquet = Path(args.rebuild_tgif_parquet)
    table = pq.read_table(parquet)
    rows = table.to_pylist()
    root = Path(args.data_root) / "TGIF"
    work = Path(args.output)
    work.mkdir(parents=True, exist_ok=False)
    backups = work / "mp4_before"
    backups.mkdir()
    shutil.copy2(parquet, work / parquet.name)
    paths = sorted((root / "joyai_videos").glob("*.gif"))
    if not paths:
        raise ValueError(f"No local TGIF GIFs: {root}")
    timelines = {}
    print(f"[TGIF] rebuilding {len(paths)} local videos, {len(rows)} QA rows", flush=True)

    def rebuild(path):
        frames = [(float(f.pts * f.time_base), round(f.duration * f.time_base * 100))
                  for f, _ in gif_frames(path)]
        if not frames:
            raise ValueError(f"No frames in GIF: {path}")
        old_starts = [start for start, _ in frames]
        delays = [delay for _, delay in frames]
        old_end = old_starts[-1] + delays[-1] / 100
        normalized = [d if 0 < d < 65535 else 10 for d in delays]
        new_starts = []
        total = 0
        for delay in normalized:
            new_starts.append(total / 100)
            total += delay
        old_mp4 = path.with_name(path.name + ".mp4")
        if old_mp4.exists():
            shutil.copy2(old_mp4, backups / old_mp4.name)
            old_mp4.unlink()
        destination = gif_to_mp4(path)
        with av.open(str(destination), metadata_errors="replace") as video:
            actual = [(round(p.pts * p.time_base * 100), round(p.duration * p.time_base * 100))
                      for p in video.demux(video=0) if p.pts is not None]
            duration = video.duration / av.time_base
        expected = [(round(t * 100), d) for t, d in zip(new_starts, normalized)]
        if actual != expected or abs(duration - total / 100) > 0.001:
            raise ValueError(f"TGIF frame/timing validation failed: {destination}")
        return destination.name, dict(old_starts=old_starts, old_end=old_end,
                                     new_starts=new_starts, new_end=duration,
                                     repaired_delay_frames=sum(a != b for a, b in zip(delays, normalized)))

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(rebuild, path) for path in paths]
            with (work / "media_timing.jsonl").open("x") as handle:
                for n, future in enumerate(as_completed(futures), 1):
                    name, timeline = future.result()
                    timelines[name] = timeline
                    handle.write(json.dumps(dict(video=name, **timeline)) + "\n")
                    if n % 500 == 0 or n == len(paths):
                        handle.flush()
                        print(f"[TGIF] validated {n}/{len(paths)} videos", flush=True)
        changed_times = changed_durations = 0
        with (work / "qa_timing_changes.jsonl").open("x") as handle:
            for row in rows:
                messages = json.loads(row["messages"])
                ref = next(c["video_url"] for m in messages for c in m.get("content", []) if c.get("type") == "video_url")
                timeline = timelines[Path(ref["url"]).name]
                old_starts, new_starts = timeline["old_starts"], timeline["new_starts"]
                old_end, new_end = timeline["old_end"], timeline["new_end"]
                changes = []
                for message in messages:
                    old_time = message.get("time")
                    if old_time is None:
                        continue
                    if old_time < 0 or old_time > old_end + 0.5:
                        raise ValueError(f"QA time outside source GIF: {row['id']}, {old_time}, {old_end}")
                    index = max(0, bisect.bisect_right(old_starts, old_time) - 1)
                    old_next = old_starts[index + 1] if index + 1 < len(old_starts) else old_end
                    new_next = new_starts[index + 1] if index + 1 < len(new_starts) else new_end
                    fraction = min(1.0, max(0.0, (old_time - old_starts[index]) / (old_next - old_starts[index])))
                    new_time = new_starts[index] + fraction * (new_next - new_starts[index])
                    new_time = min(new_time, math.nextafter(new_end, 0))
                    if abs(new_time - old_time) > 1e-6:
                        message["time"] = new_time
                        changes.append(dict(role=message["role"], old=old_time, new=new_time))
                        changed_times += 1
                if row["duration"] != new_end:
                    changed_durations += 1
                if changes or row["duration"] != new_end:
                    handle.write(json.dumps(dict(id=row["id"], old_duration=row["duration"], new_duration=new_end, turns=changes)) + "\n")
                if changes:
                    row["messages"] = json.dumps(messages, ensure_ascii=False)
                row["duration"] = new_end
        replacement = work / "joyai_tgif_rebuilt.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), replacement)
        verified = pq.read_table(replacement)
        if verified.num_rows != table.num_rows or verified.schema != table.schema:
            raise ValueError("TGIF parquet schema or row count changed")
        for old, new in zip(table.to_pylist(), verified.to_pylist()):
            if any(old[k] != new[k] for k in ("id", "realtime", "user_audio")):
                raise ValueError(f"TGIF non-timing fields changed: {old['id']}")
            old_messages, new_messages = json.loads(old["messages"]), json.loads(new["messages"])
            for message in new_messages:
                if message.get("time") is not None and not 0 <= message["time"] < new["duration"]:
                    raise ValueError(f"TGIF QA time validation failed: {new['id']}")
            for messages in (old_messages, new_messages):
                for message in messages:
                    message.pop("time", None)
            if old_messages != new_messages:
                raise ValueError(f"TGIF question/answer content changed: {old['id']}")
        pending = parquet.with_name(parquet.name + ".tgif-rebuild")
        with pending.open("xb") as destination, replacement.open("rb") as source:
            shutil.copyfileobj(source, destination)
        pending.replace(parquet)
        summary = dict(videos=len(timelines), qa_rows=len(rows),
                       repaired_delay_videos=sum(t["repaired_delay_frames"] > 0 for t in timelines.values()),
                       changed_durations=changed_durations, changed_turn_times=changed_times,
                       parquet=str(parquet), backups=str(work))
        with (work / "summary.json").open("x") as handle:
            json.dump(summary, handle, indent=2)
        print("[TGIF] complete", json.dumps(summary), flush=True)
    except BaseException:
        for backup in backups.iterdir():
            shutil.copy2(backup, root / "joyai_videos" / backup.name)
        shutil.copy2(work / parquet.name, parquet)
        raise


def download_remote(url, destination):
    destination = Path(destination)
    with RemoteFile(url) as remote:
        if destination.exists():
            if destination.stat().st_size != remote.size:
                raise ValueError(f"Unexpected existing file size: {destination}")
            return str(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".joyai-partial")
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > remote.size:
            raise ValueError(f"Unexpected partial file size: {partial}")
        if offset < remote.size:
            official_charades = "ai2-public-datasets.s3" in url
            chunk_size = (1 if official_charades else 64) * 1024 * 1024
            workers = 8 if official_charades else 4

            def fetch(start):
                end = min(start + chunk_size, remote.size) - 1
                for attempt in range(5):
                    try:
                        with remote.session.get(
                            remote.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(60, 120),
                        ) as response:
                            response.raise_for_status()
                            data = response.content
                            if response.status_code != 206 or len(data) != end - start + 1:
                                raise OSError("Incomplete download range")
                            return data
                    except (requests.RequestException, OSError):
                        if attempt == 4:
                            raise
                        time.sleep(2 ** attempt)

            with partial.open("ab" if offset else "xb") as handle:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for start in range(offset, remote.size, chunk_size * workers):
                        for chunk in pool.map(fetch, range(start, min(start + chunk_size * workers, remote.size), chunk_size)):
                            handle.write(chunk)
        if partial.stat().st_size != remote.size:
            raise OSError(f"Incomplete download: {partial}")
        try:
            os.link(partial, destination)
        except FileExistsError:
            if not os.path.samefile(partial, destination):
                raise
        return str(destination)


class MultipartFile(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.handle = None

    def read(self, size=-1):
        chunks = []
        remaining = size
        while remaining != 0:
            if self.handle is None:
                path = next(self.paths, None)
                if path is None:
                    break
                self.handle = open(path, "rb")
            data = self.handle.read(remaining)
            if data:
                chunks.append(data)
                if remaining > 0:
                    remaining -= len(data)
            else:
                self.handle.close()
                self.handle = None
        return b"".join(chunks)

    def close(self):
        if self.handle is not None:
            self.handle.close()
        super().close()


class MultipartZipFile(io.RawIOBase):
    def __init__(self, paths):
        self.handles = [open(path, "rb") for path in paths]
        self.offsets = [0]
        for handle in self.handles:
            self.offsets.append(self.offsets[-1] + os.fstat(handle.fileno()).st_size)
        self.pos = 0

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.offsets[-1] + offset
        return self.pos

    def read(self, size=-1):
        remaining = min(size if size >= 0 else self.offsets[-1], self.offsets[-1] - self.pos)
        chunks = []
        while remaining > 0:
            index = bisect.bisect_right(self.offsets, self.pos) - 1
            handle = self.handles[index]
            handle.seek(self.pos - self.offsets[index])
            data = handle.read(min(remaining, self.offsets[index + 1] - self.pos))
            if not data:
                raise OSError("Incomplete multipart ZIP")
            chunks.append(data)
            self.pos += len(data)
            remaining -= len(data)
        return b"".join(chunks)

    def close(self):
        for handle in self.handles:
            handle.close()
        super().close()


def main(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "prepare_report.json"
    index_path = output / "media_index.jsonl"
    if report_path.exists() or index_path.exists():
        raise FileExistsError(output)
    selected = set(args.sources)
    names = defaultdict(set)
    for filename in JSON_FILES:
        if filename.startswith("background/"):
            continue
        for row in iter_rows(os.path.join(HF_SNAPSHOT, filename)):
            if row.get("source") in selected:
                names[row["source"]].add(row["video_name"])
    print("[prepare] requested videos", {s: len(v) for s, v in names.items()}, flush=True)
    mappings = {}
    failures = []
    repositories = {}

    def add(source, name, root, path, start=None, end=None, row_id=None):
        if not os.path.isfile(os.path.join(root, path)):
            return
        row = {"source": source, "video_name": name, "root": str(root), "path": path}
        if start is not None:
            row.update(start=start, end=end)
        key = (source, name, row_id)
        if row_id is not None:
            row["row_id"] = row_id
        if key in mappings and mappings[key] != row:
            raise ValueError(f"Conflicting video mapping: {key}")
        mappings[key] = row

    def info(repo, repo_type="dataset"):
        key = (repo_type, repo)
        if key not in repositories:
            api = HfApi()
            for attempt in range(5):
                try:
                    repositories[key] = api.repo_info(repo, repo_type=repo_type, files_metadata=True)
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(5 * (attempt + 1))
        return repositories[key]

    def download(repo, filename, root, repo_type="dataset"):
        revision = info(repo, repo_type).sha
        for attempt in range(5):
            try:
                if repo_type == "model" and repo == "mhan/shot2story-videos":
                    destination = Path(root) / filename
                    return download_remote(hf_url(repo, filename, revision, repo_type), destination)
                return hf_hub_download(repo, filename, repo_type=repo_type, revision=revision, local_dir=str(root))
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))

    def parallel(jobs, function):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(function, job): job for job in jobs}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as error:
                    failures.append({"job": str(futures[future]), "error": type(error).__name__})
                    print("[prepare] failed", str(futures[future])[:160], type(error).__name__, flush=True)

    kinetics = selected & {"Kinetics-400", "Kinetics-600", "Kinetics-700"}
    if kinetics:
        archives = defaultdict(list)
        archive_names = defaultdict(list)
        for path in sorted(glob.glob(f"{DATA_ROOT}/Kinetics-700/*.zip")):
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    if member.filename.endswith(".mp4"):
                        archive_names[os.path.basename(member.filename)].append((path, member.filename, member.file_size))
        targets = defaultdict(list)
        for source in kinetics - {"Kinetics-400"}:
            for name in names[source]:
                if name in archive_names:
                    targets[name].append((source, name))
        k400 = defaultdict(set)
        for path in glob.glob(f"{DATA_ROOT}/kinetics-400-targz/annotations/*.csv"):
            with open(path) as handle:
                for row in csv.DictReader(handle):
                    k400[row["youtube_id"]].add(
                        f"{row['youtube_id']}_{int(row['time_start']):06d}_{int(row['time_end']):06d}.mp4"
                    )
        for name in names["Kinetics-400"]:
            candidates = k400[os.path.splitext(name)[0]]
            if len(candidates) == 1:
                candidate = next(iter(candidates))
                if candidate in archive_names:
                    targets[candidate].append(("Kinetics-400", name))
        root = Path(args.data_root) / "Kinetics-JoyAI"
        for name, aliases in targets.items():
            path, member, size = archive_names[name][0]
            archives[path].append((name, member, size, aliases))

        def extract_kinetics(job):
            path, members = job
            with zipfile.ZipFile(path) as archive:
                for name, member, size, aliases in members:
                    with archive.open(member) as stream:
                        copy_new(stream, root / name, size)
                    for source, original in aliases:
                        add(source, original, root, name)
            print("[prepare] kinetics", os.path.basename(path), len(members), flush=True)

        parallel(list(archives.items()), extract_kinetics)
        if "Kinetics-400" in selected:
            unresolved = {
                candidate: name for name in names["Kinetics-400"]
                if ("Kinetics-400", name, None) not in mappings
                for candidate in k400[os.path.splitext(name)[0]]
                if len(k400[os.path.splitext(name)[0]]) == 1
            }

            def extract_k400(path):
                count = 0
                with tarfile.open(path, "r|gz") as archive:
                    for member in archive:
                        base = os.path.basename(member.name)
                        if member.isfile() and base in unresolved:
                            with archive.extractfile(member) as stream:
                                copy_new(stream, root / base, member.size)
                            add("Kinetics-400", unresolved[base], root, base)
                            count += 1
                print("[prepare] k400", path.split("/")[-2:], count, flush=True)

            parallel(sorted(glob.glob(f"{DATA_ROOT}/kinetics-400-targz/*/*.tar.gz")), extract_k400)
        if "Kinetics-600" in selected:
            repo = "mteb/kinetics-600"
            root = Path(args.data_root) / "Kinetics-600"

            def extract_k600(filename):
                path = download(repo, filename, root)
                for batch in pq.ParquetFile(path).iter_batches(columns=["video"], batch_size=16):
                    for row in batch.column(0).to_pylist():
                        name = os.path.basename(row["path"])
                        if name in names["Kinetics-600"] and ("Kinetics-600", name, None) not in mappings:
                            copy_new(io.BytesIO(row["bytes"]), root / "videos" / name, len(row["bytes"]))
                            add("Kinetics-600", name, root, "videos/" + name)

            parallel([f.rfilename for f in info(repo).siblings if f.rfilename.endswith(".parquet")], extract_k600)

    for source, repo, folder in [("EgoLife", "lmms-lab/EgoLife", "EgoLife"), ("gui_world", "ONE-Lab/GUI-World", "GUI-World"), ("MovieChat", "Enxin/MovieChat-1K_train", "MovieChat"), ("OmniStar-RNG", "yzy666/OmniStar-RNG", "OmniStar")]:
        aliases = {"gui_world": ["gui_world", "GUI-World"], "OmniStar-RNG": ["OmniStar-RNG", "omnistar"]}
        sources = [s for s in aliases.get(source, [source]) if s in selected]
        if not sources:
            continue
        root = Path(args.data_root) / folder
        files = defaultdict(list)
        for file in info(repo).siblings:
            if file.rfilename.endswith((".mp4", ".mov")):
                files[os.path.basename(file.rfilename)].append(file.rfilename)
        jobs = set()
        for current in sources:
            for name in names[current]:
                candidate = name + ".mp4" if source in {"MovieChat", "OmniStar-RNG"} and not name.endswith(".mp4") else name
                if len(files[candidate]) == 1:
                    jobs.add(files[candidate][0])

        def direct(filename):
            download(repo, filename, root)
            name = os.path.basename(filename)
            for current in sources:
                if name in names[current]:
                    add(current, name, root, filename)
                if source in {"MovieChat", "OmniStar-RNG"} and name.removesuffix(".mp4") in names[current]:
                    add(current, name.removesuffix(".mp4"), root, filename)

        parallel(sorted(jobs), direct)

        if source == "gui_world":
            annotations = defaultdict(set)

            def strings(value):
                if isinstance(value, str):
                    yield value.strip().lower()
                elif isinstance(value, dict):
                    for item in value.values():
                        yield from strings(item)
                elif isinstance(value, list):
                    for item in value:
                        yield from strings(item)

            for file in info(repo).siblings:
                if file.rfilename.startswith("Annotation/") and file.rfilename.endswith(".jsonl"):
                    path = download(repo, file.rfilename, root)
                    with open(path) as handle:
                        for line in handle:
                            row = json.loads(line)
                            for text in strings(row):
                                if len(text) > 10:
                                    annotations[text].add(row["video_path"])
            row_mappings = []
            for filename in JSON_FILES:
                if filename.startswith("background/"):
                    continue
                stem = filename.replace("/", "_").replace(".json", "")
                for index, row in enumerate(iter_rows(os.path.join(HF_SNAPSHOT, filename))):
                    if row.get("source") not in sources:
                        continue
                    hits = set()
                    for text in strings(row.get("response")):
                        hits.update(annotations[text])
                    hits = {hit for hit in hits if os.path.basename(hit) == row["video_name"]}
                    if len(hits) == 1:
                        row_mappings.append((row["source"], row["video_name"], next(iter(hits)), f"joyai-{stem}-{index}"))
            parallel(sorted({row[2] for row in row_mappings} - jobs), lambda path: download(repo, path, root))
            for current, name, path, row_id in row_mappings:
                add(current, name, root, path, row_id=row_id)

    zip_sources = {
        "TextVR": ("shenxq/VideoChat2", "textvr.zip", "VideoChat2"),
        "DiDeMo": ("shenxq/VideoChat2", "didemo.zip", "VideoChat2"),
        "MovieChat": ("shenxq/VideoChat2", "moviechat.zip", "VideoChat2"),
        "CLEVRER": ("pengxiang/clevrer", "video_train.zip", "VideoChat2"),
        "VideoChat2": ("ynhe/videochat2_data", "videochat2_conversation_videos.zip", "VideoChat2"),
        "egoqa": ("ynhe/videochat2_data", "egoqa_split_videos.zip", "VideoChat2"),
    }
    for source in selected & zip_sources.keys():
        repo, filename, folder = zip_sources[source]
        root = Path(args.data_root) / folder
        path = download(repo, filename, root)
        with zipfile.ZipFile(path) as archive:
            members = defaultdict(list)
            for member in archive.infolist():
                if not member.is_dir():
                    name = os.path.basename(member.filename)
                    if source == "egoqa":
                        name = os.path.basename(os.path.dirname(member.filename)) + "_" + name
                    members[name].append(member)
                    if source == "TextVR" and member.filename.replace("/", "_") != name:
                        members[member.filename.replace("/", "_")].append(member)
                    if source == "DiDeMo":
                        stem = os.path.splitext(name)[0]
                        members[stem].append(member)
            for name in names[source]:
                if (source, name, None) in mappings:
                    continue
                candidates = members[name if source != "MovieChat" or name.endswith(".mp4") else name + ".mp4"]
                if not candidates and source == "DiDeMo":
                    stem = re.sub(r"\.(mp4|mov|avi|3gp|webm|m4v)\.mp4$", "", name)
                    candidates = members[stem]
                if len(candidates) != 1:
                    continue
                member = candidates[0]
                rel = f"joyai_videos/{source}/" + name
                with archive.open(member) as stream:
                    copy_new(stream, root / rel, member.file_size)
                add(source, name, root, rel)
        print("[prepare] zip", source, sum(s == source for s, *_ in mappings), flush=True)

    if "youcook2" in selected:
        repo = "ynhe/videochat2_data"
        root = Path(args.data_root) / "VideoChat2"
        parts = ["youcook_split_videos.zip.partaa", "youcook_split_videos.zip.partab"]
        parallel(parts, lambda filename: download(repo, filename, root))
        if all((root / name).is_file() for name in parts):
            with MultipartZipFile([root / name for name in parts]) as stream:
                with zipfile.ZipFile(stream) as archive:
                    members = defaultdict(list)
                    for member in archive.infolist():
                        if member.filename.endswith(".mp4"):
                            components = member.filename.split("/")
                            if "training" in components or "validation" in components:
                                index = next(i for i, c in enumerate(components) if c in {"training", "validation"})
                                name = "_".join(components[index:])
                                members[name].append(member)
                    for name in names["youcook2"]:
                        candidates = members[name]
                        if len(candidates) != 1:
                            continue
                        member = candidates[0]
                        rel = "joyai_videos/youcook2/" + member.filename
                        with archive.open(member) as video:
                            copy_new(video, root / rel, member.file_size)
                        add("youcook2", name, root, rel)

    range_zip_sources = {
        "EgoSchema": ("lmms-eval/egoschema", "videos_chunked_", "EgoSchema"),
        "EgoTaskQA": ("eyuansu71/EgoTaskQA", "data/qa_videos.zip", "EgoTaskQA"),
    }
    for source in selected & range_zip_sources.keys():
        repo, prefix, folder = range_zip_sources[source]
        root = Path(args.data_root) / folder
        files = [f.rfilename for f in info(repo).siblings if f.rfilename.startswith(prefix) and f.rfilename.endswith(".zip")]

        members = []
        remotes = {}
        for filename in files:
            remote = RemoteFile(hf_url(repo, filename, info(repo).sha))
            remotes[filename] = remote
            with zipfile.ZipFile(remote) as archive:
                offsets = sorted({m.header_offset for m in archive.infolist()} | {archive.start_dir})
                spans = {start: end - start for start, end in zip(offsets, offsets[1:])}
                for member in archive.infolist():
                    name = os.path.basename(member.filename)
                    if name in names[source]:
                        members.append((filename, member, spans[member.header_offset]))

        def extract_range_member(job):
            filename, member, span = job
            name = os.path.basename(member.filename)
            destination = root / "joyai_videos" / name
            if destination.is_file():
                if destination.stat().st_size != member.file_size:
                    raise ValueError(f"Unexpected existing file size: {destination}")
            else:
                extract_remote_member(remotes[filename], member, span, destination)
            add(source, name, root, "joyai_videos/" + name)

        try:
            parallel(members, extract_range_member)
        finally:
            for remote in remotes.values():
                remote.close()
        print("[prepare] range zip", source, len(members), flush=True)

    if "Vript" in selected:
        repo = "Mutonix/Vript"
        root = Path(args.data_root) / "Vript"
        files = [f.rfilename for f in info(repo).siblings if f.rfilename.startswith(("vript_long_videos_clips/", "vript_short_videos_clips/")) and f.rfilename.endswith(".zip")]

        def vript(filename):
            cached = root / "joyai_archive_index" / (filename.replace("/", "_") + ".json")
            if cached.is_file():
                members = json.loads(cached.read_text())
                for name, size in members:
                    destination = root / "joyai_clips" / name
                    if not destination.is_file() or destination.stat().st_size != size:
                        raise ValueError(f"Missing indexed Vript clip: {name}")
                    add("Vript", name, root, "joyai_clips/" + name)
                return
            with RemoteFile(hf_url(repo, filename, info(repo).sha)) as remote:
                with zipfile.ZipFile(remote) as archive:
                    selected_members = [m for m in archive.infolist() if os.path.basename(m.filename) in names["Vript"]]
                    offsets = sorted({m.header_offset for m in archive.infolist()} | {archive.start_dir})
                    spans = {start: end - start for start, end in zip(offsets, offsets[1:])}

                    def extract(member):
                        name = os.path.basename(member.filename)
                        destination = root / "joyai_clips" / name
                        if destination.is_file():
                            if destination.stat().st_size != member.file_size:
                                raise ValueError(f"Unexpected existing file size: {destination}")
                        else:
                            extract_remote_member(remote, member, spans[member.header_offset], destination)
                        add("Vript", name, root, "joyai_clips/" + name)
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        list(pool.map(extract, selected_members))
            cached.parent.mkdir(parents=True, exist_ok=True)
            with cached.open("x") as handle:
                json.dump([(os.path.basename(member.filename), member.file_size) for member in selected_members], handle)
            print("[prepare] vript", filename, len(selected_members), flush=True)

        parallel(files, vript)

    multipart_sources = {
        "TGIF": ("Hoar012/train_tgif", "dataset", "tgif_part_", "TGIF"),
        "shot2story": ("mhan/shot2story-videos", "model", "release_134k_videos.tar.gz.", "shot2story"),
    }
    for source in selected & multipart_sources.keys():
        repo, kind, prefix, folder = multipart_sources[source]
        root = Path(args.data_root) / folder
        parts = [f.rfilename for f in info(repo, kind).siblings if f.rfilename.startswith(prefix)]
        parallel(sorted(parts), lambda filename: download(repo, filename, root, kind))
        if not all((root / name).is_file() for name in parts):
            continue
        count = 0
        with MultipartFile([root / name for name in sorted(parts)]) as stream:
            with tarfile.open(fileobj=stream, mode="r|*") as archive:
                for member in archive:
                    name = os.path.basename(member.name)
                    if member.isfile() and name in names[source]:
                        destination = root / "joyai_videos" / name
                        if not destination.is_file():
                            with archive.extractfile(member) as video:
                                copy_new(video, destination, member.size)
                        video_path = destination
                        if source == "TGIF" and name.endswith(".gif"):
                            video_path = gif_to_mp4(destination)
                        add(source, name, root, video_path.relative_to(root).as_posix())
                        count += 1
                        if count % 1000 == 0:
                            print("[prepare] multipart", source, count, flush=True)

    if "CharadesEgo" in selected:
        repo = "Zzitang/CharadesEgo"
        root = Path(args.data_root) / "CharadesEgo"
        for filename in [f.rfilename for f in info(repo).siblings if f.rfilename.endswith(".zip")]:
            path = download(repo, filename, root)
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    if not member.filename.endswith(".mp4"):
                        continue
                    name = os.path.basename(member.filename)
                    originals = [name, name.removesuffix(".mp4")]
                    originals = [name for name in originals if name in names["CharadesEgo"]]
                    if not originals:
                        continue
                    rel = "joyai_videos/" + name
                    with archive.open(member) as stream:
                        copy_new(stream, root / rel, member.file_size)
                    for original in originals:
                        add("CharadesEgo", original, root, rel)
        path = download_remote(
            "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/CharadesEgo_v1_480.tar",
            root / "CharadesEgo_v1_480.tar",
        )
        with tarfile.open(path, "r|") as archive:
            for member in archive:
                name = os.path.basename(member.name)
                if not member.isfile() or not name.endswith(".mp4"):
                    continue
                originals = [name, name.removesuffix(".mp4")]
                originals = [name for name in originals if name in names["CharadesEgo"]]
                if not originals:
                    continue
                rel = "joyai_videos/" + name
                if not (root / rel).is_file():
                    with archive.extractfile(member) as stream:
                        copy_new(stream, root / rel, member.size)
                for original in originals:
                    add("CharadesEgo", original, root, rel)
        failures.append({"source": "CharadesEgo", "error": "JoyAI action_N numbering does not match the official action ordering; original clip mapping is required"})

    with index_path.open("x") as handle:
        for key in sorted(mappings, key=lambda item: (item[0], item[1], item[2] or "")):
            handle.write(json.dumps(mappings[key], ensure_ascii=False) + "\n")
    counts = Counter(source for source, *_ in mappings)
    with report_path.open("x") as handle:
        json.dump({"requested": {s: len(v) for s, v in names.items()}, "resolved": dict(counts), "failures": failures}, handle, ensure_ascii=False, indent=2)
    print("[prepare] resolved", dict(counts), "failures", len(failures), "index", index_path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/frankweiliu/kckczhang/data")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rebuild-tgif-parquet", help="Rebuild local TGIF MP4s and replace this parquet")
    args = parser.parse_args()
    if args.rebuild_tgif_parquet:
        rebuild_tgif(args)
    elif args.sources:
        main(args)
    else:
        parser.error("--sources or --rebuild-tgif-parquet is required")
