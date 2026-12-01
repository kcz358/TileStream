#!/usr/bin/env python3
"""Download training parquet and its source videos into the training YAML layout."""

from __future__ import annotations

import argparse
import bisect
import fnmatch
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq
import yaml
from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_download


REPO_ROOT = Path(__file__).resolve().parents[2]
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".gif", ".3gp"}


def relative_path(value):
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError(f"Expected a relative media path, got {value!r}")
    return path.as_posix()


def destination(root, name):
    path = root / relative_path(name)
    path.resolve().relative_to(root.resolve())
    return path


def complete(path):
    return path.is_file() and path.stat().st_size > 0


def copy_new(stream, path, size):
    if size <= 0:
        raise ValueError(f"Empty source file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".download.lock"):
        if path.exists():
            if path.stat().st_size != size:
                raise ValueError(f"Existing file has a different size: {path}")
            return
        partial = path.with_name(path.name + ".download-partial")
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            raise ValueError(f"Oversized partial file: {partial}")
        remaining = offset
        if remaining:
            with partial.open("rb") as previous:
                while remaining:
                    chunk = stream.read(min(remaining, 1024 * 1024))
                    if not chunk or chunk != previous.read(len(chunk)):
                        raise OSError(f"Partial file does not match source: {partial}")
                    remaining -= len(chunk)
        with partial.open("ab") as output:
            remaining = size - offset
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise OSError(f"Truncated source for {path}")
                output.write(chunk)
                remaining -= len(chunk)
        os.link(partial, path)
        partial.unlink()


class MultipartFile(io.RawIOBase):
    """Seek over split archives without creating another full-size copy."""

    def __init__(self, paths):
        super().__init__()
        self.paths = paths
        self.offsets = [0]
        for path in paths:
            self.offsets.append(self.offsets[-1] + Path(path).stat().st_size)
        self.pos = 0
        self.index = None
        self.handle = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        position = (0, self.pos, self.offsets[-1])[whence] + offset
        if position < 0:
            raise ValueError("Negative archive offset")
        self.pos = position
        return position

    def read(self, size=-1):
        remaining = max(0, min(size if size >= 0 else self.offsets[-1], self.offsets[-1] - self.pos))
        chunks = []
        while remaining:
            index = bisect.bisect_right(self.offsets, self.pos) - 1
            if index != self.index:
                if self.handle:
                    self.handle.close()
                self.handle = open(self.paths[index], "rb")
                self.index = index
            self.handle.seek(self.pos - self.offsets[index])
            chunk = self.handle.read(min(remaining, self.offsets[index + 1] - self.pos))
            if not chunk:
                raise OSError("Truncated multipart archive")
            chunks.append(chunk)
            self.pos += len(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def close(self):
        if self.handle:
            self.handle.close()
        super().close()


def gif_to_mp4(source, target):
    import av

    if complete(target):
        return
    with FileLock(str(target) + ".download.lock"):
        if complete(target):
            return
        partial = target.with_name(target.name + ".convert-partial")
        durations = {}
        total = 0
        with av.open(str(source)) as video, av.open(
            str(partial), "w", format="mp4", options={"movflags": "+faststart", "video_track_timescale": "100"}
        ) as output:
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

            for frame in video.decode(video=0):
                delay = round(frame.duration * frame.time_base * 100)
                delay = delay if 0 < delay < 65535 else 10
                if not total:
                    stream.width, stream.height = max(2, frame.width // 2 * 2), max(2, frame.height // 2 * 2)
                frame = frame.reformat(width=stream.width, height=stream.height, format="yuv420p")
                frame.pts, frame.time_base, frame.duration = total, Fraction(1, 100), delay
                durations[total] = delay
                total += delay
                mux(stream.encode(frame))
            if not total:
                raise ValueError(f"No frames in GIF: {source}")
            mux(stream.encode())
        with av.open(str(partial)) as result:
            if result.duration is None or abs(result.duration / av.time_base - total / 100) > 0.01:
                raise ValueError(f"GIF conversion changed duration: {source}")
        os.link(partial, target)
        partial.unlink()


def media_references(path):
    refs = set()
    parquet = pq.ParquetFile(path)
    columns = [name for name in ("messages", "user_audio") if name in parquet.schema_arrow.names]
    if "messages" not in columns:
        raise ValueError(f"Missing messages column: {path}")
    for batch in parquet.iter_batches(columns=columns, batch_size=1024):
        for row in batch.to_pylist():
            messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
            for message in messages:
                content = message.get("content") or []
                if not isinstance(content, list):
                    continue
                for item in content:
                    for field in ("video_url", "audio_url", "image_url"):
                        ref = item.get(field)
                        if ref:
                            refs.add(relative_path(ref["url"] if isinstance(ref, dict) else ref))
            for audio in row.get("user_audio") or []:
                refs.add(relative_path(audio["path"]))
    if not refs:
        raise ValueError(f"No media references in {path}")
    return refs


class Hub:
    def __init__(self, cache_dir):
        self.api = HfApi()
        self.cache_dir = cache_dir
        self.infos = {}

    def info(self, repo, revision="main"):
        key = repo, revision
        if key not in self.infos:
            info = self.api.dataset_info(repo, revision=revision)
            self.infos[key] = info.sha, sorted(file.rfilename for file in info.siblings)
        return self.infos[key]

    def download(self, repo, revision, filename):
        return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision, cache_dir=self.cache_dir))


def candidates(member, recipe, archive=""):
    name = relative_path(member)
    path = PurePosixPath(name)
    base = path.name
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        return set()
    layout = recipe["layout"]
    if layout == "relative":
        return {name}
    if layout == "llava":
        return {name, (PurePosixPath(archive).parent / name).as_posix()}
    if layout == "timelens":
        return {name, "videos/" + name}
    if layout == "livecc":
        return {"video/youtube/" + base.replace("_2fps.mp4", "_2.0fps.mp4")}
    if layout == "tgif":
        return {"joyai_videos/" + base + ".mp4"} if base.endswith(".gif") else set()
    if layout == "activitynet":
        return {base, "activity_" + base}
    names = {base}
    if layout == "textvr":
        names.add(name.replace("/", "_"))
    elif layout == "egoqa":
        names = {path.parent.name + "_" + base}
    elif layout == "didemo":
        names.update({path.stem + suffix + ".mp4" for suffix in VIDEO_SUFFIXES})
    elif layout != "basename":
        raise ValueError(f"Unknown layout: {layout}")
    return {(PurePosixPath(prefix) / value).as_posix() for prefix in recipe.get("prefixes", [""]) for value in names}


def targets_for(recipe, refs, archive=""):
    if recipe["layout"] == "llava" and archive:
        prefix = str(PurePosixPath(archive).parent) + "/"
        return {ref for ref in refs if ref.startswith(prefix)}
    if recipe["layout"] == "timelens" and archive:
        prefix = "videos/" + PurePosixPath(archive).parent.name + "/"
        return {ref for ref in refs if ref.startswith(prefix)}
    if "prefixes" in recipe:
        return {ref for ref in refs if str(PurePosixPath(ref).parent) in recipe["prefixes"]}
    return refs


def archive_jobs(files, recipe):
    groups = defaultdict(list)
    selected = [name for name in files if any(fnmatch.fnmatchcase(name, pattern) for pattern in recipe["patterns"])]
    if not selected:
        raise ValueError(f"No files match {recipe['patterns']} in {recipe['repo']}")
    if recipe.get("multipart"):
        return [(recipe["multipart"], sorted(selected))]
    for name in selected:
        match = re.fullmatch(r"(.+\.(?:tar\.gz|tar|zip))\.(?:part)?[0-9a-z]+", name)
        if match:
            groups[match[1]].append(name)
        else:
            groups[name].append(name)
    return [("zip" if name.endswith(".zip") else "parquet" if name.endswith(".parquet") else "tar", sorted(parts))
            for name, parts in sorted(groups.items())]


def materialize(stream, size, target, recipe):
    if recipe["layout"] == "tgif":
        gif = target.with_suffix("")
        copy_new(stream, gif, size)
        gif_to_mp4(gif, target)
    else:
        copy_new(stream, target, size)


def extract_archive(paths, kind, recipe, root, wanted, archive_name):
    written = set()
    with MultipartFile(paths) as joined:
        if kind == "zip":
            with zipfile.ZipFile(joined) as archive:
                matches = defaultdict(list)
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    for ref in candidates(member.filename, recipe, archive_name) & wanted:
                        matches[ref].append(member)
                for ref, members in matches.items():
                    if len(members) != 1:
                        raise ValueError(f"Ambiguous ZIP member for {ref}: {archive_name}")
                    with archive.open(members[0]) as stream:
                        materialize(stream, members[0].file_size, destination(root, ref), recipe)
                    written.add(ref)
        else:
            with tarfile.open(fileobj=joined, mode="r|*") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    refs = candidates(member.name, recipe, archive_name) & wanted
                    if refs:
                        if refs & written:
                            raise ValueError(f"Duplicate TAR member: {member.name}")
                        first, *aliases = sorted(refs)
                        target = destination(root, first)
                        with archive.extractfile(member) as stream:
                            materialize(stream, member.size, target, recipe)
                        original = target.with_suffix("") if recipe["layout"] == "tgif" else target
                        for ref in aliases:
                            with original.open("rb") as stream:
                                materialize(stream, member.size, destination(root, ref), recipe)
                        written.update(refs)
    return written


def extract_finevideo(path, root, wanted):
    written = set()
    for batch in pq.ParquetFile(path).iter_batches(columns=["json", "mp4"], batch_size=1):
        row = batch.to_pylist()[0]
        metadata = json.loads(row["json"]) if isinstance(row["json"], str) else row["json"]
        ref = "videos/" + relative_path(metadata["original_video_filename"])
        if ref in wanted:
            data = row["mp4"]
            copy_new(io.BytesIO(data), destination(root, ref), len(data))
            encoded = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
            meta = destination(root, "metadata/" + str(PurePosixPath(ref).with_suffix(".json").name))
            copy_new(io.BytesIO(encoded), meta, len(encoded))
            written.add(ref)
    return written


def download_media(hub, recipe, root, refs, workers, state_dir):
    pending = {ref for ref in targets_for(recipe, refs) if not complete(destination(root, ref))}
    if not pending:
        return
    revision, files = hub.info(recipe["repo"], recipe.get("revision", "main"))
    if "patterns" not in recipe:
        matches = defaultdict(list)
        for filename in files:
            if PurePosixPath(filename).suffix.lower() in VIDEO_SUFFIXES:
                for ref in candidates(filename, recipe) & pending:
                    matches[ref].append(filename)

        def direct(item):
            ref, names = item
            if len(names) != 1:
                raise ValueError(f"Ambiguous Hub path for {ref}: {names}")
            path = hub.download(recipe["repo"], revision, names[0])
            with path.open("rb") as stream:
                copy_new(stream, destination(root, ref), path.stat().st_size)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(direct, sorted(matches.items())))
        return
    signature = hashlib.sha256("\n".join(sorted(refs)).encode()).hexdigest()
    for kind, names in archive_jobs(files, recipe):
        if not pending:
            break
        wanted = targets_for(recipe, refs, names[0])
        if pending.isdisjoint(wanted):
            continue
        key = json.dumps([recipe, revision, names, signature], sort_keys=True)
        receipt = state_dir / (hashlib.sha256(key.encode()).hexdigest() + ".json")
        if receipt.is_file():
            previous = json.loads(receipt.read_text())
            if pending.isdisjoint(previous):
                continue
        print(f"[{root.name}] {recipe['repo']} @ {revision[:12]}: {names[0]}", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            paths = list(pool.map(lambda name: hub.download(recipe["repo"], revision, name), names))
        written = extract_finevideo(paths[0], root, wanted) if kind == "parquet" else extract_archive(paths, kind, recipe, root, wanted, names[0])
        pending.difference_update(written)
        state_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(sorted(written)).encode()
        if not receipt.exists():
            copy_new(io.BytesIO(payload), receipt, len(payload))
        print(f"[{root.name}] matched {len(written)} videos", flush=True)


def load_entries(config, root, selected):
    entries = yaml.safe_load(config.read_text())["dataset_config"]["datasets"]
    sources = {Path(entry["data_folder"]).name for entry in entries}
    if selected and set(selected) - sources:
        raise ValueError(f"Unknown sources: {sorted(set(selected) - sources)}")
    result = []
    for entry in entries:
        source = Path(entry["data_folder"]).name
        if not selected or source in selected:
            result.append((source, root / entry["path"], root / entry["data_folder"]))
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "scripts/train/tilestream_qwen3_5_9b.yaml")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Base for relative paths in the training YAML")
    parser.add_argument("--parquet-repo", default="kcz358/TileStream-Data")
    parser.add_argument("--revision", default="main", help="Prepared parquet repository revision")
    parser.add_argument("--sources", nargs="+", help="Source folder names from the training YAML")
    parser.add_argument("--skip-unavailable", action="store_true",
                        help="Download all parquet but skip media sources without a public HF repository")
    parser.add_argument("--source-config", type=Path, default=Path(__file__).with_name("sources.yaml"))
    parser.add_argument("--media-repo", action="append", default=[], metavar="SOURCE=REPO[@REVISION]",
                        help="Override a source with a HF repo containing videos in the parquet-relative layout")
    parser.add_argument("--cache-dir", type=Path, help="HF download cache; defaults to HF_HOME/HF_HUB_CACHE")
    parser.add_argument("--workers", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--parquet-only", action="store_true")
    modes.add_argument("--verify-only", action="store_true", help="Check local parquet and media without network access")
    modes.add_argument("--plan", action="store_true", help="Show repository files without downloading dataset payloads")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def main(args):
    entries = load_entries(args.config, args.root, args.sources)
    recipes = yaml.safe_load(args.source_config.read_text())
    for override in args.media_repo:
        source, separator, repo = override.partition("=")
        if not separator or source not in recipes or not repo:
            raise ValueError(f"Invalid --media-repo: {override}")
        repo, _, revision = repo.partition("@")
        recipes[source] = [{"repo": repo, "revision": revision or "main", "layout": "relative"}]
    selected = sorted({source for source, _, _ in entries})
    unavailable = [source for source in selected if not recipes.get(source)]
    if unavailable and not (args.parquet_only or args.verify_only or args.plan or args.skip_unavailable):
        raise ValueError("No public Hugging Face original-video data is currently available for: "
                         + ", ".join(unavailable) + ". Use --skip-unavailable to prepare the other media sources.")
    hub = Hub(args.cache_dir)
    if args.plan:
        print(f"Parquet: {args.parquet_repo} @ {args.revision}")
        for source in selected:
            print(f"\n{source}: {sum(s == source for s, _, _ in entries)} parquet files")
            if not recipes.get(source):
                print("  No public Hugging Face original-video data is currently available")
            for recipe in recipes[source]:
                revision, files = hub.info(recipe["repo"], recipe.get("revision", "main"))
                count = sum(len(names) for _, names in archive_jobs(files, recipe)) if "patterns" in recipe else sum(PurePosixPath(name).suffix.lower() in VIDEO_SUFFIXES for name in files)
                print(f"  {recipe['repo']} @ {revision}: {count} source files")
        return 0
    absent = [path for _, path, _ in entries if not complete(path)]
    if absent and not args.verify_only:
        revision, filenames = hub.info(args.parquet_repo, args.revision)
        index = defaultdict(list)
        for name in filenames:
            index[PurePosixPath(name).name].append(name)
        for path in absent:
            matches = index[path.name]
            if len(matches) != 1:
                raise ValueError(f"Expected one {path.name} in {args.parquet_repo}; found {len(matches)}")
            cached = hub.download(args.parquet_repo, revision, matches[0])
            with cached.open("rb") as stream:
                copy_new(stream, path, cached.stat().st_size)
    refs_by_source = defaultdict(set)
    roots = {}
    for source, path, root in entries:
        if source in roots and roots[source] != root:
            raise ValueError(f"Multiple media roots for {source}")
        roots[source] = root
        refs_by_source[source].update(media_references(path))
    if args.parquet_only:
        print(f"Ready: {len(entries)} parquet files")
        return 0
    failures = []
    skipped = []
    for source, refs in refs_by_source.items():
        root = roots[source]
        if source in unavailable and args.skip_unavailable:
            skipped.append(source)
            print(f"[{source}] SKIPPED: no public Hugging Face original-video data is currently available", flush=True)
            continue
        if not args.verify_only:
            for recipe in recipes[source]:
                try:
                    download_media(hub, recipe, root, refs, args.workers, args.root / ".cache/tilestream-data")
                except Exception as error:
                    failures.append(f"{source} ({recipe['repo']}): {error}")
        missing = sorted(ref for ref in refs if not complete(destination(root, ref)))
        print(f"[{source}] {len(refs) - len(missing)}/{len(refs)} media files present", flush=True)
        if missing:
            failures.append(f"{source}: {len(missing)} missing files, e.g. {', '.join(missing[:3])}")
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}", file=sys.stderr)
        return 1
    if skipped:
        print(f"Ready: {len(entries)} parquet files and media for {len(refs_by_source) - len(skipped)} sources. "
              f"Skipped media: {', '.join(skipped)}. The full training mixture is not ready.")
    else:
        print(f"Ready: {len(entries)} parquet files and all referenced media")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(parse_args()))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
