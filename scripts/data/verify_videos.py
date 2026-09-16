#!/usr/bin/env python3
import json
import os
import sys
from collections import Counter

import pyarrow.parquet as pq

DEST = sys.argv[1] if len(sys.argv) > 1 else "/sn-post/kckczhang/data"

MANIFESTS = [
    ("LLaVA-Video-178K", f"{DEST}/LLaVA-Video-178K/lmms_engine_parquet"),
    ("EgoIT-99K", f"{DEST}/EgoIT-99K/lmms_engine_parquet"),
    ("Livecc_sft", f"{DEST}/Livecc_sft/lmms_engine_parquet"),
]


def urls_from_parquet(path):
    f = pq.ParquetFile(path)
    for batch in f.iter_batches(columns=["messages"], batch_size=4096):
        for row in batch.column("messages").to_pylist():
            if not row:
                continue
            try:
                msgs = json.loads(row)
            except Exception:
                continue
            for m in msgs:
                for c in (m.get("content") or []):
                    v = c.get("video_url")
                    if v and v.get("url"):
                        yield v["url"]


def candidate_paths(root, url):
    yield os.path.join(root, url)
    if os.path.isdir(root):
        for sub in os.listdir(root):
            subdir = os.path.join(root, sub)
            if os.path.isdir(subdir):
                yield os.path.join(subdir, url)


def main():
    total_missing = 0
    for name, mdir in MANIFESTS:
        if not os.path.isdir(mdir):
            print(f"[{name}] manifest dir missing: {mdir}")
            continue
        root = os.path.join(DEST, name)
        files = sorted(
            os.path.join(mdir, x)
            for x in os.listdir(mdir)
            if x.endswith(".parquet")
        )
        seen = set()
        missing = Counter()
        n = 0
        for p in files:
            for u in urls_from_parquet(p):
                n += 1
                if u in seen:
                    continue
                seen.add(u)
                if not any(os.path.exists(c) for c in candidate_paths(root, u)):
                    missing[u] += 1
        print(
            f"[{name}] manifests={len(files)} refs={n} "
            f"unique={len(seen)} missing={len(missing)}"
        )
        for u, c in list(missing.items())[:30]:
            print(f"    MISSING {u} ({c} refs)")
        total_missing += len(missing)
    print(f"\nTOTAL MISSING UNIQUE FILES: {total_missing}")
    return 1 if total_missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
