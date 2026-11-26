from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml


def migrate_config(path: Path):
    original = path.read_text()
    config = yaml.safe_load(original) if path.suffix == ".yaml" else json.loads(original)
    changed = False
    if path.name == "config.json" and config.get("model_type") == "aero_realtime_stream":
        config["model_type"] = "tilestream"
        config["architectures"] = [
            name.replace("AeroRealtimeStream", "TileStream")
            for name in config.get("architectures", [])
        ]
        changed = True
    if config.get("processor_class") == "AeroRealtimeProcessor":
        config["processor_class"] = "TileStreamProcessor"
        changed = True
    if path.suffix == ".yaml":
        fields = [
            (config, "trainer_type", "aero_realtime_codec_fsdp2_trainer", "tilestream_fsdp2_trainer"),
            (config.get("dataset_config", {}), "dataset_type", "aero_realtime_stream_iterable", "tilestream_iterable"),
            (config.get("dataset_config", {}).get("processor_config", {}), "processor_type", "aero_realtime_stream", "tilestream"),
            (config.get("model_config", {}), "model_type", "aero_realtime_stream", "tilestream"),
        ]
        for section, field, old, new in fields:
            if section.get(field) == old:
                section[field] = new
                changed = True
    if not changed:
        return None
    if path.suffix == ".yaml":
        return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    return json.dumps(config, indent=2, ensure_ascii=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Migrate stream checkpoint metadata to TileStream")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--backup-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.apply and args.backup_dir is None:
        parser.error("--apply requires --backup-dir")
    pending = []
    for experiment in sorted(root.glob("aero_realtime_stream*")):
        if not experiment.is_dir():
            continue
        for directory in [experiment, *sorted(experiment.glob("checkpoint-*"))]:
            if not directory.is_dir():
                continue
            for name in ("config.json", "processor_config.json", "tokenizer_config.json", "config.yaml"):
                path = directory / name
                if path.is_file():
                    updated = migrate_config(path)
                    if updated is not None:
                        pending.append((path, updated))
    if args.apply and pending:
        backup = args.backup_dir.resolve()
        backup.mkdir(parents=True, exist_ok=False)
        for path, _ in pending:
            target = backup / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        manifest = {"root": str(root), "files": [str(path.relative_to(root)) for path, _ in pending]}
        (backup / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for path, updated in pending:
            path.write_text(updated)
    print(json.dumps({"apply": args.apply, "files": len(pending),
                      "checkpoints": sum(path.name == "config.json" for path, _ in pending),
                      "backup": str(args.backup_dir) if args.apply and pending else None}, indent=2))


if __name__ == "__main__":
    main()
