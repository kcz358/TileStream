"""Small offline end-to-end checks for the data downloader."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
import zipfile
import tarfile
from pathlib import Path
from unittest.mock import patch

import av
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

import download


class DownloadTest(unittest.TestCase):
    def test_download_resume_verify_and_gif_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            remote, root = base / "hub", base / "output"
            remote.mkdir()
            gif = remote / "clip.gif"
            frames = [Image.new("RGB", (18, 14), color) for color in ("red", "green", "blue")]
            frames[0].save(gif, save_all=True, append_images=frames[1:], duration=[100, 230, 70], loop=0)
            packed = io.BytesIO()
            with tarfile.open(fileobj=packed, mode="w:gz") as archive:
                archive.add(gif, arcname="tgif/clip.gif")
            content = packed.getvalue()
            (remote / "part_aa").write_bytes(content[:97])
            (remote / "part_ab").write_bytes(content[97:])
            direct = remote / "original.mp4"
            download.gif_to_mp4(gif, direct)
            with zipfile.ZipFile(remote / "clips.zip", "w") as archive:
                archive.write(direct, "split_videos/uuid/split_1.mp4")
            video = direct.read_bytes()
            pq.write_table(pa.Table.from_pylist([{"json": {"original_video_filename": "fine.mp4"}, "mp4": video}]), remote / "fine.parquet")
            rows = {
                "TGIF": "joyai_videos/clip.gif.mp4",
                "EgoIT-99K": "video/original.mp4",
                "VideoChat2": "joyai_videos/egoqa/uuid_split_1.mp4",
                "finevideo": "videos/fine.mp4",
            }
            for source, ref in rows.items():
                messages = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": ref}}]}]
                pq.write_table(pa.Table.from_pylist([{"messages": json.dumps(messages), "user_audio": None}]), remote / f"{source}.parquet")
            config = base / "train.yaml"
            config.write_text(yaml.safe_dump({"dataset_config": {"datasets": [
                {"path": f"data/parquet/{source}.parquet", "data_folder": f"data/media/{source}"} for source in rows
            ]}}))
            sources = base / "sources.yaml"
            sources.write_text(yaml.safe_dump({
                "TGIF": [{"repo": "fixture/tgif", "patterns": ["part_*"], "multipart": "tar", "layout": "tgif"}],
                "EgoIT-99K": [{"repo": "fixture/direct", "layout": "relative"}],
                "VideoChat2": [{"repo": "fixture/zip", "patterns": ["*.zip"], "layout": "egoqa", "prefixes": ["joyai_videos/egoqa"]}],
                "finevideo": [{"repo": "fixture/fine", "patterns": ["*.parquet"], "layout": "finevideo"}],
            }))
            calls = []

            class FixtureHub:
                def __init__(self, cache_dir):
                    pass

                def info(self, repo, revision="main"):
                    names = {
                        "fixture/parquet": [f"nested/{source}.parquet" for source in rows],
                        "fixture/tgif": ["part_aa", "part_ab"],
                        "fixture/direct": ["video/original.mp4"],
                        "fixture/zip": ["clips.zip"],
                        "fixture/fine": ["fine.parquet"],
                    }
                    return "fixture-sha", names[repo]

                def download(self, repo, revision, filename):
                    calls.append((repo, filename))
                    return remote / Path(filename).name

            args = argparse.Namespace(config=config, root=root, sources=None, source_config=sources, media_repo=[],
                                      cache_dir=None, workers=2, parquet_repo="fixture/parquet", revision="main",
                                      parquet_only=False, verify_only=False, plan=False, skip_unavailable=False)
            partial = root / "data/media/EgoIT-99K/video/original.mp4.download-partial"
            partial.parent.mkdir(parents=True)
            partial.write_bytes(video[:100])
            with patch.object(download, "Hub", FixtureHub):
                self.assertEqual(download.main(args), 0)
                initial_calls = len(calls)
                self.assertEqual(download.main(args), 0)
                self.assertEqual(len(calls), initial_calls)
                args.verify_only = True
                self.assertEqual(download.main(args), 0)
                target = root / "data/media/TGIF/joyai_videos/clip.gif.mp4"
                with av.open(str(target)) as media:
                    delays = [round(packet.duration * packet.time_base * 100) for packet in media.demux(video=0) if packet.pts is not None]
                self.assertEqual(delays, [10, 23, 7])
                self.assertEqual((root / "data/media/EgoIT-99K/video/original.mp4").read_bytes(), video)
                target.rename(target.with_suffix(".moved"))
                self.assertEqual(download.main(args), 1)

    def test_unavailable_media_is_explicitly_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, sources = root / "train.yaml", root / "sources.yaml"
            entries = [
                {"path": "streamo_qa_koala.parquet", "data_folder": "koala-36m"},
                {"path": "jump_score_2580.parquet", "data_folder": "JumpScore_train"},
            ]
            config.write_text(yaml.safe_dump({"dataset_config": {"datasets": entries}}))
            sources.write_text(yaml.safe_dump({entry["data_folder"]: [] for entry in entries}))
            for entry in entries:
                messages = [{"content": [{"video_url": {"url": "missing.mp4"}}]}]
                pq.write_table(pa.Table.from_pylist([{"messages": json.dumps(messages)}]), root / entry["path"])
            args = argparse.Namespace(config=config, root=root, sources=None, source_config=sources, media_repo=[],
                                      cache_dir=None, workers=1, parquet_repo="fixture/parquet", revision="main",
                                      parquet_only=False, verify_only=False, plan=False, skip_unavailable=False)
            with self.assertRaisesRegex(ValueError, "No public Hugging Face"):
                download.main(args)
            args.skip_unavailable = True
            output = io.StringIO()
            with patch.object(download, "Hub") as hub, contextlib.redirect_stdout(output):
                self.assertEqual(download.main(args), 0)
                hub.return_value.info.assert_not_called()
                hub.return_value.download.assert_not_called()
            self.assertEqual(output.getvalue().count("SKIPPED"), 2)
            self.assertIn("full training mixture is not ready", output.getvalue())
            args.verify_only, args.skip_unavailable = True, False
            self.assertEqual(download.main(args), 1)

    def test_archive_paths_and_ambiguous_members(self):
        self.assertEqual(download.candidates("academic_source/a.mp4", {"layout": "llava"}, "0_30_s/a.tar.gz"),
                         {"academic_source/a.mp4", "0_30_s/academic_source/a.mp4"})
        self.assertEqual(download.candidates("videos/a_2fps.mp4", {"layout": "livecc"}), {"video/youtube/a_2.0fps.mp4"})
        self.assertEqual(download.archive_jobs(["a.tar.gz.00", "a.tar.gz.01"], {"repo": "fixture", "patterns": ["*"]}),
                         [("tar", ["a.tar.gz.00", "a.tar.gz.01"])])
        for name in ("../escape.mp4", "/absolute.mp4", "https://host/a.mp4"):
            with self.assertRaises(ValueError):
                download.relative_path(name)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("a/clip.mp4", b"a")
                archive.writestr("b/clip.mp4", b"b")
            content = buffer.getvalue()
            paths = [root / "partaa", root / "partab"]
            paths[0].write_bytes(content[:50])
            paths[1].write_bytes(content[50:])
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                download.extract_archive(paths, "zip", {"layout": "basename"}, root / "out", {"clip.mp4"}, "clips.zip")


if __name__ == "__main__":
    unittest.main()
