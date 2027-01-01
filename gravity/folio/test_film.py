"""Stop and resume the film pipeline without a GPU, codecs or a media server."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import film
from screen import jsonfile, publish, sha


def probe(count, *, master=True, mobile=False):
    return {
        "width": 1296 if mobile else 3456,
        "height": 838 if mobile else 2234,
        "nb_frames": str(count),
        "duration": str(count / 60),
        "avg_frame_rate": "60/1",
        "codec_name": "hevc" if master else "h264",
        "pix_fmt": "yuv420p10le" if master else "yuv420p",
        "display_aspect_ratio": "1728:1117",
        "color_transfer": "bt709",
        "color_space": "bt709",
        "color_primaries": "bt709",
    }


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = self.folder / "000120.mp4"
        self.stamp = self.file.with_suffix(".json")
        self.log = self.file.with_suffix(".log")
        self.renderer = "Headless llvmpipe (test only)"
        self.space = SimpleNamespace(free=32 * 1024**3)
        self.enterContext(patch.object(film.shutil, "disk_usage", return_value=self.space))
        self.enterContext(patch.object(film, "log"))
        self.render = self.enterContext(patch.object(film, "pipe", side_effect=self.expose))
        self.probe = self.enterContext(patch.object(subprocess, "check_output"))
        self.probe.return_value = json.dumps({"streams": [probe(120)]})
        self.decode = self.enterContext(patch.object(subprocess, "run"))

    def expose(self, cmd, encoder, env, log):
        self.assertEqual((env["GRAVITY_FIRST"], env["GRAVITY_END"]), ("120", "240"))
        self.assertEqual(encoder[encoder.index("-c:v") + 1], "libx265")
        log.write_text(self.renderer)
        encoder[-1].write_bytes(b"encoded section")

    def take(self, signature="current"):
        return film.segment(self.folder, (120, 240), ["camera", "0"], {}, signature)

    def test_reuse_only_a_committed_cpu_section_with_the_same_digest_and_recipe(self):
        self.assertEqual(self.take(), self.file)
        self.assertEqual(jsonfile(self.stamp)["stream"]["sha256"], sha(self.file))
        self.assertEqual(self.decode.call_args.args[0][0], "ffmpeg")
        self.space.free = 0
        self.assertEqual(self.take(), self.file)
        with self.assertRaisesRegex(ValueError, "different"):
            self.take("changed")
        self.render.assert_called_once()
        self.file.write_bytes(b"corrupt section")
        with self.assertRaisesRegex(OSError, "capacity"):
            self.take()
        self.space.free = 32 * 1024**3
        self.assertEqual(self.take().read_bytes(), b"encoded section")
        self.assertEqual(self.render.call_count, 2)

    def test_decoder_failure_leaves_no_reusable_receipt(self):
        self.decode.side_effect = subprocess.CalledProcessError(1, "ffmpeg")
        with self.assertRaises(subprocess.CalledProcessError):
            self.take()
        self.assertFalse(self.file.exists())
        self.assertFalse(self.stamp.exists())
        self.assertTrue(self.file.with_suffix(".part.mp4").exists())
        self.decode.side_effect = None
        self.take()
        self.assertEqual(self.render.call_count, 2)
        self.assertFalse(self.file.with_suffix(".part.mp4").exists())

    def test_interruption_between_rename_and_receipt_does_not_skip_decode(self):
        with (
            patch.object(film, "publish", side_effect=OSError("interrupted")),
            self.assertRaisesRegex(OSError, "interrupted"),
        ):
            self.take()
        self.assertTrue(self.file.exists())
        self.assertFalse(self.stamp.exists())
        self.take()
        self.assertEqual(self.decode.call_count, 2)
        self.assertEqual(jsonfile(self.stamp)["stream"]["sha256"], sha(self.file))

    def test_missing_cpu_evidence_blocks_commit_and_cached_reuse(self):
        self.renderer = "unknown renderer"
        with self.assertRaisesRegex(RuntimeError, "CPU"):
            self.take()
        self.assertFalse(self.stamp.exists())
        self.renderer = "Headless llvmpipe (test only)"
        self.take()
        self.log.unlink()
        self.take()
        self.assertEqual(self.render.call_count, 3)

    def test_invalid_clock_colour_or_geometry_cannot_be_stamped(self):
        for name, bad in [
            ("duration", "nan"),
            ("nb_frames", "119"),
            ("avg_frame_rate", "30/1"),
            ("width", 1920),
            ("color_transfer", "unknown"),
            ("pix_fmt", "yuv420p"),
            ("display_aspect_ratio", "16:9"),
        ]:
            with self.subTest(field=name):
                self.probe.return_value = json.dumps({"streams": [{**probe(120), name: bad}]})
                with self.assertRaisesRegex(ValueError, "Stream mismatch"):
                    self.take()
                self.assertFalse(self.stamp.exists())
                self.assertFalse(self.file.exists())


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.folder / "review").mkdir()
        self.enterContext(patch.object(subprocess, "check_output", side_effect=self.inspect))
        self.data = {
            "id": 0,
            "material": film.MATERIAL,
            "renderer": "Mesa llvmpipe CPU",
            "geometry": {"frames": 3000},
            "streams": {},
        }
        for name in ("master", "web", "mobile"):
            file = self.folder / f"{name}.mp4"
            file.write_bytes(name.encode())
            self.data["streams"][name] = film.inspect(
                file, 3000, name == "master", name == "mobile"
            )
            publish(
                self.folder / "review" / f"{name}.json",
                {"id": 0, "sha256": sha(file), "frames": 3000, "duplicates": 0},
            )
        publish(self.folder / "film.json", self.data)

    def inspect(self, cmd):
        file = cmd[-1].stem
        return json.dumps(
            {"streams": [probe(3000, master=file == "master", mobile=file == "mobile")]}
        )

    def test_every_stream_requires_its_own_matching_review(self):
        self.assertEqual(film.verify(self.folder, 0), self.data)
        for name in ("master", "web", "mobile"):
            path = self.folder / "review" / f"{name}.json"
            review = jsonfile(path)
            for key, wrong in (("id", 1), ("sha256", "wrong"), ("frames", 2999), ("duplicates", 1)):
                with self.subTest(name=name, field=key):
                    publish(path, {**review, key: wrong})
                    with self.assertRaisesRegex(ValueError, "Unverified"):
                        film.verify(self.folder, 0)
            publish(path, review)
        self.assertEqual(film.verify(self.folder, 0), self.data)

    def test_unverified_engine_cannot_be_published_as_cpu_work(self):
        publish(self.folder / "film.json", {**self.data, "renderer": "unverified"})
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            film.verify(self.folder, 0)
