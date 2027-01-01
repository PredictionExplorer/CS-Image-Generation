"""The live package is shared by three editions. Exercise a publication with real files."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import film
import receiver

SEED = "0x" + "a" * 64


class ReceiverTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve() / SEED
        self.meta = self.base / "metadata"
        self.meta.mkdir(parents=True)
        source = self.meta / "nft_traits.json"
        source.write_text(json.dumps({"seed": SEED}))
        self.manifest = self.meta / "assets.json"
        self.original = {
            "schema_version": 2,
            "generated_at": "fixed",
            "assets": [
                {"path": f"existing/{role}", "role": role}
                for role in (
                    "source_master",
                    "web_full",
                    "main_web",
                    "spectral_sweep_web",
                    "ember_web",
                    "extra",
                )
            ],
        }
        self.manifest.write_text(json.dumps(self.original))
        self.packet = {
            "gravity": {
                "seed": SEED,
                "traits_sha256": receiver.digest(source),
                "token_id": 0,
                "renderer": "cpu",
                "version": 1,
                "algorithm": receiver.EDITION,
                "cover": "orbit",
                "views": [{"name": name, "step": j + 1} for j, name in enumerate(receiver.VIEWS)],
            },
            "assets": [],
        }
        for role, (path, w, h) in receiver.paths("orbit", True).items():
            data = role.encode("ascii")
            file = self.base / receiver.STAGE / path
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(data)
            entry = {
                "path": path,
                "role": role,
                "width": w,
                "height": h,
                "format": path.split(".")[-1],
                "kind": "video" if role in receiver.FILMS else "image",
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            if role in receiver.FILMS:
                entry["duration_seconds"] = 59
            self.packet["assets"].append(entry)
        self.film = copy.deepcopy(self.packet)
        self.film["gravity"]["film"] = {"frames": 3540, "fps": 60, "apex_frame": 158}
        self.packet["assets"] = self.packet["assets"][: -len(receiver.FILMS)]

    def test_install_then_add_only_the_three_films(self):
        self.assertEqual(len(receiver.install(self.base, self.packet, False)["transfer"]), 30)
        self.assertEqual(json.loads(self.manifest.read_text()), self.original)
        self.assertTrue(receiver.install(self.base, self.packet, True)["changed"])
        self.assertEqual(receiver.inventory(self.base.parent, SEED)["state"], "stills")
        self.assertFalse(receiver.install(self.base, self.packet, True)["changed"])
        self.assertEqual(len(receiver.install(self.base, self.film, False)["transfer"]), 3)
        self.assertTrue(receiver.install(self.base, self.film, True)["changed"])
        self.assertEqual(receiver.inventory(self.base.parent, SEED)["state"], "complete")
        with self.assertRaises(ValueError):
            receiver.install(self.base, self.packet, True)
        result = json.loads(self.manifest.read_text())
        self.assertEqual(result["assets"][:6], self.original["assets"])
        self.assertEqual(result["generated_at"], "fixed")
        self.assertEqual(result["gravity"], self.film["gravity"])
        self.assertEqual(len(result["assets"]), 39)
        self.assertEqual(json.loads((self.meta / "gravity.json").read_text()), self.film)

    def test_short_transfer_publishes_nothing(self):
        (self.base / receiver.STAGE / self.packet["assets"][-1]["path"]).write_bytes(b"x")
        with self.assertRaises(ValueError):
            receiver.install(self.base, self.packet, True)
        self.assertFalse((self.meta / "gravity.json").exists())
        self.assertFalse((self.base / "images").exists())
        self.assertEqual(json.loads(self.manifest.read_text()), self.original)

    def test_lock_and_source_and_destination(self):
        with receiver.lock(self.base), self.assertRaises(BlockingIOError):
            receiver.install(self.base, self.packet, True)
        (self.meta / "nft_traits.json").write_text("{}")
        with self.assertRaises(ValueError):
            receiver.install(self.base, self.packet, True)
        self.assertEqual(json.loads(self.manifest.read_text()), self.original)
        for seed in ["../a", "x", "0x" + "A" * 64, SEED + "0"]:
            with self.assertRaises(ValueError):
                receiver.location(self.base.parent, seed)

    def test_existing_alien_file_and_path_substitution(self):
        obj = self.packet["assets"][0]
        path = self.base / obj["path"]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"A different picture")
        with self.assertRaises(ValueError):
            receiver.install(self.base, self.packet, True)
        self.assertEqual(path.read_bytes(), b"A different picture")
        for name in ["../move", "images/web/full.webp", "images/web/ember_full.webp"]:
            obj["path"] = name
            with self.assertRaises(ValueError):
                receiver.install(self.base, self.packet, True)

    def test_no_traversal_by_symbolic_link(self):
        (self.base / "images").symlink_to(self.meta)
        with self.assertRaises(ValueError):
            receiver.install(self.base, self.packet, True)

    def test_index_tracks_only_complete_views(self):
        root = self.base.parent
        self.assertEqual(receiver.refresh_index(root), {"indexed": 0})
        receiver.install(self.base, self.packet, True)
        self.assertEqual(receiver.refresh_index(root), {"indexed": 1})
        first = json.loads((root / "gravity-index.json").read_text())
        self.assertEqual(first["works"], [{"id": 0, "seed": SEED, "cover": "orbit", "film": False}])
        receiver.install(self.base, self.film, True)
        receiver.refresh_index(root)
        published = json.loads((root / "gravity-index.json").read_text())
        self.assertTrue(published["works"][0]["film"])
        self.assertEqual(published["films"], {SEED: {"gravity": 59}})
        (self.base / self.film["assets"][0]["path"]).unlink()
        self.assertEqual(receiver.refresh_index(root), {"indexed": 0})

    def test_only_installed_and_unambiguous_cuts_have_play_controls(self):
        folder = self.base / "videos/web"
        folder.mkdir(parents=True)
        manifest = self.original
        manifest["assets"] = []
        for role, (_, path) in receiver.SCREENINGS.items():
            item = dict(
                role=role,
                path=path,
                kind="video",
                format="mp4",
                codec="h264",
                width=3456,
                height=2234,
                duration_seconds=30.25,
                bytes=3,
                sha256=hashlib.sha256(b"cut").hexdigest(),
            )
            (self.base / path).write_bytes(b"cut")
            manifest["assets"].append(item)
        self.manifest.write_text(json.dumps(manifest))
        receiver.refresh_index(self.base.parent)
        catalogue = json.loads((self.base.parent / "gravity-index.json").read_text())
        self.assertEqual(catalogue["works"], [])
        self.assertEqual(
            catalogue["films"][SEED], dict(light=30.25, short=30.25, medium=30.25, slow=30.25)
        )
        (folder / "main.mp4").write_bytes(b"x")
        manifest["assets"][1]["duration_seconds"] = float("nan")
        manifest["assets"][2]["path"] = "unexpected.mp4"
        manifest["assets"].append(dict(manifest["assets"][3]))
        self.assertEqual(receiver.available_films(self.base, manifest), {})
        manifest["assets"].pop()
        (folder / "ember_slow.mp4").unlink()
        (folder / "ember_slow.mp4").symlink_to(folder / "ember.mp4")
        self.assertEqual(receiver.available_films(self.base, manifest), {})

    def test_film_ranges(self):
        for seconds in range(48, 64):
            spans = film.ranges(seconds * 60)
            self.assertEqual([f for a, b in spans for f in range(a, b)], list(range(seconds * 60)))
        for frames in [0, 2999, 4010]:
            with self.assertRaises(ValueError):
                film.ranges(frames)
