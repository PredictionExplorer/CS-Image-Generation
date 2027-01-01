"""End-to-end queue decisions with isolated transport and render boundaries."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import worker


def tick(kind, *, inspect=False):
    return worker.process(SimpleNamespace(kind=kind, limit=1, jobs=6, inspect=inspect))


class HostTests(unittest.TestCase):
    def test_visible_device_stops_discovery_and_rendering(self):
        for device in ("/dev/dri", "/dev/nvidia0", "/dev/nvidiactl", "/dev/kfd"):
            with (
                self.subTest(device=device),
                patch.object(
                    worker,
                    "Path",
                    side_effect=lambda p, expected=device: Mock(exists=lambda: p == expected),
                ),
                patch.object(worker, "catalogue") as catalogue,
                patch.object(worker, "run") as run,
            ):
                with self.assertRaisesRegex(RuntimeError, "private device"):
                    tick("films")
                catalogue.assert_not_called()
                run.assert_not_called()

    def test_software_renderer_probe_is_required(self):
        with (
            patch.object(worker, "Path", return_value=Mock(exists=lambda: False)),
            patch.object(worker, "run", side_effect=[None, RuntimeError("probe failed")]) as run,
            patch.object(worker, "catalogue") as catalogue,
        ):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                tick("prints")
            self.assertEqual(
                run.call_args_list,
                [
                    call("sha256sum", "--check", "replay.sha256"),
                    call("output/work/server/probe"),
                ],
            )
            catalogue.assert_not_called()


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(self.temp)
        self.enterContext(patch.object(worker, "STATE", self.path / "queue"))
        self.enterContext(patch.object(worker.publisher, "SOURCE", self.path))
        self.enterContext(patch.object(worker, "check_host"))
        self.enterContext(patch.object(worker, "log"))
        self.enterContext(patch.object(worker.traceback, "print_exc"))
        self.clock = self.enterContext(patch.object(worker, "time"))
        self.clock.time.return_value = 100
        self.catalogue = {n: "0x" + f"{n + 1:064x}" for n in range(98)}
        self.rows = {
            seed: dict(state="stills", id=n, hash="c" * 64) for n, seed in self.catalogue.items()
        }
        self.enterContext(patch.object(worker, "catalogue", return_value=self.catalogue))
        self.client = self.enterContext(patch.object(worker.publisher, "Publisher")).return_value
        self.client.remote.side_effect = self.remote
        self.prepare = self.enterContext(patch.object(worker, "prepare"))
        self.plates = self.enterContext(patch.object(worker, "plates", side_effect=self.photograph))
        self.render = self.enterContext(patch.object(worker.film, "render"))
        self.deliver = self.enterContext(
            patch.object(worker.publisher, "deliver", side_effect=self.commit)
        )

    def remote(self, action, *, seeds=()):
        if action == "index":
            return {}
        self.assertEqual(action, "inventory")
        return {seed: dict(self.rows[seed]) for seed in seeds}

    def photograph(self, n):
        folder = self.path / "prints" / f"{n:03}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "selection.json").write_text("{}")

    def commit(self, n, client, publish):
        self.assertIs(client, self.client)
        self.assertTrue(publish)
        row = self.rows[self.catalogue[n]]
        row["state"] = "stills" if row["state"] == "absent" else "complete"

    def test_new_recording_does_not_wait_for_the_film_backlog(self):
        self.assertEqual(tick("films", inspect=True), 0)
        self.prepare.assert_not_called()
        self.deliver.assert_not_called()
        self.assertEqual(worker.queue("films", self.catalogue, self.rows, {}, 0), list(range(98)))
        seed = "0x" + "a" * 64
        self.catalogue[98] = seed
        self.rows[seed] = dict(state="waiting")
        self.assertEqual(tick("prints"), 0)
        self.plates.assert_not_called()
        self.rows[seed] = dict(state="absent", hash="d" * 64)
        self.assertEqual(tick("prints"), 0)
        self.prepare.assert_called_once_with(98, seed, "d" * 64, self.client)
        self.plates.assert_called_once_with(98)
        self.assertEqual(tick("prints"), 0)
        self.plates.assert_called_once_with(98)
        self.assertEqual(worker.queue("films", self.catalogue, self.rows, {}, 0), list(range(99)))
        for n in range(98):
            self.rows[self.catalogue[n]]["state"] = "complete"
        self.assertEqual(tick("films"), 0)
        self.assertEqual(tick("films"), 0)
        self.render.assert_called_once_with(98, 6)
        self.assertEqual(self.rows[seed]["state"], "complete")
        self.assertEqual(self.deliver.call_count, 2)

    def test_failed_film_is_retried_after_healthy_work_and_never_advertised_early(self):
        for n in range(2, 98):
            self.rows[self.catalogue[n]]["state"] = "complete"
        self.render.side_effect = [OSError("interrupted"), None, None]
        self.assertEqual(tick("films"), 1)
        self.deliver.assert_not_called()
        self.assertEqual(self.rows[self.catalogue[0]]["state"], "stills")
        self.assertEqual(tick("films"), 0)
        self.assertEqual(tick("films"), 0)
        self.assertEqual(self.render.call_args_list, [call(0, 6), call(1, 6)])
        self.clock.time.return_value += worker.BACKOFF[0]
        self.assertEqual(tick("films"), 0)
        self.assertEqual(self.render.call_args_list[-1], call(0, 6))
        self.assertEqual(worker.jsonfile(worker.STATE / "films.json"), {})

    def test_partial_inventory_and_wrong_token_are_not_publishable(self):
        self.client.remote.return_value = {}
        self.client.remote.side_effect = None
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            tick("films")
        self.client.remote.side_effect = self.remote
        self.rows[self.catalogue[0]]["id"] = 99
        self.assertEqual(tick("films", inspect=True), 1)
        self.prepare.assert_not_called()
        self.deliver.assert_not_called()
