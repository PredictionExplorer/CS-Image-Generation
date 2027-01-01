"""A production tick must not starve new work, duplicate IDs or loop on a failure."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import worker


class QueueTests(unittest.TestCase):
    def test_numeric_order_ignores_api_order(self):
        records = [{"TokenId": i, "Seed": hex(i + 1)} for i in (7, 4, 6, 1, 0, 3)]
        ids = worker.tokens({"status": "1", "CosmicSignatureTokenList": records})
        self.assertEqual(list(ids), [0, 1, 3, 4, 6, 7])
        self.assertEqual(ids[0], "0x" + "0" * 63 + "1")
        inventory = {v: {"state": "absent"} for v in ids.values()}
        for i, state in [(3, "complete"), (4, "stills"), (1, "waiting")]:
            inventory[ids[i]]["state"] = state
        self.assertEqual(worker.queue("prints", ids, inventory, {}, 0), [0, 6, 7])
        self.assertEqual(worker.queue("films", ids, inventory, {}, 0), [4])
        delay = {ids[0]: {"count": 1, "retry": 1800}}
        self.assertEqual(worker.queue("prints", ids, inventory, delay, 5), [6, 7])
        self.assertEqual(worker.queue("prints", ids, inventory, delay, 1800), [6, 7, 0])

    def test_bad_or_repeated_records(self):
        good = {"TokenId": 0, "Seed": "123"}
        for other in (
            {"TokenId": 0, "Seed": "a"},
            {"TokenId": 1, "Seed": "0123"},
            {"TokenId": 2, "Seed": "../x"},
            {"TokenId": False, "Seed": "0xf"},
            {"TokenId": -1, "Seed": "1"},
        ):
            with self.assertRaises(ValueError):
                worker.tokens({"status": 1, "CosmicSignatureTokenList": [good, other]})

    def test_index_is_incremental_and_worker_locks_are_exclusive(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(worker, "STATE", Path(tmp) / "state"),
            patch.object(worker, "WORK", Path(tmp)),
        ):
            worker.update_index(97)
            worker.update_index(0)
            worker.update_index(97)
            self.assertEqual(worker.jsonfile(Path(tmp) / "records/index.json"), {"ids": [0, 97]})
            with (
                worker.exclusive("films"),
                self.assertRaises(BlockingIOError),
                worker.exclusive("films"),
            ):
                self.fail("Two workers took one lock")

    def test_invalid_record_never_replaces_cache(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(worker, "RECORDS", Path(tmp)),
            patch.object(worker.shutil, "disk_usage") as usage,
        ):
            usage.return_value.free = 40 * 1024**3
            record = Path(tmp) / "12.json"
            record.write_text("{}")
            with self.assertRaises(ValueError):
                worker.prepare(12, "0x" + "0" * 64, "f" * 64, None)
            self.assertEqual(record.read_text(), "{}")
