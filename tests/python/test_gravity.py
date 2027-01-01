"""Run the camera, queue and publication tests with the rest of the host checks."""

import subprocess
import sys
import unittest
from pathlib import Path


class GravityTests(unittest.TestCase):
    @unittest.skipUnless(
        sys.version_info >= (3, 11), "The Gravity service uses hashlib.file_digest"
    )
    def test_offline_contracts(self) -> None:
        root = Path(__file__).resolve().parents[2] / "gravity"
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "folio", "-v"],
            check=True,
            cwd=root,
            timeout=120,
        )
