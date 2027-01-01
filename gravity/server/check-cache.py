"""Validate the recorded motion and tracer cache before exposure."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def validate(path, digest):
    with path.open("rb") as raw:
        actual = hashlib.file_digest(raw, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Replay content changed in {path}")


def check(number, look):
    base = Path("output/work")
    replay = json.loads((base / f"{number}.json").read_text())
    checks = replay["checks"]
    if (
        replay["id"] != number
        or replay["steps"] != 1000000
        or replay["dt"] != 0.001
        or len(checks) != 10
        or not all(v["exact"] for v in checks)
    ):
        raise ValueError(f"Unverified motion cache for {number}")
    validate(base / f"{number}.f32", replay["sha256"])
    if (
        look
        and subprocess.check_output([base / "gravity", "--particles", look], text=True).strip()
        == "dust"
    ):
        stem = base / f"atelier/{number}-dust"
        particles = json.loads(stem.with_suffix(".json").read_text())
        if particles["id"] != number or particles["inputs"]["sha256"] != replay["sha256"]:
            raise ValueError(f"Tracer data belongs to another orbit for {number}")
        validate(stem.with_suffix(".f32"), particles["sha256"])
    print(f"#{number} · {look} · {replay['sha256']}", file=sys.stderr)


if __name__ == "__main__":
    check(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
