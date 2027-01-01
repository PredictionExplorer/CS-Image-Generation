"""Fingerprint the immutable light transport and exposure sources."""

import hashlib
from pathlib import Path

from screen import sha


def edition():
    paths = [
        Path(k)
        for k in (
            "server/Gravity.cpp",
            "server/shaders.py",
            "server/metal_stdlib",
            "folio/screen.py",
        )
    ]
    for directory in ("", "gold", "mesh", "atelier", "folio", "server", "server/simd"):
        for suffix in ("h", "metal"):
            paths.extend(Path(directory).glob("*." + suffix))
    digest = hashlib.sha256()
    for f in sorted(paths):
        digest.update(f.as_posix().encode() + bytes(1) + bytes.fromhex(sha(f)))
    return digest.hexdigest()


def programs():
    paths = sorted(
        p
        for p in Path("output/work/server/glsl").iterdir()
        if p.suffix in {".vert", ".frag", ".comp"}
    )
    if not paths:
        raise FileNotFoundError("Build the software shaders first")
    paths.append(Path("output/work/gravity"))
    return {f.name: sha(f) for f in paths}
