"""CPU integration test for a projected fold in the original #47 film.

One sample of frame 228 hits a subpixel mesh triangle with undefined
window coordinates on llvmpipe. The renderer must still reject all
non-finite radiance and deliver the underlying surface at full size.
Requires the verified recording, particle cache and GravityV1 survey.
"""

import struct
import subprocess
import tempfile
from pathlib import Path

import film
from screen import assets

RECORDING = "5d772966adbde6e1ce8e068cadc5aaae81322c7bec5eb19be16c2eddcb6f378a"


def check():
    with tempfile.TemporaryDirectory() as work, assets({"id": 47}, Path(work)):
        plan, command, env = film.prepare(47, Path(work))
        if plan["recording"] != RECORDING or plan["geometry"]["frames"] != 3540:
            raise ValueError("Expected the original #47 camera and recording")
        frame = subprocess.check_output(
            [*command, "film"],
            env={**env, "GRAVITY_FIRST": "228", "GRAVITY_END": "229"},
        )
    if len(frame) != 8 * film.WIDTH * film.HEIGHT:
        raise ValueError("Incomplete RGBA16 exposure")
    # Internal sample (921, 331) resolves to (460, 165). Allow small
    # differences in rasterization while rejecting black or clipped output.
    pixel = struct.unpack_from("<4H", frame, 8 * (165 * film.WIDTH + 460))
    if pixel[3] != 65535 or any(
        abs(value - expected) > 1024
        for value, expected in zip(pixel[:3], (15760, 11837, 18451), strict=True)
    ):
        raise ValueError(f"Unexpected surface at the fold: {pixel}")
    print("Verified #47 frame 228, full shutter and surface", pixel)


if __name__ == "__main__":
    check()
