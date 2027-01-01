"""Reconstruct each photographed triangle independently from the saved image coordinates.

A rigid choice of camera preserves all three side lengths. Undo perspective,
shift, zoom, roll and inclination. Compare to the original 3D float records,
then recompute circle overlaps separately from the renderer. Also replay the
photometric vote in reverse order to exercise deterministic tie breaking.
"""

import argparse
import cmath
import math
import os
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import photography
from screen import ROOT, jsonfile, log, publish

FRAME = struct.Struct("<12f")
HALF_WIDTH = 1728
HALF_HEIGHT = 1117


def obscured(front, back):
    x, y, r, _ = front
    a, b, R, _ = back
    distance = math.hypot(a - x, b - y)
    if distance >= R + r:
        return 0.0
    if distance <= abs(R - r):
        return min(1.0, r * r / (R * R))

    def angle(radius, opposite):
        cosine = (distance**2 + radius**2 - opposite**2) / (2 * distance * radius)
        return math.acos(min(1.0, max(-1.0, cosine)))

    # Subtract the two triangles from the two sectors. Heron's formula
    # avoids using the same segment expression as the rendering code.
    s = 0.5 * (distance + r + R)
    area = math.sqrt(max(0.0, s * (s - distance) * (s - r) * (s - R)))
    return (r * r * angle(r, R) + R * R * angle(R, r) - 2.0 * area) / (math.pi * R * R)


def recover(head, camera):
    x, y, r, inv = head
    if not (inv > 0 and r > 0):
        raise ValueError("Invalid subject size")
    bank = math.radians(camera["roll"])
    pitch = math.radians(camera["elevation"])
    z = complex(x - camera["shiftX"], y - camera["shiftY"])
    gate = z * cmath.exp(-1j * bank) / (camera["zoom"] * inv)
    v = gate.imag / math.sin(pitch)
    depth = 1 / (1 + v * math.cos(pitch) / camera["eye"])
    if abs(inv - depth) > 2e-6:
        raise ValueError("Inconsistent perspective")
    return complex(gate.real, v) * cmath.exp(1j * math.radians(camera["yaw"]))


def verify_candidate(row, data, offset):
    camera = photography.camera(row)
    data.seek((camera["step"] + offset) * FRAME.size)
    record = FRAME.unpack(data.read(FRAME.size))
    world = [record[i : i + 3] for i in (0, 4, 8)]
    sites = [recover(p, camera) for p in row["heads"]]
    error = 0.0
    visible = 0
    for k, head in enumerate(row["heads"]):
        neighbor = (k + 1) % 3
        distance = math.dist(world[k], world[neighbor])
        error = max(error, abs(distance - abs(sites[k] - sites[neighbor])))
        x, y, r, inv = head
        radius = (
            0.060
            * record[4 * k + 3] ** 0.23
            * camera["size"]
            * (0.55 * camera["zoom"] + 0.414)
            * inv
        )
        if abs(radius - r) > 1.0e-6:
            raise ValueError("Inconsistent optical radius")
        margin = min(1.0 - abs(x), HALF_HEIGHT / HALF_WIDTH - abs(y))
        if abs(margin) < r:
            raise ValueError("Disc clipped by the gate")
        if margin > r:
            visible += 1
    if error > 2.0e-5 or visible < (2 if camera["kind"] <= 2 else 3):
        raise ValueError(f"Invalid triangle or framing at {camera['step']} with error {error}")
    front, back = camera["front"], camera["back"]
    tests = {}
    if camera["kind"] == 1:
        tests[back] = row["cover"]
    if camera["kind"] == 6:
        tests = dict(zip([back, 3 - front - back], row["pairCover"], strict=True))
    for k, cover in tests.items():
        a, b = row["heads"][front], row["heads"][k]
        if not (0.0 < cover < 1.0 and a[3] > b[3] and abs(obscured(a, b) - cover) < 1e-6):
            raise ValueError("Occlusion test failed")
    return error, len(tests)


def audit(study, n):
    base = photography.directory(study) / f"{n:03}"
    chosen = photography.verify(base)
    source = jsonfile(base / "survey.json")
    header = photography.recording(n)
    if header["sha256"] != chosen["recording"]:
        raise ValueError("Changed recording")
    rows = source["roles"]
    maximum = 0.0
    checks = 0
    count = 0
    with Path(f"output/work/{n}.f32").open("rb") as file:
        for key in reversed(photography.ROLES):
            options = rows[key]["shortlist"]
            options.reverse()
            for row in options:
                error, contacts = verify_candidate(row, file, header["pre"])
                maximum = max(maximum, error)
                checks += contacts
                count += 1
    other = photography.select(rows)
    if other["selection"] != chosen["selection"] or other["cover"] != chosen["cover"]:
        raise ValueError("Presentation order changed selection")
    steps = {r["parameters"]["step"] for r in chosen["selection"].values()}
    if len(steps) != len(photography.ROLES):
        raise ValueError("Repeated moment")
    return {
        "id": n,
        "cover": chosen["cover"],
        "candidates": count,
        "tested": chosen["tested"],
        "sides": 3 * count,
        "maxSideError": maximum,
        "overlaps": checks,
        "contactChecks": chosen["audit"]["contactChecks"],
        "registrationPx": chosen["audit"]["maxContactErrorPx"],
        "reversed": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study")
    p.add_argument("ids", nargs="*", type=int)
    p.add_argument("--jobs", type=int, choices=range(1, 25), default=6)
    args = p.parse_args()
    os.chdir(ROOT)
    ids = photography.catalogue(args.ids)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda n: audit(args.study, n), ids))
    summary = {
        k: sum(r[k] for r in results)
        for k in ["tested", "candidates", "sides", "overlaps", "contactChecks"]
    }
    summary.update(
        covers=dict(Counter(r["cover"] for r in results)),
        recordings=len(results),
        maxSideError=max(r["maxSideError"] for r in results),
        maxRegistrationPx=max(r["registrationPx"] for r in results),
    )
    if not args.ids:
        publish(
            photography.directory(args.study) / "audit.json", dict(totals=summary, rows=results)
        )
    log("Verified", summary)


if __name__ == "__main__":
    main()
