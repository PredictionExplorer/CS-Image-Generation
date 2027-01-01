"""Move through a measured photographic double eclipse at real source time.

The orbit remains chronological. Close approaches with a long future open
the film. Later ones interrupt the moving trio before the final inscription.
"""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

from photography import camera, catalogue, directory, recording, survey, verify
from screen import ROOT, WORK, jsonfile, log, publish
from transit import optics


def trial(config):
    proc = subprocess.run(
        [WORK / "transit-geometry", str(config["id"])], env=optics(config), capture_output=True
    )
    if proc.returncode:
        if proc.stderr.strip() in (
            b"Invalid recording interval",
            b"The eclipse is too near a recording boundary",
            b"Unusable eclipse framing",
        ):
            return None
        raise RuntimeError(proc.stderr.decode())
    result = json.loads(proc.stdout)
    if result["id"] != config["id"] or "alignment" not in result:
        raise ValueError("Missing alignment report")
    return result


def measure(config):
    data = trial(config)
    if data and data["flips"] and not (data["empty"] or data["pairCrop"] or data["cropped"]):
        config = {**config, "hold": 1}
        data = trial(config)
    if not data:
        return None
    return {"camera": config, "report": data}


def viable(r):
    a = r["alignment"]
    return (
        not any(r[k] for k in ("empty", "flips", "cropped", "pairCrop", "wrongFront", "grazes"))
        and r["aperture"] > 0
        and r["tip"] > 48
        and a["marginPx"] > 67.0
        and a["longest"] >= 43
        and min(a["coverage"]) > 0.12
        and max(a["coverage"]) < 0.89
        and a["errorPx"] < 0.01
    )


def cost(item):
    r = item["report"]
    a = r["alignment"]
    span = (r["last"] - r["first"]) / 999999.0
    seconds = a["longest"] / 60.0
    event = (
        13 * abs(seconds - 2.36)
        + 0.031 * abs(481.0 - a["eventTravel"])
        + 0.27 * max(0, 114.0 - a["marginPx"])
        + 21.0 * abs(0.43 - sum(a["coverage"]) / 2.0)
        + 0.08 * max(0.0, r["radial"] - 2.1) ** 2
    )
    motion = (
        74.0 * max(0.0, 0.82 - span)
        + 1.81 * max(0.0, 9.0 - r["movement"])
        + 1.09 * max(0.0, r["speed"] - 29.0)
        + 1.94 * max(0.0, r["accel"] - 2.7)
        + 3.9 * max(0.0, r["accel"] - 4.9) ** 2
        + 0.22 * r["held"]
        + 0.063 * r["quiet"]
        + 0.29 * max(0, r["quiet"] - 116)
        + 0.066 * max(0.0, r["overlap"] - 66)
        + 19.0 * max(0.0, 0.78 - r["balance"])
        + 53.0 * max(0.0, 0.07 - r["area"])
        + 7.4 * r["rest"]
    )
    composition = (
        0.17 * max(0.0, 110.0 - r["tip"])
        + 0.027 * max(0.0, 617.0 - r["finalGap"])
        + 0.16 * max(0.0, 398.0 - r["finalGap"])
        + 0.011 * max(0.0, 750.0 - r["painted"])
        + 27.0 * max(0.0, 0.73 - r["finalWidth"])
        + 41.0 * max(0.0, 0.62 - r["finalHeight"])
        + 32.0 * max(0.0, 0.63 - r["finalBalance"])
    )
    # Prefer the original winning negative whenever it has a sound motion
    # envelope. A lower-ranked moment can still rescue a difficult film.
    direction = item["camera"]
    optics = (
        (1000 - item["quality"]) * 0.21
        + (0 if item["match"] else 19)
        + 0.039 * direction.get("trim", 0)
        + 1.1 * direction.get("tracking", 0)
    )
    return (
        round(10000 * (event + motion + composition + optics)),
        direction["negative"],
        direction["angle"],
        direction.get("trim", 0),
        direction.get("rate", 100),
        direction.get("tracking", 0),
    )


def solve(n, root, pool, source=None):
    if source:
        input_dir = directory(source) / f"{n:03}"
        original = verify(input_dir)
        study = jsonfile(input_dir / "survey.json")
        matched = original["selection"]["Syzygy"]["camera"]
    else:
        study = survey(n)
        matched = study["roles"]["Syzygy"]["shortlist"][0]["camera"]
    clips = study["roles"]["Syzygy"]["shortlist"]
    if source:
        from photography import grade

        ratings = {q["camera"]: grade(q, q["light"]) for q in clips}
        clips = [q for q in clips if ratings[q["camera"]]]
        scores = {q["camera"]: ratings[q["camera"]]["score"] for q in clips}
    else:
        scores = {q["camera"]: round(10 * q["geometry"]) for q in clips}
    clips.sort(key=lambda q: (q["camera"] != matched, -scores[q["camera"]], q["camera"]))
    tests = set()
    shots = []

    def examine(cases):
        batch = sorted(set(cases) - tests)
        tests.update(batch)

        def options(c):
            negative, angle, rate, trim, tracking = c
            packet = {"id": n, "take": 0, "angle": angle, "negative": negative}
            if tracking:
                packet["tracking"] = tracking
            if rate != 100:
                packet["rate"] = rate
            if trim:
                packet["trim"] = trim
            return packet

        for item in pool.map(measure, map(options, batch)):
            if item:
                key = item["camera"]["negative"]
                shots.append(dict(item, quality=scores[key], match=key == matched))

    examine(
        (q["camera"], a, 100, 0, 0)
        for i, q in enumerate(clips)
        for a in (range(8) if i < 5 else (0, 1, 4, 5))
    )
    examine((q["camera"], a, 100, 0, t) for q in clips[:6] for a in range(8) for t in (1, 2))
    usable = sorted((q for q in shots if viable(q["report"])), key=cost)
    best = usable[0] if usable else None
    if (
        not best
        or not best["match"]
        or best["report"]["speed"] > 33.0
        or best["report"]["accel"] > 5.0
        or best["report"]["quiet"] > 96
        or best["report"]["finalGap"] < 438.0
        or best["report"]["held"] > 37
        or best["report"]["tip"] < 81.0
        or best["report"]["alignment"]["longest"] < 63
    ):
        # Try less zoom velocity, different angular speed and a slightly
        # earlier final reading. The event still hits the original sample.
        examine(
            (q["camera"], angle, rate, trim, t)
            for q in clips[:4]
            for t in (0, 1, 2)
            for angle in (0, 1, 2, 3)
            for rate, trim in ((71, 0), (121, 0), (86, 17), (103, 32), (90, 63), (111, 91))
        )
        usable = sorted((q for q in shots if viable(q["report"])), key=cost)
    if not usable:
        examine(
            (q["camera"], angle, 82, trim, 2)
            for q in clips
            for angle in (2, 3, 6, 7)
            for trim in (13, 42, 86)
        )
        usable = sorted((q for q in shots if viable(q["report"])), key=cost)
    if not usable:
        raise ValueError(f"No usable motion envelope for {n}")
    choice = usable[0]
    mark = camera({"camera": choice["camera"]["negative"]})
    if not (0 <= mark["step"] < 1000000 and mark["kind"] == 6):
        raise ValueError("Not a conjunction")
    geometry = choice["report"]
    log(
        "Aligned",
        n,
        len(tests),
        "same",
        choice["match"],
        "through",
        geometry["apex"],
        "seconds",
        round(geometry["alignment"]["longest"] / 60.0, 2),
        "travel",
        round(geometry["movement"], 2),
        "peak",
        round(geometry["speed"], 2),
        "accel",
        round(geometry["accel"], 2),
        "margin",
        round(geometry["alignment"]["marginPx"]),
        "tip",
        round(geometry["tip"]),
    )
    result = dict(
        id=n,
        plan=choice["camera"],
        measurements=geometry,
        shortlist=usable[:12],
        candidates=len(tests),
        recording=recording(n)["sha256"],
        photography=source,
        match=choice["match"],
    )
    publish(root / f"{n:03}.json", result)


def verified(path):
    data = jsonfile(path)
    best = min(data["shortlist"], key=cost)
    if (
        data["id"] != data["plan"]["id"]
        or best["camera"] != data["plan"]
        or best["report"] != data["measurements"]
        or not viable(best["report"])
    ):
        raise ValueError(f"Unverified double eclipse {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("ids", nargs="*", type=int)
    parser.add_argument("--photos")
    parser.add_argument("--jobs", type=int, choices=range(1, 97), default=8)
    args = parser.parse_args()
    os.chdir(ROOT)
    root = directory(args.study) / "conjunction"
    root.mkdir(exist_ok=True, parents=True)
    count = 0
    ids = catalogue(args.ids)
    errors = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for n in ids:
            path = root / f"{n:03}.json"
            try:
                if not path.exists():
                    solve(n, root, pool, args.photos)
                data = verified(path)
                if data["photography"] != args.photos:
                    raise ValueError("Different survey")
                count += data["candidates"]
            except ValueError as exc:
                errors.append(n)
                log("Failed", n, exc)
    if errors:
        raise RuntimeError(errors)
    log("Complete", len(ids), count)


if __name__ == "__main__":
    main()
