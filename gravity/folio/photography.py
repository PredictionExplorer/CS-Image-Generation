"""Photograph a full replay using only orbital geometry and measured proof light.

No model, inference service, hand-selected frame, or film camera plan is an
input. Proofs are scored on one device. Archive the integer scores, negatives
and recording hashes to reproduce a selection exactly on any other machine.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from produce import edition, programs
from screen import ROOT, WORK, jsonfile, log, publish, sha

ROLES = ("Eclipse", "Slingshot", "Horizon", "Orbit", "Inscription", "Syzygy")
MATERIALS = (
    "Original",
    "Solar",
    "Strata",
    "Vitreous",
    "Helios",
    "Boreal",
    "Gilded",
    "Atlas",
    "Radiant",
    "Nightfall",
    "Meridian",
    "Solstice",
    "Equinox",
    "Aurelia",
    "Sable",
    "Opaline",
)
RESEARCH = WORK / "photography"
PROOF_WIDTH = 1296
PROOF_HEIGHT = 838
PROOFS = 24


def recording(n):
    header = jsonfile(Path(f"output/work/{n}.json"))
    data = Path(f"output/work/{n}.f32")
    if header["id"] != n or header["steps"] != 1_000_000 or header["sha256"] != sha(data):
        raise ValueError(f"Recording mismatch for {n}")
    return header


def clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("GRAVITY_")}


def environment(rows, material):
    if material not in MATERIALS:
        raise ValueError("Unknown stellar material")
    return {
        **clean_env(),
        "GRAVITY_PHOTOS": "\n".join(row["camera"] for row in rows),
        "GRAVITY_BODIES": material,
        "GRAVITY_INK": "Cadence",
        "GRAVITY_SURFACE": "triangle",
        "GRAVITY_FINISH": "Passage",
        "GRAVITY_LOOK": "Folio",
        "GRAVITY_16BIT": "1",
    }


def camera(row):
    kind, step, start, front, back, *values = row["camera"].split()
    keys = ("yaw", "elevation", "roll", "eye", "zoom", "size", "pressure", "shiftX", "shiftY")
    result = dict(zip(keys, map(float, values), strict=True))
    result.update(
        kind=int(kind), step=int(step), start=int(start), front=int(front), back=int(back)
    )
    if not (
        1 <= result["kind"] <= len(ROLES)
        and 0 <= result["start"] < result["step"] < 1_000_000
        and 0 <= result["front"] < 3
        and 0 <= result["back"] < 3
        and result["front"] != result["back"]
        and all(math.isfinite(v) for v in result.values())
    ):
        raise ValueError("Invalid camera")
    return result


def survey(n):
    data = subprocess.check_output([WORK / "photographer", str(n), str(PROOFS)], env=clean_env())
    result = json.loads(data)
    require_search(result, n)
    return result


def require_search(result, n):
    if result["id"] != n or result["steps"] != 1_000_000 or set(result["roles"]) != set(ROLES):
        raise ValueError("Incomplete survey")
    cast = set()
    for i, role in enumerate(ROLES, 1):
        group = result["roles"][role]
        if not (
            3 <= len(group["shortlist"]) <= PROOFS and group["tested"] >= group["accepted"] > 0
        ):
            raise ValueError("Missing candidate views")
        for row in group["shortlist"]:
            meta = camera(row)
            cast.add((meta["front"], meta["back"]))
            if role == "Syzygy":
                pair = row["pairCover"]
                if (
                    len(pair) != 2
                    or not (0.12 < min(pair) <= max(pair) < 0.89)
                    or any(
                        h[3] >= row["heads"][meta["front"]][3]
                        for j, h in enumerate(row["heads"])
                        if j != meta["front"]
                    )
                ):
                    raise ValueError("False double eclipse")
            if meta["kind"] != i or row["marginPx"] <= 0 or len(row["heads"]) != 3:
                raise ValueError("Mismatched framing or missing margin")
    if len(cast) != 1:
        raise ValueError("Changed cast within a recording")


def contact(n, rows, material, width, height):
    result = json.loads(
        subprocess.check_output(
            ["output/work/gravity", str(n), str(width), str(height), "1", "1", "audit"],
            env=environment(rows, material),
            stderr=subprocess.DEVNULL,
        )
    )
    if (
        result["id"] != n
        or result["surface"] != "Folio"
        or result["contactChecks"] != 3 * len(rows)
        or not (0 <= result["maxContactErrorPx"] < 0.01)
    ):
        raise ValueError("Invalid mesh contact")
    return result


def meter(n, rows, material, folder):
    diagrams = folder / "fields.txt"
    diagrams.write_text(
        "".join(" ".join(str(v) for head in row["heads"] for v in head) + "\n" for row in rows)
    )
    w, h = str(PROOF_WIDTH), str(PROOF_HEIGHT)
    cmd = ["output/work/gravity", str(n), w, h, "1", "1", *map(str, range(len(rows)))]
    env = environment(rows, material)
    with (
        (folder / "proofs.log").open("w") as output,
        subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=output) as source,
    ):
        try:
            raw = subprocess.check_output(
                [WORK / "light-meter", w, h, diagrams], stdin=source.stdout
            )
        finally:
            source.stdout.close()
        if source.wait():
            raise RuntimeError("Proof renderer failed")
    result = [json.loads(line) for line in raw.splitlines()]
    if len(result) != len(rows):
        raise ValueError("Missing proof readings")
    return result


def sat(x):
    return max(0.0, min(1.0, x))


def near(x, target, spread):
    return math.exp(-(((x - target) / spread) ** 2))


def grade(row, light):
    """Score one exposure. All input values come from geometry or proof pixels."""
    p = camera(row)
    eclipse, portrait, horizon, drawing = (p["kind"] == i for i in [1, 2, 3, 5])
    double = p["kind"] == 6
    visible = [d for d in light["discs"] if d is not None]
    if len(visible) < (2 if eclipse or portrait else 3):
        return None
    eclipse = eclipse or double
    separation = min(d["rim"] for d in visible)
    detail = sum(min(1.0, d["contrast"] / 0.111) for d in visible) / len(visible)
    relief = (
        0.57 * separation + 0.23 * detail + 0.20 * sum(d["rim"] for d in visible) / len(visible)
    )
    # Glints are welcome. Fields with broad blown regions, heavy tangles or
    # raised blacks lose against a clean arrangement of the very same orbit.
    # Compare the white fraction to the visible area of the emitters.
    # A larger photosphere naturally supplies more bright pixels.
    area = sum(
        math.pi * r * r for (x, y, r, _), d in zip(row["heads"], light["discs"], strict=True) if d
    )
    tolerance = 0.0017 + 0.0044 * area
    headroom = 1.0 - sat(light["white"] / tolerance + 0.36 * light["hot"])
    target = 0.55 if horizon else 0.53 if eclipse or portrait else 0.61 if drawing else 0.47
    quiet = near(light["quiet"], target, 0.33)
    exposure = (
        0.37 * headroom
        + 0.33 * quiet
        + 0.30 * near(light["field"], 0.213 if not horizon else 0.161, 0.138)
    )
    x, y = light["balance"]
    sx, sy = light["extent"]
    # Preserve intentional off-centre framing. A pair near a third can
    # counterbalance a long trail without having to sit on the optical axis.
    desired = 0.102 if double else 0.19 if eclipse else 0.24 if portrait else 0.12
    centre = near(math.hypot(x, 0.79 * y), desired, 0.292)
    cross = near(sx, 0.33 if eclipse else 0.468, 0.231)
    height = near(sy, 0.305 if horizon else 0.437, 0.228)
    balance = 0.52 * centre + 0.24 * cross + 0.24 * height
    air = near(light["occupancy"], 0.62 if horizon else 0.59 if eclipse else 0.71, 0.24)
    margin = 1.0 - sat((light["marginLight"] - 0.006) / 0.032)
    line = near(light["wires"], 0.073 if drawing else 0.049, 0.061)
    colour = sat((light["chroma"] - 0.04) / 0.215)
    tone = 0.29 * air + 0.25 * margin + 0.25 * line + 0.21 * colour
    if eclipse:
        # Measure the surviving arc and the shadow separately. In particular
        # don't mistake a completely hidden light source for a good eclipse.
        dark = light["discs"][p["front"]]
        bright = light["discs"][p["back"]]
        if not dark or not bright:
            return None
        if double:
            partner = light["discs"][3 - p["front"] - p["back"]]
            bright = {"light": min(bright["light"], partner["light"])}
        signal = 0.66 * sat((bright["light"] - dark["light"]) / 0.51) + 0.34 * sat(
            dark["contrast"] / 0.081
        )
    else:
        signal = 0.53 * sat(light["glints"] / 0.024) + 0.47 * sat((light["bright"] - 0.006) / 0.044)
    optical = 0.28 * relief + 0.22 * balance + 0.20 * tone + 0.16 * exposure + 0.14 * signal
    # Store scores as integers. Break exact ties on the negative, never the
    # order in which a graphics card or a parallel job returned the proofs.
    marks = {
        "relief": relief,
        "balance": balance,
        "tone": tone,
        "exposure": exposure,
        "signal": signal,
    }
    quality = round(1000 * optical)
    score = round(6.1 * row["geometry"] + 0.39 * quality)
    return dict(score=score, optical=quality, **{k: round(1000 * v) for k, v in marks.items()})


def distinction(name, row):
    """Judge the defining feature of a picture, separately from its exposure.

    A photograph of a narrow crescent and a bright long exposure can have
    radically different histograms while each is doing its job well.
    """
    lens = row["parameters"]
    light = row["light"]
    if name == "Syzygy":
        a, b = row["pairCover"]
        partial = sat(min(a, b) / 0.315) * sat((1.0 - max(a, b)) / 0.416)
        arcs = near(row["flow"], 0.795, 0.296)
        return 0.54 * partial + 0.24 * arcs + 0.22 * sat(row["event"] / 0.84)
    if name == "Eclipse":
        ratio = row["cover"]
        shadow = light["discs"][lens["front"]]
        thin = near(ratio, 0.805, 0.21)
        drama = near(ratio, 0.494, 0.164) * sat(shadow["contrast"] / 0.124)
        return 0.62 * max(thin, drama) + 0.38 * sat(row["event"] / 0.95)
    if name == "Slingshot":
        return (
            0.49 * sat(row["flow"])
            + 0.29 * sat(row["event"] / 0.97)
            + 0.22 * sat(lens["zoom"] / 4.7)
        )
    if name == "Horizon":
        return (
            0.39 * near(lens["elevation"], 4.0, 5.4)
            + 0.31 * sat(row["event"] / 0.91)
            + 0.30 * row["flow"]
        )
    if name == "Orbit":
        u, v, w = [(x, y) for x, y, *_ in row["heads"]]
        spread = abs((v[0] - u[0]) * (w[1] - u[1]) - (w[0] - u[0]) * (v[1] - u[1]))
        return 0.33 * sat(spread / 0.98) + 0.32 * row["event"] + 0.35 * row["flow"]
    return (
        0.47 * row["flow"]
        + 0.28 * sat(light["chroma"] / 0.26)
        + 0.25 * near(light["glints"], 0.031, 0.027)
    )


def cover_score(name, choice):
    # The geometry score ranks cameras WITHIN one subject. It is not a
    # common scale for ranking pictures across forms. Use photometry plus
    # the clarity of the event a viewer can recognize at a distance.
    mark = choice["marks"]
    return round(0.68 * mark["optical"] + 0.10 * mark["relief"] + 220 * distinction(name, choice))


def select(roles):
    """Choose six independent pictures and a lead without a token number."""
    selected = {}
    ranking = []
    for name in ROLES:
        group = roles[name]
        candidates = group["shortlist"]
        graded = [
            dict(row, marks=marks)
            for row in candidates
            if (marks := grade(row, row["light"])) is not None
        ]
        # Two portraits should never silently become copies of one frame.
        used = {r["parameters"]["step"] for r in selected.values()}
        distinct = [candidate for candidate in graded if camera(candidate)["step"] not in used]
        if len(distinct) >= 2:
            graded = distinct
        if len(graded) < 2:
            raise ValueError(f"Too few resolved candidates for {name}")

        # Preserve alternatives if the two wider views land on the same event.
        def decision(row):
            prior = [abs(row["arc"] - v["arc"]) for v in selected.values()]
            distance = min(prior, default=1e6)
            penalty = round(33.0 * max(0.0, 1.0 - distance / 0.74) ** 2)
            return (penalty - row["marks"]["score"], -row["marks"]["optical"], row["camera"])

        choice = min(graded, key=decision)
        choice["marginOverNext"] = sorted(decision(r)[0] for r in graded)[1] - decision(choice)[0]
        choice["parameters"] = camera(choice)
        choice["unresolved"] = sum(grade(row, row["light"]) is None for row in candidates)
        selected[name] = choice
        choice["coverScore"] = cover_score(name, choice)
        ranking.append((-choice["coverScore"], name))
    return {"cover": min(ranking)[1], "selection": selected}


def version():
    digest = hashlib.sha256(bytes.fromhex(edition()))
    for name in ["Photographer.cpp", "LightMeter.cpp", "photography.py"]:
        digest.update(bytes.fromhex(sha(Path("folio") / name)))
    return digest.hexdigest()


def run(n, material, parent, recipe, build):
    target = parent / f"{n:03d}"
    if target.exists():
        data = jsonfile(target / "selection.json")
        if data["recipe"] != recipe or data["material"] != material or data["id"] != n:
            raise ValueError("Conflicting experiment")
        verify(target)
        log("Verified", n)
        return
    header = recording(n)
    if programs() != build or version() != recipe:
        raise RuntimeError("Changed optics during a survey")
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp)
        survey_data = survey(n)
        rows = [row for name in ROLES for row in survey_data["roles"][name]["shortlist"]]
        audit = contact(n, rows, material, 3456, 2234)
        with (stage / "check.log").open("w") as stream:
            subprocess.run(
                ["python3", "server/check-cache.py", str(n), "Folio"],
                stderr=stream,
                stdout=stream,
                check=True,
            )
        dust = jsonfile(Path(f"output/work/atelier/{n}-dust.json"))
        readings = meter(n, rows, material, stage)
        for row, value in zip(rows, readings, strict=True):
            row["light"] = value
        winner = select(survey_data["roles"])
        publish(stage / "survey.json", survey_data)
        tested = sum(r["tested"] for r in survey_data["roles"].values())
        result = dict(
            id=n,
            material=material,
            recipe=recipe,
            recording=header["sha256"],
            tracers=dust["sha256"],
            survey=sha(stage / "survey.json"),
            tested=tested,
            proofs=len(rows),
            audit=audit,
            **winner,
        )
        publish(stage / "selection.json", result)
        verify(stage)
        stage.rename(target)
        log(
            "Selected",
            n,
            result["cover"],
            tested,
            len(rows),
            [v["marks"]["score"] for v in winner["selection"].values()],
        )


def verify(folder):
    data = jsonfile(folder / "selection.json")
    packet = folder / "survey.json"
    source = jsonfile(packet)
    require_search(source, data["id"])
    result = select(source["roles"])
    proposals = sum(len(g["shortlist"]) for g in source["roles"].values())
    audit = data["audit"]
    if (
        audit["id"] != data["id"]
        or audit["contactChecks"] != 3 * proposals
        or not 0 <= audit["maxContactErrorPx"] < 0.01
        or data["proofs"] != proposals
        or data["tested"] != sum(g["tested"] for g in source["roles"].values())
    ):
        raise ValueError("Mismatched proof counts")
    if (
        sha(packet) != data["survey"]
        or result["selection"] != data["selection"]
        or result["cover"] != data["cover"]
    ):
        raise ValueError("The light readings do not reproduce the selected photographs")
    return data


def catalogue(ids):
    all_ids = jsonfile(WORK / "records/index.json")["ids"]
    if len(set(ids)) != len(ids) or not set(ids) <= set(all_ids):
        raise ValueError("Missing or repeated Signature")
    return ids or all_ids


def directory(label):
    if not label.isascii() or not label.isalnum():
        raise ValueError("Invalid study name")
    return RESEARCH / label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("ids", nargs="*", type=int)
    parser.add_argument("--material", choices=MATERIALS, default="Helios")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    parent = directory(args.study)
    ids = catalogue(args.ids)
    if args.check:
        for n in ids:
            verify(parent / f"{n:03}")
        log("Verified", len(ids))
        return
    parent.mkdir(parents=True, exist_ok=True)
    recipe, build = version(), programs()
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda n: run(n, args.material, parent, recipe, build), ids))
    log("Complete", len(ids))


if __name__ == "__main__":
    main()
