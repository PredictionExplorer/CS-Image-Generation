"""Develop the automatic photographs for each recording.

One surface upload per signature. All derivatives come from the same RGB16
source in linear light. Only complete, verified folders enter the archive.
"""

import argparse
import concurrent.futures
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import photography as camera
import prints
from produce import programs
from screen import ROOT, WORK, assets, jsonfile, log, publish, sha

ARCHIVE = Path("output/observatory")
SCRATCH = WORK / "observatory"
SUFFIXES = {"wall": "-Wall.png", "print": ".png", "src": ".webp", "thumb": "-Preview.webp"}


def recipe():
    digest = hashlib.sha256(bytes.fromhex(camera.version()))
    for f in ["folio/observatory_prints.py", "folio/prints.py", "atelier/profile.mjs"]:
        digest.update(bytes.fromhex(sha(Path(f))))
    return digest.hexdigest()


def develop(source, build, files):
    stage, destination, negative, settings = files
    stem = f"Gravity-{settings['id']}-{settings['role']}"
    images = {fmt: stage / (stem + ext) for fmt, ext in SUFFIXES.items()}
    with (stage / "conversion.log").open("w") as stream:
        hashes = prints.save_images(images, negative, stream)
    details = {fmt: prints.inspect(file, fmt) for fmt, file in images.items()}
    if source != recipe() or build != programs():
        raise ValueError("Optical software changed during development")
    publish(
        stage / "print.json", {**settings, "pixels": hashes, "files": details, "programs": build}
    )
    prints.verify(stage, settings)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage.rename(destination)
    log("Developed", settings["id"], settings["role"])


def verify_print(folder, settings):
    prints.verify(folder, settings)
    n = settings["id"]
    role = settings["role"]
    info = jsonfile(folder / "print.json")
    for fmt, meta in info["files"].items():
        expected = f"Gravity-{n}-{role}" + SUFFIXES[fmt]
        if meta["name"] != expected or prints.inspect(folder / expected, fmt) != meta:
            raise ValueError("Mismatched print")
    subprocess.run(
        [
            "node",
            "atelier/profile.mjs",
            "--check",
            *(folder / info["files"][fmt]["name"] for fmt in ["print", "wall"]),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def separate(source, raw):
    remain = prints.ENVELOPE
    with raw.open("xb") as dest:
        while remain:
            data = source.read(min(8 << 20, remain))
            if not data:
                raise ValueError("Truncated exposure")
            dest.write(data)
            remain -= len(data)


def render(n, folder, study, scale, signature, build, pool, pending, limit, check):
    identity = f"{n:03}"
    input_folder = camera.directory(study) / identity
    selection = camera.verify(input_folder)
    if selection["recipe"] != camera.version() or selection["id"] != n:
        raise ValueError("Capture and scouting recipes differ")
    target = folder / identity
    jobs = []
    for role in camera.ROLES:
        options = dict(
            id=n,
            role=role,
            selected=selection["selection"][role],
            material=selection["material"],
            spatial=scale,
            recording=selection["recording"],
            tracers=selection["tracers"],
            selection=sha(input_folder / "selection.json"),
            recipe=signature,
        )
        destination = target / role
        if destination.exists():
            if check:
                verify_print(destination, options)
            else:
                prints.verify(destination, options)
            continue
        if check:
            raise FileNotFoundError(destination)
        stage = (
            Path(tempfile.mkdtemp(dir=SCRATCH, prefix=f"{identity}-{role}-"))
            .resolve()
            .relative_to(ROOT)
        )
        jobs.append((stage, destination, stage / "exposure.rgba", options))
    if check:
        contacts = jsonfile(target / "contacts.json")
        if (
            contacts["id"] != n
            or contacts["contactChecks"] != 3 * len(camera.ROLES)
            or not 0.0 <= contacts["maxContactErrorPx"] < 0.01
        ):
            raise ValueError("Invalid print registration")
        for src in ("survey.json", "selection.json"):
            if sha(input_folder / src) != sha(target / src):
                raise ValueError("Missing print record")
    if not jobs:
        return
    if shutil.disk_usage(ROOT).free < 8 * 1024**3:
        raise OSError("Insufficient print staging space")
    if (
        camera.recording(n)["sha256"] != selection["recording"]
        or programs() != build
        or recipe() != signature
    ):
        raise ValueError("The recording or renderer changed")
    target.mkdir(parents=True, exist_ok=True)
    for file in ("survey.json", "selection.json"):
        if (target / file).exists():
            if sha(target / file) != sha(input_folder / file):
                raise ValueError("Conflicting selection")
        else:
            shutil.copyfile(input_folder / file, target / (file + ".part"))
            (target / (file + ".part")).rename(target / file)
    rows = [job[-1]["selected"] for job in jobs]
    env = camera.environment(rows, selection["material"])
    cmd = [
        "output/work/gravity",
        str(n),
        "6912",
        "4468",
        str(scale),
        "1",
        *map(str, range(len(jobs))),
    ]
    log("Exposing", n, selection["material"], len(jobs))
    with (
        tempfile.TemporaryFile(dir=SCRATCH) as source,
        assets({"id": n}, target),
        (target / "exposure.log").open("w") as stream,
    ):
        if jsonfile(Path(f"output/work/atelier/{n}-dust.json"))["sha256"] != selection["tracers"]:
            raise ValueError("Different tracers")
        all_rows = [selection["selection"][role] for role in camera.ROLES]
        contact = camera.contact(n, all_rows, selection["material"], 6912, 4468)
        publish(target / "contacts.json", contact)
        subprocess.run(cmd, stdout=source, stderr=stream, env=env, check=True)
        if source.seek(0, os.SEEK_END) != len(rows) * prints.ENVELOPE:
            raise ValueError("Incorrect exposure size")
        source.seek(0)
        for job in jobs:
            if len(pending) >= limit:
                done, _ = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED
                )
                pending.difference_update(done)
                for task in done:
                    task.result()
            separate(source, job[2])
            pending.add(pool.submit(develop, signature, build, job))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study")
    p.add_argument("ids", nargs="*", type=int)
    p.add_argument("--jobs", type=int, choices=range(1, 13), default=6)
    p.add_argument("--spatial", type=int, choices=[1, 2], default=2)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.chdir(ROOT)
    camera.directory(args.study)
    ids = camera.catalogue(args.ids)
    parent = ARCHIVE / args.study / "prints"
    SCRATCH.mkdir(exist_ok=True, parents=True)
    build = programs() if not args.check else None
    signature = recipe()
    pending = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for n in ids:
            render(
                n,
                parent,
                args.study,
                args.spatial,
                signature,
                build,
                pool,
                pending,
                args.jobs,
                args.check,
            )
        for task in concurrent.futures.as_completed(pending):
            task.result()
    log("Verified" if args.check else "Developed", "collection", len(ids) * len(camera.ROLES))


if __name__ == "__main__":
    main()
