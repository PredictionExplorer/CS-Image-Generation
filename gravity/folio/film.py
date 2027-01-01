"""Expose a chronological Gravity film in independently restartable, closed GOPs.

One plan covers the entire recording. A segment changes only the range of
presentation frames and never resets the clock, tracer cache or shutter.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import conjunction
import long_review
import photography
from produce import programs
from screen import ROOT, WORK, assets, jsonfile, log, pipe, publish, sha
from transit import optics

EDITION = "GravityV1"
MATERIAL = "Aurelia"
RENDERER = "Mesa llvmpipe CPU"
WIDTH, HEIGHT, RATE, SCALE, SAMPLES = 3456, 2234, 60, 2, 32
SIZE = f"{WIDTH}x{HEIGHT}"
SEGMENT = RATE * 2
RENDER = ["output/work/gravity", None, str(WIDTH), str(HEIGHT), str(SCALE), str(SAMPLES)]
DESTINATION = Path("output/observatory") / EDITION / "films"
SCRATCH = WORK / "movie" / EDITION
FFMPEG = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-y", "-hwaccel", "none", "-threads", "4"]
COLOUR = [
    "-colorspace",
    "bt709",
    "-color_trc",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_range",
    "tv",
]
MP4 = ["-an", "-movflags", "+faststart+write_colr", "-video_track_timescale", "60000", *COLOUR]
MASTER = [
    *FFMPEG,
    "-s",
    SIZE,
    "-r",
    str(RATE),
    "-pix_fmt",
    "rgba64le",
    "-f",
    "rawvideo",
    "-i",
    "-",
    "-filter_threads",
    "3",
    "-vf",
    "format=gbrp16le,zscale=matrix=709:range=limited:filter=lanczos:chromal=left,"
    "format=yuv420p10le,setparams=range=limited:colorspace=bt709:color_primaries=bt709:color_trc=bt709,setsar=1",
    "-c:v",
    "libx265",
    "-profile:v",
    "main10",
    "-tag:v",
    "hvc1",
    "-preset",
    "veryfast",
    "-crf",
    "6",
    "-g",
    str(SEGMENT),
    "-x265-params",
    "level-idc=5.2:high-tier=1:vbv-maxrate=224000:vbv-bufsize=224000:hrd=1:"
    "aq-mode=2:aq-strength=0.55:cutree=0:psy-rd=1.25:cbqpoffs=-1:crqpoffs=-1:"
    "deblock=-1,-1:no-sao=1:open-gop=0:pools=6:frame-threads=2:log-level=error",
    *MP4,
]


def ranges(count):
    if not 48 * RATE <= count <= 63 * RATE or count % RATE:
        raise ValueError("Unexpected film duration")
    return [(a, min(a + SEGMENT, count)) for a in range(0, count, SEGMENT)]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inspect(file, count, master=True, small=False):
    details = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", file])
    )
    (s,) = details["streams"]
    expected = dict(
        width=1296 if small else WIDTH,
        height=838 if small else HEIGHT,
        nb_frames=str(count),
        avg_frame_rate="60/1",
        codec_name="hevc" if master else "h264",
        pix_fmt="yuv420p10le" if master else "yuv420p",
        display_aspect_ratio="1728:1117",
        color_transfer="bt709",
        color_space="bt709",
        color_primaries="bt709",
    )
    if any(s.get(k) != v for k, v in expected.items()) or not math.isclose(
        float(s["duration"]), count / RATE, rel_tol=0, abs_tol=1e-5
    ):
        raise ValueError(f"Stream mismatch {file}")
    return {**expected, "bytes": file.stat().st_size, "sha256": sha(file)}


def prepare(n, folder):
    root = photography.directory(EDITION)
    proof = photography.verify(root / f"{n:03}")
    shot = conjunction.verified(root / "conjunction" / f"{n:03}.json")
    header = photography.recording(n)
    plan = shot["plan"]
    if (
        header["sha256"] != shot["recording"]
        or proof["recording"] != header["sha256"]
        or shot["photography"] != EDITION
        or proof["material"] != MATERIAL
        or plan["id"] != n
        or proof["tracers"] != jsonfile(Path(f"output/work/atelier/{n}-dust.json"))["sha256"]
    ):
        raise ValueError("Different recording or camera")
    env = optics(plan)
    env.update(GRAVITY_BODIES=MATERIAL, GRAVITY_SHUTTER="motion")
    geometry = json.loads(
        subprocess.check_output([WORK / "transit-geometry", str(n), folder / "film.csv"], env=env)
    )
    if {k: v for k, v in geometry.items() if k != "shutter"} != shot["measurements"]:
        raise ValueError("Film does not reproduce the survey")
    cmd = [RENDER[0], str(n), *RENDER[2:]]
    checks = json.loads(subprocess.check_output([*cmd, "audit"], env=env))
    count = long_review.exposures(geometry, SAMPLES)
    if (
        checks["id"] != n
        or checks["surface"] != "Folio"
        or checks["contactChecks"] != 3 * count
        or not 0 <= checks["maxContactErrorPx"] < 0.01
    ):
        raise ValueError("The projected sheet missed a contact")
    data = dict(
        id=n,
        seed=header["seed"],
        traitsSha256=header["traitsSha256"],
        recording=header["sha256"],
        tracers=proof["tracers"],
        plan=plan,
        match=shot["match"],
        geometry=geometry,
        contacts=checks,
        material=MATERIAL,
        renderer=RENDERER,
        width=WIDTH,
        height=HEIGHT,
        samples=SAMPLES,
        spatial=SCALE,
        programs=programs(),
        encoding=fingerprint(MASTER),
        engine=photography.version(),
    )
    return data, cmd, env


def cpu_exposure(exposure):
    return exposure.is_file() and "Headless llvmpipe (" in exposure.read_text()


def segment(folder, index, cmd, env, signature):
    first, end = index
    stem = folder / f"{first:06}"
    stamp = stem.with_suffix(".json")
    output = stem.with_suffix(".mp4")
    exposure = stem.with_suffix(".log")
    need = dict(first=first, end=end, recipe=signature)
    if stamp.exists():
        packet = jsonfile(stamp)
        if any(packet[k] != v for k, v in need.items()):
            raise ValueError("Segment belongs to a different negative")
        if (
            cpu_exposure(exposure)
            and output.is_file()
            and packet["stream"]["sha256"] == sha(output)
        ):
            return output
    if shutil.disk_usage(folder).free < 8 * 1024**3:
        raise OSError("Insufficient capacity to expose a new segment")
    start = time.monotonic()
    partial = stem.with_suffix(".part.mp4")
    log("Starting", cmd[1], first, end)
    pipe(
        [*cmd, "film"],
        [*MASTER, partial],
        {**env, "GRAVITY_FIRST": str(first), "GRAVITY_END": str(end)},
        exposure,
    )
    if not cpu_exposure(exposure):
        raise RuntimeError("Missing CPU attestation")
    stream = inspect(partial, end - first)
    subprocess.run([*FFMPEG, "-i", partial, "-f", "null", "-"], check=True)
    partial.replace(output)
    publish(stamp, {**need, "stream": stream})
    log("Exposed", cmd[1], first, end, round(time.monotonic() - start, 1), "s")
    return output


def assemble(folder, master, parts):
    # Source filenames are generated from frame numbers. No user strings
    # are interpolated into the concat demuxer's input language.
    playlist = folder / "parts.txt"
    playlist.write_text("".join(f"file {p.name}\n" for p in parts))
    subprocess.run(
        [
            *FFMPEG,
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            playlist,
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-tag:v",
            "hvc1",
            *MP4,
            master,
        ],
        check=True,
    )


def web(source, dest, small):
    # Explicitly request the same primaries and transfer. Dither from the
    # checked 10-bit master once. There is no hardware decode or encode.
    size = "w=1296:h=838:filter=lanczos:" if small else ""
    ratio = "setdar=1728/1117:max=65535" if small else "setsar=1"
    vf = f"zscale={size}dither=ordered,format=yuv420p,{ratio}"
    command = [
        *FFMPEG,
        "-i",
        source,
        "-filter_threads",
        "6",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-profile:v",
        "high",
        "-crf",
        "15" if small else "14",
        "-maxrate",
        "18M" if small else "80M",
        "-bufsize",
        "36M" if small else "160M",
        "-g",
        "120",
        "-threads",
        "12",
    ]
    if small:
        command += [
            "-bsf:v",
            "h264_metadata=sample_aspect_ratio=3352/3351:colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
        ]
    subprocess.run([*command, *MP4, dest], check=True)


def finish(folder, parts, info, final):
    count = info["geometry"]["frames"]
    with tempfile.TemporaryDirectory(dir=folder) as build:
        staging = Path(build) / "verified"
        staging.mkdir()
        master = staging / "master.mp4"
        assemble(folder, master, parts)
        streams = {}
        for name in ["master", "web", "mobile"]:
            file = staging / (name + ".mp4")
            if name != "master":
                web(master, file, name == "mobile")
            desc = inspect(file, count, master=name == "master", small=name == "mobile")
            streams[name] = desc
            shutil.copyfile(folder / "film.csv", file.with_suffix(".csv"))
            publish(
                file.with_suffix(".json"),
                {
                    **info,
                    "width": desc["width"],
                    "height": desc["height"],
                    "sha256": desc["sha256"],
                },
            )
            long_review.check(file)
        publish(staging / "film.json", {**info, "streams": streams})
        staging.rename(final)


def verify(folder, n):
    data = jsonfile(folder / "film.json")
    if (
        data["id"] != n
        or data.get("renderer") != RENDERER
        or data["material"] != MATERIAL
        or set(data["streams"]) != {"master", "web", "mobile"}
    ):
        raise ValueError("Unrecognized delivery")
    frames = data["geometry"]["frames"]
    ranges(frames)
    for name, desc in data["streams"].items():
        stats = jsonfile(folder / "review" / (name + ".json"))
        check = inspect(folder / (name + ".mp4"), frames, name == "master", name == "mobile")
        if (
            check != desc
            or stats.get("id") != n
            or desc["sha256"] != stats["sha256"]
            or stats["frames"] != frames
            or stats["duplicates"]
        ):
            raise ValueError("Unverified delivery")
    return data


def render(n, jobs):
    base = SCRATCH / f"{n:03}"
    final = DESTINATION / f"{n:03}"
    base.mkdir(parents=True, exist_ok=True)
    DESTINATION.mkdir(parents=True, exist_ok=True)
    with (base / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if final.exists():
            verify(final, n)
            return
        with assets({"id": n}, base):
            info, cmd, env = prepare(n, base)
            key = fingerprint(info)
            folder = base / key
            folder.mkdir(exist_ok=True)
            publish(folder / "receipt.json", info)
            spans = ranges(info["geometry"]["frames"])
            with ThreadPoolExecutor(jobs) as pool:
                pending = [pool.submit(segment, folder, p, cmd, env, key) for p in spans]
                try:
                    for task in as_completed(pending):
                        task.result()
                except BaseException:
                    for task in pending:
                        task.cancel()
                    raise
            if info["programs"] != programs() or info["engine"] != photography.version():
                raise ValueError("Source changed while rendering")
            shutil.copyfile(base / "film.csv", folder / "film.csv")
            finish(folder, [p.result() for p in pending], info, final)
            verify(final, n)
            log("Accepted", n, info["geometry"]["frames"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", type=int)
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    os.chdir(ROOT)
    render(photography.catalogue([args.id])[0], args.jobs)
