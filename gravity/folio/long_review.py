"""Screen every displayed frame of a variable-duration movement."""

import argparse
import csv
import itertools
import json
import os
import statistics
import subprocess
from pathlib import Path

from screen import ROOT, WORK, jsonfile, log, publish, sha


def exposures(cam, limit):
    """Return the actual sample count used by the renderer and contact test."""
    if not 1 <= limit <= 32:
        raise ValueError("Invalid shutter limit")
    if "shutter" not in cam:
        return cam["frames"] * limit
    counts = cam["shutter"]
    if (
        len(counts) != cam["frames"]
        or limit != 32
        or any(type(n) is not int or n % 2 or not 10 <= n <= limit for n in counts)
        or any(abs(x - y) > 2 for x, y in itertools.pairwise(counts))
    ):
        raise ValueError("Invalid shutter schedule")
    return sum(counts)


def check(file):
    meta = jsonfile(file.with_suffix(".json"))
    cam = meta["geometry"]
    count = cam["frames"]
    ident = meta["id"]
    receipt = meta["sha256"]
    if sha(file) != receipt:
        raise ValueError(file)
    raw = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "packet=pts_time:stream=width,height,avg_frame_rate,nb_frames,duration,color_space,color_primaries,color_transfer,display_aspect_ratio,codec_name,pix_fmt",
                "-of",
                "json",
                file,
            ]
        )
    )
    (stream,) = raw["streams"]
    expected = {
        "width": meta["width"],
        "height": meta["height"],
        "avg_frame_rate": "60/1",
        "nb_frames": str(count),
        "display_aspect_ratio": "1728:1117",
        "color_space": "bt709",
        "color_primaries": "bt709",
        "color_transfer": "bt709",
    }
    if (
        any(stream[k] != v for k, v in expected.items())
        or abs(float(stream["duration"]) - count / 60) > 1.0e-5
    ):
        raise ValueError(stream)
    pts = sorted(float(r["pts_time"]) for r in raw["packets"])
    if len(pts) != count or any(abs(x - f / 60) > 1.0e-6 for f, x in enumerate(pts)):
        raise ValueError("Timing")
    if (
        meta["contacts"]["contactChecks"] != 3 * exposures(cam, meta["samples"])
        or meta["contacts"]["maxContactErrorPx"] >= 0.01
        or cam["empty"]
        or cam["flips"]
    ):
        raise ValueError("Invalid geometry")
    folder = file.parent / "review"
    folder.mkdir(parents=True, exist_ok=True)
    proof = folder / (file.stem + ".raw")
    metrics = proof.with_suffix(".csv")
    decode = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-nostdin",
        "-threads",
        "6",
        "-filter_threads",
        "3",
        "-i",
        file,
        "-vf",
        "scale=432:280:flags=area,format=rgb24",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-",
    ]
    with subprocess.Popen(decode, stdout=subprocess.PIPE) as video:
        try:
            subprocess.run(
                [WORK / "long-measure", file.with_suffix(".csv"), metrics, proof, str(count)],
                check=True,
                stdin=video.stdout,
                stdout=subprocess.DEVNULL,
            )
        finally:
            video.stdout.close()
        if video.wait():
            raise ValueError("Decode failed")
    if proof.stat().st_size != 60 * 432 * 280 * 3:
        raise ValueError("Frame count")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-s",
            "432x280",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-i",
            proof,
            "-filter_threads",
            "4",
            "-vf",
            "scale=207:134:flags=lanczos,tile=10x6:padding=2:color=0x0b0c10",
            "-frames:v",
            "1",
            "-q:v",
            "2",
            proof.with_suffix(".jpg"),
        ],
        check=True,
    )
    proof.unlink()
    with metrics.open() as source:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(source)]
    if len(rows) != count or any(row["frame"] != j for j, row in enumerate(rows)):
        raise ValueError("Incomplete measurements")
    changes = [r["change"] for r in rows]
    relative = [
        (changes[i] / max(0.001, statistics.median(changes[i - 5 : i] + changes[i + 1 : i + 6])), i)
        for i in range(5, count - 5)
    ]
    active = [r for r in rows if r["signals"] > 0]
    stats = {
        "id": ident,
        "frames": count,
        "sha256": receipt,
        "stream": stream,
        "verifiedCentres": int(sum(r["signals"] for r in rows)),
        "weakest": min(r["minimum"] for r in active),
        "darkestPeak": min(r["peak"] for r in rows),
        "white": max(r["white"] for r in rows),
        "overlap": cam["overlap"],
        "duplicates": changes[1:].count(0.0),
        "maxMotion": max(changes),
        "largestStep": max(relative),
        "biggestDrift": max((abs(r["drift"]), int(r["frame"])) for r in rows),
        "medianMotion": statistics.median(changes[1:]),
        "activeAtBothEnds": [changes[1], changes[-1]],
        "duration": count / 60,
    }
    if (
        stats["duplicates"]
        or stats["verifiedCentres"] < count
        or stats["weakest"] < 80
        or stats["darkestPeak"] < 130
    ):
        raise ValueError(stats)
    publish(proof.with_suffix(".json"), stats)
    log(
        "Checked",
        file,
        stats["frames"],
        stats["weakest"],
        stats["white"],
        stats["largestStep"],
        stats["biggestDrift"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    os.chdir(ROOT)
    for file in args.files:
        check(file)
