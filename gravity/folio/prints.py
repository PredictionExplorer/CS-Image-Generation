"""Print the selected film moments and independent views, preserving the RGB16 originals."""

import json
import subprocess
from pathlib import Path

from screen import jsonfile, sha

FORMATS = {
    "wall": (6912, 4468, "rgb48be"),
    "print": (3456, 2234, "rgb48be"),
    "src": (3456, 2234, "argb"),
    "thumb": (1728, 1117, "yuv420p"),
}
ENVELOPE = 6912 * 4468 * 8
FFMPEG = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-y", "-threads", "3"]
# Resolve the smaller edition in linear light. The browser copy uses the
# sRGB transfer function. The two profiled PNGs retain the renderer's gamma 2.2.
REDUCE = (
    "format=gbrp16le,zscale=matrixin=gbr:matrix=gbr:primariesin=709:primaries=7"
    "09:transferin=bt470m:transfer=linear:rangein=full:range=full,format=gbrpf3"
    "2le,zscale=w=3456:h=2234:filter=spline36:transferin=linear:transfer=bt470m"
    ":rangein=full:range=full:dither=ordered,format=gbrp16le,format=rgb48be"
)
SRGB = (
    "format=gbrp16le,zscale=matrixin=gbr:matrix=gbr:primariesin=709:primaries=7"
    "09:transferin=bt470m:transfer=iec61966-2-1:rangein=full:range=full:dither="
    "ordered,format=gbrp,format=rgb24"
)
PNG = [
    "-frames:v",
    "1",
    "-pix_fmt",
    "rgb48be",
    "-compression_level",
    "6",
    "-color_trc",
    "4",
    "-color_primaries",
    "bt709",
    "-colorspace",
    "rgb",
    "-color_range",
    "pc",
]


def check_hash(file, pix_fmt):
    text = subprocess.check_output(
        [
            *FFMPEG,
            "-i",
            file,
            "-filter_threads",
            "3",
            "-frames:v",
            "1",
            "-pix_fmt",
            pix_fmt,
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    )
    return text.strip().split("=")[1].lower()


def save_images(files, raw, stream):
    def execute(args):
        subprocess.run([*FFMPEG, *args], check=True, stderr=stream, stdout=stream)

    graph = "[0:v]split[big][reduce];[big]format=rgb48be[wall];[reduce]" + REDUCE + "[print]"
    execute(
        [
            "-f",
            "rawvideo",
            "-s",
            "6912x4468",
            "-pix_fmt",
            "rgba64le",
            "-i",
            raw,
            "-filter_complex_threads",
            "6",
            "-filter_complex",
            graph,
            "-map",
            "[wall]",
            *PNG,
            files["wall"],
            "-map",
            "[print]",
            *PNG,
            files["print"],
        ]
    )
    srgb = files["src"].with_suffix(".rgb")
    execute(
        [
            "-i",
            files["print"],
            "-filter_threads",
            "3",
            "-vf",
            SRGB,
            "-pix_fmt",
            "rgb24",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            srgb,
        ]
    )
    if srgb.stat().st_size != 3456 * 2234 * 3:
        raise ValueError("Missing screen pixels")
    execute(
        [
            "-s",
            "3456x2234",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-i",
            srgb,
            "-filter_complex_threads",
            "3",
            "-filter_complex",
            "[0:v]split[screen][t];[t]scale=1728:1117:flags=lanczos,format=yuv420p[small]",
            "-map",
            "[screen]",
            "-c:v",
            "libwebp",
            "-quality",
            "98",
            "-lossless",
            "1",
            "-compression_level",
            "4",
            "-frames:v",
            "1",
            files["src"],
            "-map",
            "[small]",
            "-c:v",
            "libwebp",
            "-quality",
            "94",
            "-frames:v",
            "1",
            files["thumb"],
        ]
    )
    subprocess.run(
        ["node", "atelier/profile.mjs", files["wall"], files["print"]],
        stdout=stream,
        stderr=stream,
        check=True,
    )
    big_digest = check_hash(files["wall"], "rgba64le")
    web_digest = check_hash(files["src"], "rgb24")
    if sha(raw) != big_digest or sha(srgb) != web_digest:
        raise ValueError("RGB round trip failed")
    srgb.unlink()
    raw.unlink()
    return {"rgba16": big_digest, "rgb8": web_digest}


def inspect(file, role):
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=pix_fmt,width,height,color_transfer,color_primaries",
                "-of",
                "json",
                file,
            ]
        )
    )
    (s,) = data["streams"]
    w, h, pix = FORMATS[role]
    if s["width"] != w or s["height"] != h or s["pix_fmt"] != pix:
        raise ValueError(f"Print format {file} {s}")
    return {"name": file.name, **s, "sha256": sha(file), "bytes": file.stat().st_size}


def verify(folder, recipe):
    info = jsonfile(folder / "print.json")
    if not all(info[k] == v for k, v in recipe.items()):
        raise ValueError(f"Obsolete edition {folder}")
    if set(info["files"]) != set(FORMATS):
        raise ValueError("Missing print format")
    for item in info["files"].values():
        if Path(item["name"]).name != item["name"] or sha(folder / item["name"]) != item["sha256"]:
            raise ValueError(f"Changed print {folder}")
