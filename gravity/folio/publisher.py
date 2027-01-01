"""Make a strictly additive third expression available to the public sites.

The seed owner and production SSH destination come from the original
generator. The art file server receives bytes and validates hashes. All
photography, scaling, video and review run on the CPU of the render host.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import film
import photograph_audit
import photography
import receiver
from screen import ROOT, WORK, jsonfile, log, publish, sha

PUBLIC_ARCHIVE = WORK / "deliveries"
SOURCE = Path("output/observatory") / film.EDITION
KINDS = {"web_preview": "thumb", "source_master": "print", "web_full": "src", "wall": "wall"}
VIDEOROLES = {"gravity_web": "web", "gravity_hq": "master", "gravity_mobile_web": "mobile"}
RECEIVER = Path(__file__).with_name("receiver.py")
FLAGS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=15",
    "-o",
    "ServerAliveInterval=20",
    "-o",
    "ServerAliveCountMax=5",
    "-o",
    "StrictHostKeyChecking=yes",
]


class Publisher:
    def __init__(self):
        self.user = os.environ["COSMICSIG_SSH_USER"]
        self.host = os.environ["COSMICSIG_SSH_HOST"]
        self.path = os.environ["COSMICSIG_REMOTE_DIR"].rstrip("/")
        if (
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.host)
            or not re.fullmatch(r"[a-z_][a-z0-9_-]*", self.user)
            or not self.path.startswith("/")
            or not self.path.endswith("/new/cosmicsignature")
            or not re.fullmatch(r"(/[a-zA-Z0-9_.-]+)+", self.path)
            or ".." in Path(self.path).parts
        ):
            raise ValueError("Check the media destination")

    def remote(self, action, **params):
        doc = dict(action=action, root=self.path, **params)
        process = subprocess.run(
            [
                "ssh",
                *FLAGS,
                "-l",
                self.user,
                self.host,
                "python3 -I -c " + shlex.quote(RECEIVER.read_text()),
            ],
            input=json.dumps(doc, allow_nan=False),
            timeout=300,
            text=True,
            capture_output=True,
        )
        if process.returncode != 0:
            # A failed subprocess must never log the full command or a secret.
            raise RuntimeError(
                f"Package {action} failed ({process.returncode}) " + process.stderr[-340:]
            )
        return json.loads(process.stdout)

    def deliver(self, folder, packet, commit):
        receiver.validate(packet)
        plan = self.remote("plan", packet=packet)
        before = folder / "previous.json"
        if not before.exists():
            publish(before, plan["baseline"])
        mode = packet["gravity"]
        needed = plan["transfer"]
        files = {entry["path"]: entry for entry in packet["assets"]}
        if len(set(needed)) != len(needed) or not set(needed) <= set(files):
            raise ValueError("Unexpected asset request")
        amount = sum(files[k]["bytes"] for k in needed)
        delivery = folder / "packet.json"
        publish(delivery, packet)
        log("Plan", mode["token_id"], len(needed), amount, "bytes")
        if not commit:
            return
        if needed:
            path = self.path + "/" + mode["seed"] + "/" + receiver.STAGE + "/"
            target = self.user + "@" + self.host + ":" + path
            transfer = subprocess.run(
                [
                    "rsync",
                    "--recursive",
                    "--checksum",
                    "--protect-args",
                    "--partial-dir=.rsync-partial",
                    "--files-from=-",
                    "--timeout=300",
                    "-e",
                    shlex.join(["ssh", *FLAGS]),
                    str(folder / "media") + "/",
                    target,
                ],
                input="\n".join(needed) + "\n",
                text=True,
                timeout=max(1800, amount // 500000),
                check=False,
            )
            if transfer.returncode:
                raise RuntimeError("Media transfer incomplete")
        status = self.remote("publish", packet=packet)
        if status["published"] != len(files):
            raise ValueError("Publication count differs")
        publish(folder / "published.json", dict(status=status, packet=sha(delivery)))
        log("Published", mode["token_id"], status["published"], "files")


def entry(file, role, desc, kind, duration=None):
    relative, w, h = desc
    item = dict(
        role=role,
        path=relative,
        format=file.suffix[1:],
        kind=kind,
        width=w,
        height=h,
        bytes=file.stat().st_size,
        sha256=sha(file),
    )
    if kind == "video":
        item.update(
            duration_seconds=duration,
            fps=film.RATE,
            codec="hevc" if role == "gravity_hq" else "h264",
            pixel_format="yuv420p10le" if role == "gravity_hq" else "yuv420p",
        )
    else:
        item["pixel_format"] = "rgb48" if file.suffix == ".png" else "rgb24"
    return item


def expose_card(src, dest):
    if dest.is_file():
        return
    part = dest.with_suffix(".part.webp")
    subprocess.run(
        [
            *film.FFMPEG,
            "-i",
            src,
            "-filter_threads",
            "3",
            "-vf",
            "scale=864:559:flags=lanczos",
            "-c:v",
            "libwebp",
            "-quality",
            "88",
            "-compression_level",
            "5",
            "-frames:v",
            "1",
            part,
        ],
        check=True,
    )
    stream = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "json", part]
        )
    )["streams"]
    if stream != [{"width": 864, "height": 559}]:
        raise ValueError("Card dimensions")
    part.replace(dest)


def link(source, dest, digest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        os.link(source, dest)
    if dest.is_symlink() or sha(dest) != digest:
        raise ValueError(f"File differs from its receipt {dest.name}")


def packet(n, folder, *, with_motion):
    stills = SOURCE / "prints" / f"{n:03}"
    pose = photography.verify(stills)
    audit = photograph_audit.audit(film.EDITION, n)
    record = photography.recording(n)
    registration = jsonfile(stills / "contacts.json")
    if (
        pose["id"] != n
        or pose["material"] != film.MATERIAL
        or pose["recording"] != record["sha256"]
        or pose["cover"] != audit["cover"]
        or registration["id"] != n
        or registration["contactChecks"] != 18
        or not 0 <= registration["maxContactErrorPx"] < 0.01
        or sha(stills / "selection.json")
        != sha(photography.directory(film.EDITION) / f"{n:03}/selection.json")
    ):
        raise ValueError("Camera record differs from the print")
    cover = pose["cover"].lower()
    registry = receiver.paths(cover, with_motion)
    files = []
    meta = dict(
        version=1,
        algorithm=receiver.EDITION,
        token_id=n,
        seed=record["seed"],
        cover=cover,
        views=[],
        traits_sha256=record["traitsSha256"],
        renderer="cpu",
        recording_sha256=record["sha256"],
        tested=audit["tested"],
        proofs=audit["candidates"],
    )
    for name in receiver.VIEWS:
        view = name.capitalize()
        root = stills / view
        negative = pose["selection"][view]
        lens = negative["parameters"]
        summary = {"name": name, **{k: lens[k] for k in ("step", "yaw", "elevation", "roll")}}
        if name == "syzygy":
            summary["coverage"] = negative["pairCover"]
        if name == "eclipse":
            summary["coverage"] = [negative["cover"]]
        meta["views"].append(summary)
        prefix = "gravity" if name == cover else "gravity_" + name
        stored = jsonfile(root / "print.json")
        if (
            stored["id"] != n
            or stored["role"] != view
            or stored["selected"] != negative
            or stored["spatial"] != 2
            or stored["recording"] != record["sha256"]
            or stored["material"] != pose["material"]
            or stored["selection"] != sha(stills / "selection.json")
        ):
            raise ValueError("Different print")
        for suffix, key in KINDS.items():
            role = prefix + "_" + suffix
            path = folder / "media" / registry[role][0]
            asset = stored["files"][key]
            if (asset["width"], asset["height"]) != registry[role][1:] or Path(
                asset["name"]
            ).name != asset["name"]:
                raise ValueError("Print dimensions or path mismatch")
            link(root / asset["name"], path, asset["sha256"])
            files.append(entry(path, role, registry[role], "image"))
        role = prefix + "_web_card"
        path = folder / "media" / registry[role][0]
        expose_card(root / stored["files"]["src"]["name"], path)
        files.append(entry(path, role, registry[role], "image"))
    if with_motion:
        source = film.DESTINATION / f"{n:03}"
        data = film.verify(source, n)
        if data["recording"] != record["sha256"] or data["seed"] != record["seed"]:
            raise ValueError("Different film")
        m = data["geometry"]
        meta["film"] = dict(
            frames=m["frames"],
            fps=60,
            apex_frame=round(60 * m["apex"]),
            overlap_frames=m["alignment"]["longest"],
            same_view=data["match"],
        )
        for role, stream in VIDEOROLES.items():
            path = folder / "media" / registry[role][0]
            link(source / (stream + ".mp4"), path, data["streams"][stream]["sha256"])
            files.append(entry(path, role, registry[role], "video", m["frames"] // 60))
    payload = {"gravity": meta, "assets": files}
    receiver.validate(payload)
    return payload


def deliver(n, host, commit):
    folder = PUBLIC_ARCHIVE / f"{n:03}"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        has_film = (film.DESTINATION / f"{n:03}" / "film.json").is_file()
        host.deliver(folder, packet(n, folder, with_motion=has_film), commit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", type=int, nargs="+")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    client = Publisher()
    for ident in photography.catalogue(args.ids):
        deliver(ident, client, args.publish)
