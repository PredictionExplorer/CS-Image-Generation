"""Small standard-library receiver, executed over SSH by the Gravity publisher.

Only fixed Gravity filenames are writable. An interrupted upload leaves
assets.json unchanged. Installation is additive and old manifest entries
are never used as a list of paths to modify.
"""

import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

EDITION = "gravity-v1"
STAGE = ".gravity-v1-incoming"
SEED = re.compile(r"0x[0-9a-f]{64}")
VIEWS = ("syzygy", "eclipse", "slingshot", "horizon", "orbit", "inscription")
IMAGES = {
    "web_full": ("images/web", "_full.webp", 3456, 2234),
    "web_preview": ("images/web", "_preview.webp", 1728, 1117),
    "web_card": ("images/web", "_card.webp", 864, 559),
    "source_master": ("images/source", ".png", 3456, 2234),
    "wall": ("images/source", "_wall.png", 6912, 4468),
}
FILMS = {
    "gravity_web": ("videos/web/gravity.mp4", 3456, 2234),
    "gravity_mobile_web": ("videos/web/gravity_mobile.mp4", 1296, 838),
    "gravity_hq": ("videos/hq/gravity.mp4", 3456, 2234),
}


def paths(cover, film=False):
    if cover not in VIEWS:
        raise ValueError("Invalid cover")
    media = {}
    for name in VIEWS:
        prefix = "gravity" if name == cover else "gravity_" + name
        for suffix, (directory, ext, w, h) in IMAGES.items():
            media[prefix + "_" + suffix] = (f"{directory}/{prefix}{ext}", w, h)
    if film:
        media.update(FILMS)
    return media


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def bytes_ok(path, entry, *, verify=True):
    return (
        not path.is_symlink()
        and path.is_file()
        and path.stat().st_size == entry["bytes"]
        and (not verify or digest(path) == entry["sha256"])
    )


def validate_camera(views):
    if [v["name"] for v in views] != list(VIEWS):
        raise ValueError("Missing angles")
    steps = set()
    for view in views:
        step = view["step"]
        if type(step) is not int or not 0 <= step < 1000000 or step in steps:
            raise ValueError("Repeated or unrecorded sample")
        steps.add(step)
        for name, low, high in (("yaw", -360, 360), ("roll", -360, 360), ("elevation", 0, 90)):
            angle = view.get(name)
            if type(angle) not in (int, float) or not low <= angle <= high:
                raise ValueError("Invalid camera angle")
        count = {"syzygy": 2, "eclipse": 1}.get(view["name"], 0)
        coverage = view.get("coverage", [])
        if (
            not isinstance(coverage, list)
            or len(coverage) != count
            or not all(type(x) in (int, float) and 0 < x < 1 for x in coverage)
        ):
            raise ValueError("Bad eclipse measurements")


def validate(packet):
    meta = packet["gravity"]
    if not SEED.fullmatch(meta["seed"]) or meta["algorithm"] != EDITION or meta["version"] != 1:
        raise ValueError("Unrecognized edition")
    if meta.get("renderer") != "cpu" or not all(
        re.fullmatch("[a-f0-9]{64}", meta.get(field, ""))
        for field in ("traits_sha256", "recording_sha256")
    ):
        raise ValueError("Unverified renderer or recording")
    if type(meta["token_id"]) is not int or not 0 <= meta["token_id"] < 100000000:
        raise ValueError("Unknown identity")
    validate_camera(meta["views"])
    film = meta.get("film")
    if "film" in meta and (
        not isinstance(film, dict)
        or film.get("fps") != 60
        or type(film.get("frames")) is not int
        or not 2880 <= film["frames"] <= 3780
        or film["frames"] % 60
        or type(film.get("apex_frame")) is not int
        or not 0 <= film["apex_frame"] < film["frames"]
        or type(film.get("same_view")) is not bool
    ):
        raise ValueError("Bad film clock")
    expected = paths(meta["cover"], film is not None)
    entries = packet["assets"]
    if len(entries) != len(expected) or {p["role"] for p in entries} != expected.keys():
        raise ValueError("Missing or repeated Gravity files")
    for entry in entries:
        role = entry["role"]
        path, width, height = expected[role]
        kind = "video" if role in FILMS else "image"
        if (
            entry["path"] != path
            or entry["kind"] != kind
            or entry["format"] != path.split(".")[-1]
            or (entry["width"], entry["height"]) != (width, height)
            or type(entry["bytes"]) is not int
            or not 0 < entry["bytes"] < 8 * 1024**3
            or not re.fullmatch("[a-f0-9]{64}", entry["sha256"])
        ):
            raise ValueError("Invalid asset description")
        if kind == "video":
            codec, pixels = ("hevc", "yuv420p10le") if role == "gravity_hq" else ("h264", "yuv420p")
            if (
                entry.get("duration_seconds") != film["frames"] // 60
                or entry.get("fps") != film["fps"]
                or entry.get("codec") != codec
                or entry.get("pixel_format") != pixels
            ):
                raise ValueError("Film description mismatch")


def location(root, seed):
    if not SEED.fullmatch(seed):
        raise ValueError("Invalid seed")
    path = root / seed
    if path.resolve() != path or not path.is_dir():
        raise ValueError("Expected an existing package")
    return path


@contextmanager
def lock(base):
    # The Rust sync process uses this same lock for metadata swaps.
    path = base / ".ember.lock"
    if path.is_symlink():
        raise ValueError("Invalid package lock")
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def live_file(base, name):
    file = base / name
    if file.resolve() != file:
        raise ValueError("Refusing a symbolic link inside a package")
    return file


def read_json(path):
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Oversized manifest")
    return json.loads(path.read_bytes())


def write_json(path, doc):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as dest:
        temp = Path(dest.name)
        try:
            json.dump(doc, dest, ensure_ascii=False, allow_nan=False, indent=2)
            dest.write("\n")
            dest.flush()
            os.fchmod(dest.fileno(), 0o644)
            os.fsync(dest.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def modified_manifest(original, packet):
    validate(packet)
    if original.get("schema_version") != 2 or not isinstance(original["assets"], list):
        raise ValueError("Unsupported asset package")
    meta = packet["gravity"]
    old = original.get("gravity")
    entries = original["assets"]
    if not all(isinstance(e, dict) and isinstance(e.get("role"), str) for e in entries):
        raise ValueError("Invalid existing entries")
    if old:
        if (
            old["algorithm"] != EDITION
            or old["seed"] != meta["seed"]
            or old["cover"] != meta["cover"]
            or old["token_id"] != meta["token_id"]
        ):
            raise ValueError("Different edition or identity")
        if old.get("film") and not meta.get("film"):
            raise ValueError("Cannot remove an existing film")
    previous = {row["role"]: row for row in entries if row["role"].startswith("gravity_")}
    current = {row["role"]: row for row in packet["assets"]}
    if any(current.get(role) != item for role, item in previous.items()):
        raise ValueError("Conflicting Gravity entry")
    preserved = [row for row in entries if row["role"] not in previous]
    if not {"source_master", "web_full", "main_web"}.issubset({row["role"] for row in preserved}):
        raise ValueError("Original package is not ready")
    if {e.get("path") for e in preserved} & {e["path"] for e in packet["assets"]}:
        raise ValueError("Role collision")
    return {**original, "assets": [*preserved, *packet["assets"]], "gravity": meta}


def review(base, packet):
    meta = packet["gravity"]
    source = live_file(base, "metadata/nft_traits.json")
    if digest(source) != meta["traits_sha256"] or read_json(source)["seed"].lower() != meta["seed"]:
        raise ValueError("Published source no longer matches the recording")
    manifest = live_file(base, "metadata/assets.json")
    original = read_json(manifest)
    merged = modified_manifest(original, packet)
    return original, merged


def install(base, packet, commit):
    stage = live_file(base, STAGE)
    stage.mkdir(mode=0o700, exist_ok=True)
    with lock(base):
        original, merged = review(base, packet)
        missing = []
        for item in packet["assets"]:
            target = live_file(base, item["path"])
            if not target.exists():
                missing.append(item)
            elif not bytes_ok(target, item, verify=commit):
                raise ValueError("A different file occupies a Gravity slot")
        if not commit:
            return {"transfer": [row["path"] for row in missing], "baseline": original}
        # Verify the entire transfer before linking even one file. Existing
        # content is immutable. Every operation following verification is
        # idempotent, including recovery after a lost SSH session.
        for row in missing:
            if not bytes_ok(live_file(stage, row["path"]), row):
                raise ValueError("Incomplete transfer")
        for row in missing:
            src = live_file(stage, row["path"])
            dest = live_file(base, row["path"])
            dest.parent.mkdir(exist_ok=True, parents=True)
            src.chmod(0o644)
            os.link(src, dest)
        # A process can stop just after link(2). Include earlier attempts in
        # cleanup, removing only a second name for an already verified file.
        for row in packet["assets"]:
            staged = live_file(stage, row["path"])
            if staged.is_file() and staged.samefile(live_file(base, row["path"])):
                staged.unlink()
        certificate = live_file(base, "metadata/gravity.json")
        if not certificate.exists() or read_json(certificate) != packet:
            write_json(certificate, packet)
        if original != merged:
            write_json(base / "metadata/assets.json", merged)
        if read_json(base / "metadata/assets.json") != merged:
            raise ValueError("Manifest verification failed")
        return {"published": len(packet["assets"]), "changed": original != merged}


def certifies_manifest(packet, certificate):
    """The manifest is the commit point, even if a film upload stopped one write earlier."""
    if certificate == packet:
        return True
    if "film" in packet["gravity"] or "film" not in certificate["gravity"]:
        return False
    # A certificate can lead assets.json only by adding the complete set of film
    # descriptors to these precise photographs. Never expose new video paths from
    # the certificate or accept a change of recording, camera or image digest.
    validate(certificate)
    return (
        certificate["gravity"] == {**packet["gravity"], "film": certificate["gravity"]["film"]}
        and [row for row in certificate["assets"] if row["role"] not in FILMS] == packet["assets"]
    )


def inventory(base, seed):
    path = base / seed
    if not path.exists():
        return {"state": "waiting"}
    folder = location(base, seed)
    source = live_file(folder, "metadata/nft_traits.json")
    manifest = live_file(folder, "metadata/assets.json")
    if not source.is_file() or not manifest.is_file():
        return {"state": "waiting"}
    doc = read_json(manifest)
    stamp = digest(source)
    result = {"state": "absent", "hash": stamp}
    info = doc.get("gravity")
    if not info:
        return result
    assets = [a for a in doc["assets"] if a["role"].startswith("gravity_")]
    packet = {"gravity": info, "assets": assets}
    validate(packet)
    if info["seed"] != seed or info["traits_sha256"] != stamp:
        raise ValueError("Edition is for another recording")
    certificate = live_file(folder, "metadata/gravity.json")
    if (
        not certificate.exists()
        or not certifies_manifest(packet, read_json(certificate))
        or not all(bytes_ok(live_file(folder, a["path"]), a, verify=False) for a in assets)
    ):
        return result
    return {
        **result,
        "state": "complete" if info.get("film") else "stills",
        "id": info["token_id"],
        "cover": info["cover"],
        **({"seconds": info["film"]["frames"] / 60} if info.get("film") else {}),
    }


# Only these browser streams may advertise a play control. Transfer durations
# alone. Each reader constructs URLs from its own trusted media origin.
SCREENINGS = {
    "main_web": ("light", "videos/web/main.mp4"),
    "ember_web": ("short", "videos/web/ember.mp4"),
    "ember_medium_web": ("medium", "videos/web/ember_medium.mp4"),
    "ember_slow_web": ("slow", "videos/web/ember_slow.mp4"),
}


def available_films(base, manifest):
    """Summarize installed files without reading movie payloads on every index pass."""
    result = {}
    for role, (key, path) in SCREENINGS.items():
        matches = [item for item in manifest["assets"] if item["role"] == role]
        if len(matches) != 1:
            continue
        item = matches[0]
        seconds = item.get("duration_seconds")
        if not (
            item.get("path") == path
            and item.get("kind") == "video"
            and item.get("format") == "mp4"
            and item.get("codec") == "h264"
            and (item.get("width"), item.get("height")) == (3456, 2234)
            and type(seconds) in (float, int)
            and 0 < seconds <= 86_400
            and type(item.get("bytes")) is int
            and item["bytes"] > 0
            and re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", "")))
        ):
            continue
        try:
            if bytes_ok(live_file(base, path), item, verify=False):
                result[key] = seconds
        except (OSError, ValueError):
            continue
    return result


def refresh_index(root):
    """Publish only validated, installed views, ordered independently of arrival."""
    index = live_file(root, "gravity-index.json")
    lockfile = live_file(root, ".gravity-index.lock")
    with lockfile.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        works = []
        ink = []
        films = {}
        for path in root.glob("0x*/metadata/assets.json"):
            seed = path.parent.parent.name
            if not SEED.fullmatch(seed):
                continue
            try:
                base = location(root, seed)
                manifest = read_json(live_file(base, "metadata/assets.json"))
                available = available_films(base, manifest)
                if available:
                    films[seed] = available
                ink_files = {a["role"]: a["path"] for a in manifest["assets"]}
                if all(
                    ink_files.get(role) == name and live_file(base, name).stat().st_size > 0
                    for role, name in (
                        ("ember_web_preview", "images/web/ember_preview.webp"),
                        ("ember_web_full", "images/web/ember_full.webp"),
                    )
                ):
                    ink.append(seed)
                if "gravity" not in manifest:
                    continue
                state = inventory(root, seed)
            except (OSError, KeyError, ValueError, TypeError):
                continue
            if state["state"] not in ("stills", "complete"):
                continue
            if state["state"] == "complete":
                films.setdefault(seed, {})["gravity"] = state["seconds"]
            works.append(
                {
                    "id": state["id"],
                    "seed": seed,
                    "cover": state["cover"],
                    "film": state["state"] == "complete",
                }
            )
        works.sort(key=lambda w: w["id"])
        if len({w["id"] for w in works}) != len(works):
            raise ValueError("Conflicting exhibition numbers")
        doc = {
            "version": 1,
            "algorithm": EDITION,
            "works": works,
            "ink": sorted(ink),
            "films": dict(sorted(films.items())),
        }
        if index.exists():
            old = read_json(index)
            if old.get("algorithm") != EDITION:
                raise ValueError("Index occupied by another edition")
            if doc == old:
                return {"indexed": len(works)}
        write_json(index, doc)
        return {"indexed": len(works)}


def handle(request):
    root = Path(request["root"])
    if (
        not root.is_absolute()
        or root.resolve() != root
        or root.parts[-2:] != ("new", "cosmicsignature")
    ):
        raise ValueError("Unexpected asset root")
    if request["action"] == "index":
        return refresh_index(root)
    if request["action"] == "inventory":
        result = {}
        for seed in request["seeds"]:
            if not SEED.fullmatch(seed):
                raise ValueError("Invalid seed")
            try:
                result[seed] = inventory(root, seed)
            except (OSError, ValueError, KeyError, TypeError):
                result[seed] = {"state": "invalid"}
        return result
    if request["action"] == "record":
        base = location(root, request["seed"])
        data = live_file(base, "metadata/nft_traits.json").read_bytes()
        if len(data) > 262144:
            raise ValueError("Oversized record")
        return {"record": data.decode()}
    if request["action"] not in ("plan", "publish"):
        raise ValueError("Unknown action")
    payload = request["packet"]
    validate(payload)
    folder = location(root, payload["gravity"]["seed"])
    commit = request["action"] == "publish"
    result = install(folder, payload, commit)
    if commit:
        result.update(refresh_index(root))
    return result


if __name__ == "__main__":
    print(json.dumps(handle(json.load(sys.stdin)), allow_nan=False))
