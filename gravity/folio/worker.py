"""Add Gravity to the generator's published seed packages, without delaying Light or Ink.

The existing sync service starts two independent oneshot workers. A
worker first checks the live inventory. A seed becomes eligible only
after its generator has published the recording and its manifest. The
stills can be exhibited before a movie has completed.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import film
import publisher
from screen import ROOT, WORK, jsonfile, log, publish, sha

STATE = WORK / "queue"
RECORDS = Path("output/work/records")
BACKOFF = (1800, 7200, 21600, 86400)
MAX_INDEX = 32 << 20


def tokens(payload):
    if not isinstance(payload, dict) or str(payload.get("status")) != "1":
        raise ValueError("Invalid token list")
    rows = payload.get("CosmicSignatureTokenList")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty token list")
    ids = {}
    seen = set()
    for row in rows:
        n = row.get("TokenId")
        value = row.get("Seed")
        if type(n) is not int or not 0 <= n < 100000000 or not isinstance(value, str):
            raise ValueError("Malformed token")
        key = value.lower().removeprefix("0x")
        if not re.fullmatch(r"[0-9a-f]{1,64}", key):
            raise ValueError(f"Invalid seed for {n}")
        seed = "0x" + key.zfill(64)
        if n in ids or seed in seen:
            raise ValueError("Ambiguous identity")
        ids[n] = seed
        seen.add(seed)
    return dict(sorted(ids.items()))


def catalogue():
    base = os.environ["COSMICSIG_API_URL"].rstrip("/")
    url = urlsplit(base)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError("Invalid API origin")
    req = Request(
        base + "/api/cosmicgame/cst/list/all/0/999999", headers={"Accept": "application/json"}
    )
    with urlopen(req, timeout=30) as result:
        data = result.read(MAX_INDEX + 1)
    if len(data) > MAX_INDEX:
        raise ValueError("Unbounded token list")
    return tokens(json.loads(data))


def inventory(client, ids):
    rows = client.remote("inventory", seeds=list(ids.values()))
    if rows.keys() != set(ids.values()):
        raise ValueError("Incomplete publication inventory")
    for n, seed in ids.items():
        if rows[seed].get("id", n) != n:
            rows[seed] = {"state": "invalid"}
    return rows


@contextmanager
def exclusive(name, *, wait=False):
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / (name + ".lock")).open("a") as handle:
        flags = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(handle, flags)
        yield


def update_index(n):
    path = WORK / "records/index.json"
    with exclusive("index", wait=True):
        known = set(jsonfile(path)["ids"]) if path.is_file() else set()
        if n not in known:
            path.parent.mkdir(exist_ok=True, parents=True)
            publish(path, {"ids": sorted(known | {n})})


def run(*parts):
    subprocess.run([str(v) for v in parts], check=True)


def prepare(n, seed, expected, client):
    if shutil.disk_usage(ROOT).free < 20 * 1024**3:
        raise OSError("Low staging capacity")
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("Missing record digest")
    RECORDS.mkdir(parents=True, exist_ok=True)
    record = RECORDS / f"{n}.json"
    if not record.is_file():
        data = client.remote("record", seed=seed)["record"].encode()
        if hashlib.sha256(data).hexdigest() != expected or json.loads(data)["seed"].lower() != seed:
            raise ValueError("Mismatched source")
        partial = record.with_suffix(".incoming")
        partial.write_bytes(data)
        partial.replace(record)
    if sha(record) != expected or jsonfile(record)["seed"].lower() != seed:
        raise ValueError("A different record already occupies this number")
    update_index(n)
    head = Path(f"output/work/{n}.json")
    raw = head.with_suffix(".f32")
    if not head.is_file() or not raw.is_file() or sha(raw) != jsonfile(head)["sha256"]:
        run("node", "orbit.mjs", n, seed)
    obj = jsonfile(head)
    if obj["seed"] != seed or obj["traitsSha256"] != expected:
        raise ValueError("Wrong replay")
    run("node", "atelier/particles.mjs", n)
    run(sys.executable, "server/check-cache.py", n, "Folio")


def plates(n):
    def execute(file, *args):
        run(sys.executable, "-u", "folio/" + file + ".py", film.EDITION, n, *args)

    execute("photography", "--material", film.MATERIAL)
    execute("photograph_audit")
    execute("conjunction", "--photos", film.EDITION, "--jobs", 12)
    execute("observatory_prints", "--spatial", 2, "--jobs", 4)
    execute("observatory_prints", "--spatial", 2, "--check")


def queue(kind, ids, rows, attempts, now):
    # Retry a broken work behind healthy ones. An inaccessible service or a
    # single pathological orbit cannot keep the rest of the gallery empty.
    wanted = "stills" if kind == "films" else "absent"

    def failures(n):
        return attempts.get(ids[n], {})

    eligible = [
        n
        for n, seed in ids.items()
        if rows[seed]["state"] == wanted and failures(n).get("retry", 0) <= now
    ]
    return sorted(eligible, key=lambda n: (failures(n).get("count", 0), n))


def check_host():
    """Refuse work before contacting the catalogue on an unsafe or unverified host."""
    if any(Path(p).exists() for p in ("/dev/dri", "/dev/nvidia0", "/dev/nvidiactl", "/dev/kfd")):
        raise RuntimeError("The worker requires a private device namespace")
    run("sha256sum", "--check", "replay.sha256")
    run("output/work/server/probe")


def process(args):
    check_host()
    client = publisher.Publisher()
    ids = catalogue()
    rows = inventory(client, ids)
    totals = Counter(row["state"] for row in rows.values())
    broken = [n for n, seed in ids.items() if rows[seed]["state"] == "invalid"]
    if broken:
        log("Requires attention", broken)
    ledger = STATE / (args.kind + ".json")
    attempts = jsonfile(ledger) if ledger.is_file() else {}
    selected = queue(args.kind, ids, rows, attempts, time.time())
    log(
        args.kind,
        len(ids),
        "recordings",
        dict(totals),
        "ready",
        len(selected),
        "next",
        selected[:5],
    )
    if args.inspect:
        return int(bool(broken))
    if args.kind == "prints":
        client.remote("index")
    errors = 0
    for n in selected[: args.limit]:
        seed = ids[n]
        try:
            with exclusive(str(n)):
                log("Beginning", args.kind, n)
                prepare(n, seed, rows[seed]["hash"], client)
                if (
                    args.kind == "prints"
                    or not (publisher.SOURCE / "prints" / f"{n:03}/selection.json").exists()
                ):
                    plates(n)
                if args.kind == "films":
                    film.render(n, args.jobs)
                publisher.deliver(n, client, True)
                status = inventory(client, {n: seed})[seed]["state"]
                if status != "complete" and not (args.kind == "prints" and status == "stills"):
                    raise RuntimeError("Returned manifest failed verification")
                attempts.pop(seed, None)
                log("Verified live", n, status)
        except Exception as exc:
            errors += 1
            count = attempts.get(seed, {}).get("count", 0) + 1
            delay = BACKOFF[min(count - 1, len(BACKOFF) - 1)]
            attempts[seed] = dict(
                id=n, count=count, retry=int(time.time()) + delay, reason=type(exc).__name__
            )
            traceback.print_exc()
            log("Deferred", n, "after attempt", count, "for", delay, "seconds")
        publish(ledger, attempts)
    return int(bool(broken or errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("prints", "films"))
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--limit", type=int, choices=range(1, 13), default=1)
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Read current eligibility without rendering or publication",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.inspect:
        return process(args)
    with exclusive(args.kind):
        return process(args)


if __name__ == "__main__":
    sys.exit(main())
