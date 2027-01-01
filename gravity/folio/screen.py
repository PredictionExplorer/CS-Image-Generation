"""Full-length 60 fps working copies. All source frames use the selected camera."""

import hashlib
import json
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("output/work/folio")


def log(*values):
    print(
        " ".join([time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *map(str, values)]),
        flush=True,
    )


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def jsonfile(path):
    return json.loads(Path(path).read_text())


def publish(path, payload):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def environment(row):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GRAVITY_")}
    env.update(
        GRAVITY_SURFACE="triangle",
        GRAVITY_LOOK="Folio",
        GRAVITY_FINISH="Passage",
        GRAVITY_16BIT="1",
        GRAVITY_TAKE=str(row["take"]),
    )
    if row.get("brush"):
        env["GRAVITY_INK"] = row["brush"]
    if row.get("pressure"):
        env["GRAVITY_PRESSURE"] = row["pressure"]
    if row.get("framing"):
        env["GRAVITY_FRAMING"] = row["framing"]
    return env


def pipe(command, encoder, env, logfile):
    with (
        logfile.open("w") as log,
        subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, env=env) as source,
    ):
        try:
            subprocess.run(encoder, stdin=source.stdout, check=True, stderr=log)
        finally:
            source.stdout.close()
        if source.wait():
            raise RuntimeError("Source failed: " + str(logfile))


@contextmanager
def assets(row, folder):
    if shutil.disk_usage(ROOT).free < 6 * 1024**3:
        raise OSError("Insufficient staging space")
    subprocess.run(["python3", "server/check-cache.py", str(row["id"]), "Folio"], check=True)
    yield
