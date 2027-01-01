#!/usr/bin/env bash
# Stage a CI-released source tree or activate an already verified release.
# The Rust deployment remains independent. No timers are created here.
set -euo pipefail
umask 027
base="$HOME/.local/share/cosmicsig-gravity"
repo="$HOME/Dev/CS-Image-Generation"
units="$HOME/.config/systemd/user"
cd "$repo"
revision=$(python3 ops/deploy/cosmicsig_deploy.py status --json | python3 -c '
import sys,json
s=json.load(sys.stdin)
if s["paused"] or s["switch_in_progress"] or s["branch"]!="main" or s["deployed"]["sha"]!=s["head"] or not s["binary"]["matches_deployed"]:
    raise SystemExit("Wait for the checked release to finish on the generator host")
print(s["head"])')
release="$base/releases/$revision"
export PATH="$base/toolchain/bin:$base/toolchain/deb/usr/bin:/usr/local/bin:/usr/bin:/bin"
isolated() {
    systemd-run --user --quiet --wait --pipe --collect --same-dir \
        --setenv="PATH=$PATH" -p PrivateDevices=yes -p NoNewPrivileges=yes \
        -p "EnvironmentFile=$repo/.env" "$@"
}
case "${1:-}" in
    stage)
        test -d "$base/toolchain"
        install -d -m0700 "$base/releases"
        if [[ ! -e "$release" ]]; then
            pending=$(mktemp -d "$base/releases/.build-XXXXXXXX")
            git archive "$revision:gravity" | tar -x -C "$pending"
            ln -s "$base/toolchain" "$pending/.tools"
            cd "$pending"
            sha256sum -c replay.sha256
            isolated make -j6 check
            mv -T "$pending" "$release"
        fi
        printf '%s\n' "$release"
        ;;
    activate)
        [[ -d "$release" ]]
        for lane in prints films; do
            state=$(systemctl --user show -p ActiveState --value "cosmicsig-gravity@$lane.service")
            case "$state" in
                active|activating|deactivating)
                    echo "A previous Gravity run is still active" >&2
                    exit 1
                    ;;
            esac
        done
        cd "$release"
        for lane in prints films; do
            isolated python3 -B folio/worker.py "$lane" --inspect
        done
        systemd-analyze --user verify ops/cosmicsig-gravity@.service
        install -d "$units/cosmicsig-sync.service.d"
        install -m0644 ops/cosmicsig-gravity@.service "$units/"
        install -m0644 ops/10-cpu-only.conf "$units/cosmicsig-sync.service.d/"
        ln -s "$release" "$base/current.$$"
        mv -Tf "$base/current.$$" "$base/current"
        systemctl --user daemon-reload
        systemctl --user enable cosmicsig-gravity@{prints,films}.service
        systemctl --user start --no-block cosmicsig-gravity@{prints,films}.service
        ;;
    *)
        echo 'Usage: release.sh stage | activate' >&2
        exit 2
        ;;
esac
