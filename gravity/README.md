# Gravity

Gravity joins Light and Ink in the same seed directory. A separate CPU renderer uses the recording that Light and Ink have already published. It adds six photographs, a film and their receipts. The original renderer, traits and earlier media remain independent. The sites can exhibit the photographs before the film is ready.

## What is pictured

The three centres follow the recorded Newtonian motion. The frame moves with the triangle, preserving its three side lengths. Each point in a trail uses the frame at the time of that point. The mesh, the depth of each dip, the apparent radii, the atmospheric light and the composition of a star are artistic choices. The fine lines on the dark body map the paths of this recording. An eclipse is a projected overlap of illustrated discs. The compositor can keep a consistent layer order through an overlap to prevent an abrupt swap. The film moves forward along one interval of the orbit at a varying rate.

[The camera](folio/Photographer.cpp) measures close approaches, changes of direction and the projected motion. It searches for an eclipse, a double eclipse, a slingshot, a view along the horizon, a wider orbit and an inscription of the trails. [The light meter](folio/LightMeter.cpp) scores contrast, highlight area, separation and legibility on rendered proofs. [The selection](folio/photography.py) ranks the negatives, resolves ties deterministically and picks a cover. There is no inference or individual camera direction by token number. [The independent check](folio/photograph_audit.py) reverses the selection order, reconstructs three distances from each view and measures each eclipse again.

[The motion search](folio/conjunction.py) looks for an uninterrupted camera move through the double eclipse. It can use a different candidate if the still would give a poor move. The record includes the match flag. [The shutter](folio/Shutter.h) chooses 12 to 32 temporal samples for each frame. [The film worker](folio/film.py) can resume completed two-second sections without resetting the simulation clock. It checks the source and renderer, decodes each section, joins closed groups of pictures and [checks every presentation frame](folio/long_review.py) before release.

## Format

| File | Size | Encoding |
| --- | --- | --- |
| Wall | 6912 × 4468 | Profiled RGB16 PNG |
| Print | 3456 × 2234 | Profiled RGB16 PNG, reduced in linear light |
| Full | 3456 × 2234 | Lossless sRGB WebP |
| Preview | 1728 × 1117 | WebP |
| Card | 864 × 559 | WebP |
| Film master | 3456 × 2234 | 60 fps HEVC Main 10 |
| Browser film | 3456 × 2234 | 60 fps H.264 |
| Mobile film | 1296 × 838 | 60 fps H.264 with corrected pixel aspect |

The photographs are sampled at 13824 × 8936. The film is sampled at 6912 × 4468. The films run for 48 to 63 seconds without sound. All three preserve the same display ratio.

Each seed's existing `metadata/assets.json` advertises only verified files. `metadata/gravity.json` holds the Gravity subset with hashes and camera data. The cover uses the stem `gravity`. The other five use `gravity_<view>`. [The receiver](folio/receiver.py) defines all names. A collection lookup at `gravity-index.json` lists available covers, film readiness and seeds with verified Ink paths. Match the token number **and** seed before displaying a cover.

The gallery reads the same index once for the whole wall. Its optional `films` map records running times in seconds by seed. Keys are `light`, `short`, `medium`, `slow` and `gravity`. The middle three are Ink cuts. The publisher checks their installed paths and sizes on each refresh. Gravity enters the map only after its entire delivery passes inventory. Each visitor loads the selected film on demand. A missing entry leaves the photos available.

The publisher stages the media with resumable rsync. Under the existing package lock it verifies the live trait hash and every incoming byte count and SHA-256 digest before installing any media. A name already in use must have the same digest. The shared manifest is replaced atomically, last. If publishing stops after writing a film certificate, the catalogue continues to list the six previously committed pictures only when every photo and recording field still matches. The next run rechecks the installed bytes and finishes the manifest update. Original entries survive. A missing, malformed or changed identity requires investigation. Do not delete a published picture to clear a conflict.

## Reliability checks

Run `python3 -B -m unittest discover -s folio` from this directory with Python 3.11 or newer. These offline tests use temporary files and simulated transport, renderer and codec boundaries. They interrupt section encoding and publication, check cache reuse, refuse incomplete or misidentified media and follow a new recording through both queues. The parent repository's Python suite also exercises a late Ink upload over an existing Light and Gravity package.

The production checks use the real codecs. Each resumed section needs its CPU log, matching recipe and digest. Before publishing a film, verify that the master, browser and mobile versions have independent frame reviews for that recording. The index lists a film only after the installed files and the shared manifest agree.

## Host setup

The reference host uses Linux, Clang 18, Python 3.12, Node 24, GNU make, Little CMS, Mesa llvmpipe 25.2, OpenGL 4.5 and FFmpeg 6.1 with zscale, libwebp, libx264 and libx265. Use a systemd user manager supporting private device namespaces, rsync and an existing trusted SSH host key. All rendering and encoding run on the CPU. The renderer requires a private device namespace, selects only Mesa's software implementation and checks the actual renderer. Files with the `.metal` extension contain the shared mathematical source. The build translates its numeric subset to GLSL for execution by llvmpipe. No Apple toolchain or display is required.

Pin the two pure replay modules beside the tools. Neither the generator nor the websites fetch source at runtime. The paths below assume the existing [production checkout](../docs/deployment.md).

```bash
cd "$HOME/Dev/CS-Image-Generation"
base="$HOME/.local/share/cosmicsig-gravity"
install -d -m0700 "$base/toolchain/replay" "$base/toolchain/bin"
# Use Node 24 from the render host. A system installation on PATH also works.
# A private Clang installation can place its usr tree under toolchain/deb.
art="$HOME/Dev/cosmic-signature-art"
commit=f8011fa8c262fdc69a4bc3fd6f5b56caf47f7b52
for module in plane orbit; do
  git -C "$art" show "$commit:src/lib/physics/$module.ts" > "$base/toolchain/replay/$module.ts"
done
bash gravity/ops/release.sh stage
```

Staging requires the deployed main revision and its matching binary. It compiles and tests a separate immutable tree. The replay files must match [their digests](replay.sha256). Keep the previous release and its output until the new one has been checked. Reuse cached inputs only after checking the version and recording. A change of renderer or recipe requires a new edition and a deliberate publication plan. Rasterization or encoder differences between machines can change pixels, rankings or encoded bytes.

```bash
bash gravity/ops/release.sh activate
systemctl --user status cosmicsig-gravity@{prints,films}.service
journalctl --user -u cosmicsig-gravity@prints -u cosmicsig-gravity@films -n 40
```

The two services are wanted by the existing sync service. They need no additional timer. The drop-in also hides graphics devices from Light and Ink. A print run handles a missing package. A film run handles a stills-only package. Each lane holds its own lock, works in ascending token order, retries failed assignments with backoff and leaves unfinished transfers out of the manifest. There is a separate lock per token. The ordinary sync remains free to publish new work while films are being exposed. A newly published source is eligible at a subsequent sync.

For a read-only inspection of eligibility run the following for either lane.

```bash
cd "$HOME/.local/share/cosmicsig-gravity/current"
systemd-run --user --quiet --wait --pipe --collect --same-dir \
  -p PrivateDevices=yes -p NoNewPrivileges=yes \
  -p "EnvironmentFile=$HOME/Dev/CS-Image-Generation/.env" \
  /usr/bin/python3 -B folio/worker.py films --inspect
```

To reproduce the mesh regression on a release with recording #47 and its verified survey, run `make check-projection` in the same private device namespace. The test exposes the full shutter of frame 228, checks the output length and measures the surface at the fold. The mesh discards only fragments with invalid projected depth or reciprocal w. A non-finite colour still stops the exposure.

Create `$HOME/.local/share/cosmicsig-gravity/paused` to pause new Gravity work. Allow active jobs to finish. Remove that marker to resume on the next sync. To disconnect the workers, disable both instances with `systemctl --user disable cosmicsig-gravity@{prints,films}.service`. Existing published files remain available. Do not run a second worker or replace the active release during a render. The queue state lives in `output/work/folio/queue`, completed media in `output/observatory/GravityV1` and original manifests in `output/work/folio/deliveries`. Monitor available space on both hosts. The worker defers new work below 20 GiB free on the render host.
