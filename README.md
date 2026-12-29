# Six-camera person tracking

One NVIDIA DeepStream 9.1 container runs the stock `deepstream-app` on GPU 0.
The live view shows six feeds in a 3 × 2 grid. PeopleNet 2.6.3 (FP16, batch 6)
keeps only class 0. NvDCF tracks each camera independently. IDs can reset
after a reconnect or restart.

```text
6 RTSP/TCP sources → NVIDIA decode → nvstreammux → nvinfer → nvtracker → tiled OSD → EGL
```

There is no web server, Qt application, video recorder, identity matching,
or second camera reader. The former custom viewer and its CAM-02 floor and
CAM-03 sofa suppression rules have been removed. Check those scenes for
false positives after switching.

## Switch an existing checkout

Stop the viewer and deactivate any active virtual environment. Save local code
changes first. On `cleanup/minimal-production-v3`, use `bash scripts/stop.sh`
if the supervisor is active. To keep edits to tracked files and staged patches
locally, use `git stash push -m "v3 patches before clean switch"` on the old
branch. Leave that stash there. To restore the staged and unstaged state later,
return to the original branch and use `git stash apply --index` with the matching
entry from `git stash list`. Run the switch from the existing project root.

```bash
git fetch origin &&
git switch --no-overwrite-ignore clean/deepstream-detection-tracking &&
git merge --ff-only origin/clean/deepstream-detection-tracking &&
bash scripts/setup.sh --fresh
```

Git removes the retired tracked files during the switch. The optional
`--fresh` step moves leftover service, experiment, calibration, documentation
and test directories, old viewer binaries, Python environments and caches into
a private sibling directory. It prints the backup path before moving files.
[The exact list](scripts/fresh.py) excludes `.env`, `models/`, camera locks
and the two PeopleNet asset directories below. Other local files stay in place.
To restore an archived file, copy its relative path from the backup. A plain
`git switch` alone leaves local caches in place.

For a new clone, use the regular setup below. If you already ran setup and
are migrating from `cleanup/minimal-production-v3` at `9e1a6da`, stop the viewer
and run these commands in the same checkout.

```bash
.venv/bin/python -m scripts.fresh --migrate-v3
.venv/bin/python -m src.main check
```

The first command fills a missing or blank `NVR_ENDPOINT` in your private
`.env` file. It reads the old per-camera URI overrides and the selected
private YAML or the v3 configuration from local Git history. It requires the
six expected channels on a single recorder and leaves an existing valid
endpoint alone. If the old profile is unavailable, set `NVR_ENDPOINT` manually.
The command moves recognized v3 logs, reports and test fixtures from
`.runtime/` into a private sibling backup. It preserves the installed environment,
model files and locks. Moving the files does not reclaim disk space.
Neither command opens an RTSP connection.

## Workstation setup

Use Linux x86-64, Python 3.11+ with venv, Docker with NVIDIA Container Toolkit,
a DeepStream 9.1 compatible NVIDIA driver, and the `ss` utility. Live display
needs a local NVIDIA EGL/X11 session with a readable Xauthority cookie.
The offline GPU test works without a display.

1. Stop the old viewer before switching the workstation checkout. Leave
   the local `.runtime/` assets and `.env` in place.
2. From the project root, run the following commands. Setup installs the two
   Python dependencies and pulls the pinned NVIDIA image.
   ```bash
   bash scripts/setup.sh
   test -f .env || install -m 600 .env.example .env
   chmod 600 .env
   ```
3. Set `NVR_ENDPOINT` in `.env` to the recorder IPv4 address and optional
   port, for example `192.0.2.5:554`. The port defaults to 554. Set
   `SURVEILLANCE_RTSP_USERNAME` and `SURVEILLANCE_RTSP_PASSWORD` to the
   read-only camera credentials. Per-camera credentials in `.env.example`
   override the shared values. Environment variables take precedence.
   Keep credentials and the private recorder address out of Git.

The order in [config/cameras.yaml](config/cameras.yaml) maps CAM-01 through
CAM-06 to channels **101, 201, 301, 601, 501, 401**. TCP, low-latency decoding,
and reconnect settings are applied to all six sources.

## Model inputs

- **Minimal production v3**. If `models/infer_config.txt` exists, it takes
  precedence. The launcher resolves the original labels, ONNX and pinned
  engine under `models/`. Keep these private files together. The default
  labels in `config/labels.txt` leave the local `models/labels.txt` untouched.
- **Earlier workstation**. If both the v3 profile and `models/peoplenet.onnx`
  are absent, the launcher
  recognizes the existing `.runtime/cam-all-live-fontfix-20261026-r1/infer_config.txt`
  and resolves its files beneath `.runtime/six-source-recorded-validation-20261024-r1/`.
  It preserves the local detector tuning and checks the original batch-6
  engine digest. The previous viewer binary is unnecessary.
- **Fresh checkout**. Place a trusted PeopleNet 2.6.3 ResNet34 ONNX export
  supporting batch 6 in `models/peoplenet.onnx`. The included
  [PeopleNet profile](config/peoplenet.txt) expects RGB input at 960 × 544
  with Person, Bag, Face labels. Its starting thresholds may differ from
  the workstation tuning. With ONNX alone, TensorRT builds a temporary engine
  at startup. The model mounts are read-only, so cache serialization warnings
  may appear. To reuse a trusted compatible FP16 engine, put it at
  `models/peoplenet.engine` and set `PEOPLENET_ENGINE_SHA256` to its expected
  SHA-256. Never commit weights, engines, or camera footage.

The [application config](config/deepstream.ini) references the NvDCF performance
profile shipped inside the pinned image. The tracker operates at 960 × 544.
The mux uses 1920 × 1080 frames, with 640 × 360 display tiles.

## Validate and run

```bash
# Validate local settings, file layout, class filter and any engine pin.
# This does not load TensorRT or contact a camera.
.venv/bin/python -m src.main check

# Display test without NVR access. Look for about five seconds of color bars.
.venv/bin/python -m src.main display

# GPU test with a short local H.264 MP4 showing a moving person.
.venv/bin/python -m src.main smoke /path/to/person.mp4

# Live view in the foreground. Stop with Ctrl+C or from another terminal.
bash scripts/start.sh
bash scripts/stop.sh
```

If Docker reports a name conflict after an interrupted shutdown, run
`bash scripts/stop.sh && bash scripts/start.sh` from the same checkout.
Allow the stop command to finish. It waits for the live launcher lock and
checks for a leftover container, even when the launcher has already exited.
Recovery verifies the pinned image, user, entrypoint, command, automatic
removal setting and local model mount before using the container's full ID.
A different container with the same name is left alone. Shutdown waits for
Docker's automatic cleanup and retries normal removal for a stopped container.
If the container stays dead, the error includes the exact ID for a manual
`docker container rm` diagnostic. Avoid force removal and system-wide pruning.

### Black window or X11 shared memory error

The default display uses NVIDIA EGL with private IPC. The `display` command
runs `nvvideotestsrc` and `nveglglessink` in the same image with networking
disabled, without loading models or reading camera settings. Check that you
can see the bars even if the command exits successfully.

The test prints two markers to help diagnose a failure to enter PAUSED.

- `[1/2]` runs the source into a GStreamer fakesink. If this fails, inspect
  the errors for the GPU, `nvvideotestsrc` or buffer allocation first.
- `[2/2]` appears after the first pipeline finishes successfully. If this
  stage fails, check the local X11 session and EGL rendering. The same
  frame settings are used for both stages.

The startup scanner can warn about unused plugins such as Triton or DVD
readers. Neither stage uses these plugins. Keep the messages from both
stages when reporting a failure. Extra GStreamer logging is enabled only
for this camera-free test.

If the default test fails on a mixed-GPU desktop, this optional X11 mode
allows automatic EGL vendor selection and **shares the host IPC namespace**
with the container for one run. This reduces isolation. Use it only on a
trusted workstation with the pinned image. Try the display test first.

```bash
.venv/bin/python -m src.main display --x11-host-ipc
```

Only if the bars are visible in this mode, use `bash scripts/start.sh --x11-host-ipc`.
If both tests fail, check `echo "$DISPLAY $XDG_SESSION_TYPE"` and
`xrandr --listproviders` from the local desktop. Keep the Xauthority cookie private.

### Verify detection and tracking

The GPU test replays the same clip as six inputs with container networking
disabled. It checks the native tracker output for a valid Person bounding box
and the same ID in at least three distinct frames **on each stream**. Temporary
KITTI files are removed when the test exits. This tests the model and tracker
on the clip. Live RTSP behavior, display and accuracy still need a workstation
check. On each live tile, watch a person walking through the scene. Look for
a box around the person and a track ID that stays with them across frames.
Compare IDs within one camera while the person stays in view.

Live startup waits for two consecutive FPS reports at or above 5 FPS per
camera. The startup limit is 120 seconds with an engine or 300 seconds for
an ONNX build. Once ready, a low reading or 15 seconds without a valid report
stops the pipeline. FPS only indicates stream progress. If EGL initialization
fails, check the NVIDIA display session and Xauthority, then use the GPU test
to isolate detection and tracking. Do not disable X11 access control.

## CPU tests

Run these on Linux with Python 3.11+ from the project root. All camera data,
model fixtures, and Docker responses used by these tests are synthetic.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt pytest
.venv/bin/python -m pytest -q tests
```
