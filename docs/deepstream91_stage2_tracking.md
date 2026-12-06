# DeepStream 9.1 Stage 2: Official NvDCF Tracking

## Result

**Stage 2 acceptance: BLOCKED.** NVIDIA's original `deepstream-test2-app`
completed twice on the bundled sample with exit code 0, loaded the configured
NvDCF library/profile, produced post-tracker person/vehicle metadata, and
handled EOS. However, the stock probe does not emit `NvDsObjectMeta.object_id`
or box coordinates, and the attempted screenshots did not contain the EGL
video surface. Therefore valid numeric track IDs, frame-to-frame ID continuity,
and annotated visual evidence were not verified. No custom probe or pipeline
was added to fill that gap.

## Repository and runtime protection

- Branch: `backup/ai-surveillance-20261013`.
- Existing tracked modifications and untracked dependencies were preserved.
- Stage 1 evidence remains at
  `.runtime/deepstream91-stage1-20261023T125745Z/`.
- No production services, models, tracker configs, or camera inputs were
  changed. No RTSP was opened.
- Runtime image remained pinned to DeepStream `9.1.0`:
  `nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f`.

## Official reference and resolved configuration

The executable was the installed NVIDIA binary
`/usr/bin/deepstream-test2-app`, with working directory
`/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-test2/`
and argument `dstest2_config.yml`.

The exact installed YAML resolves to:

| Component | Resolved setting |
|---|---|
| Source | NVIDIA bundled `samples/streams/sample_720p.h264` |
| Stream mux | batch size 1, 1920×1080 |
| PGIE | NVIDIA TrafficCamNet, `dstest2_pgie_config.yml`, batch 1, FP16, 4 classes |
| Tracker | `nvtracker` |
| Low-level tracker | `/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so` |
| Tracker size | 960×544 |
| Low-level config | `/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml` |
| SGIE 1 | Official vehicle-make classifier, asynchronous, class 0 (vehicle) only |
| SGIE 2 | Official vehicle-type classifier, asynchronous, class 0 (vehicle) only |
| Output | NVIDIA `nvvideoconvert` → `nvdsosd` → `nveglglessink` on `DISPLAY=:0` |

The tracker YAML SHA-256 is
`383002ab8628203a6921616adf46c371e261b9a76509943e4b61657f9102e86c`.
The test2 config SHA-256 is
`a6ad26668ae662767cd135e3a8f228c012bb90d85b882b5f15dfeb477120a07d`.
All five relevant config hashes are preserved in each run's
`reference-config-sha256.txt`.

The `deepstream_test2_app.c` argument handling was inspected. A `.yml`/`.yaml`
argument selects `nvds_parse_tracker(..., "tracker")`, so this command loads
the `tracker:` group in `dstest2_config.yml`, including the NvDCF perf YAML.
The stock `dstest2_tracker_config.txt` is read only by the separate raw
`.h264` argument path (`set_tracker_properties`). It was not used for these
runs. Thus no repository NvDCF profile or older custom profile was selected.

The runtime `gst-inspect-1.0 nvtracker` output confirmed
`display-tracking-id` defaults to `true`; the YAML does not override it.
DeepStream 9.1 defines `NvDsObjectMeta.object_id` as the tracking ID and
provides detector/tracker bounding-box and confidence fields. NVIDIA's test2
probe is attached after the tracker and secondary GIEs, before OSD.

The official sample pipeline is:

```text
filesrc → h264parse → nvv4l2decoder → nvstreammux → nvinfer (PGIE)
        → nvtracker (NvDCF) → nvinfer (vehicle-make SGIE)
        → nvinfer (vehicle-type SGIE) → nvvideoconvert → nvdsosd
        → nveglglessink
```

The sample source's probe counts vehicle and person object metadata after
tracking and draws a frame-level count label. The tracker adds/updates
`object_id`; the plugin's default enables ID display in the OSD. But the
probe only prints aggregate `Vehicle Count`, `Person Count`, and object count;
it does **not** print IDs, coordinates, detector confidence, or tracker
confidence. The logged counts therefore cannot separate fresh PGIE detections
from objects maintained/predicted by the tracker.

## Commands executed

Both runs used NVIDIA's bundled local sample and the official configuration;
network access was disabled. The substantive command was:

```bash
timeout --signal=INT --kill-after=10s 240s docker run --rm --pull=never \
  --network none --log-driver=none --gpus device=0 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics,display \
  -e DISPLAY=:0 -e XAUTHORITY=/tmp/deepstream-stage2.Xauthority \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$XAUTHORITY:/tmp/deepstream-stage2.Xauthority:ro" \
  --workdir /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-test2 \
  --entrypoint /usr/bin/deepstream-test2-app \
  nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f \
  dstest2_config.yml
```

This was run twice: first to validate the pipeline, then again because the
initial screenshot attempt selected the GNOME frame instead of the video
client. No code/configuration was changed between runs.

## Results

| Metric | Run 1 | Run 2 |
|---|---:|---:|
| Evidence directory | `.runtime/deepstream91-stage2-20261023-r1/` | `.runtime/deepstream91-stage2-20261023-r2/` |
| Exit code | 0 | 0 |
| App frame records | 1,442 (0–1441) | 1,442 (0–1441) |
| Post-tracker Person metadata count (sum) | 6,220 | 6,231 |
| Frames with Person metadata | 1,439 | 1,439 |
| Post-tracker Vehicle metadata count (sum) | 23,159 | 23,153 |
| Maximum Person objects in one frame | 7 | 7 |
| Peak sampled GPU utilization | 85% | 80% |
| Peak sampled VRAM | 2,852 MiB | 2,850 MiB |
| Peak sampled GPU temperature | 66°C | 64°C |
| Tracker initialization / teardown | 1 / 1 | 1 / 1 |
| EOS / normal shutdown | observed / yes | observed / yes |

The values are aggregates from the official probe after tracking. They are not
unique-person counts, not raw PGIE-only detections, and not tracking-accuracy
metrics. Frame records are sequential application counters. The input caps
were 1280×720 H.264 at 30/1 fps; test2 has no explicit FPS or latency counter,
so exact processing FPS, per-stage latency, and CPU load were not measured.

Stage 1 measured 2,672 MiB peak VRAM and 68% peak sampled GPU utilization.
Stage 2 reached about 180 MiB more VRAM and a 12–17 percentage-point higher
sampled GPU peak across its runs. Stage 2 adds NvDCF **and two vehicle-only
secondary classifiers**, so the difference cannot be attributed to NvDCF
alone. GPU samples were at one-second intervals and may miss shorter peaks.

TensorRT reported the expected absent cached-engine deserialize attempts in
the disposable container, then built and loaded all three official models
from the bundled ONNX assets. The original ONNX/config assets were not changed
or copied into the repository. Runtime logs showed no `ERROR` lines. They did
contain repeated `MESA: Failed to attach to x11 shm` messages (1,443 in run 1;
1,334 in run 2).

The app created an X11 window named `deepstream-test2-app`, but XWD capture of
the EGL client returned the underlying desktop rather than the video surface.
Those unusable captures were deleted; they are not presented as visual
evidence. Therefore the saved evidence contains no valid annotated frame or
clip, and visual ID display remains unverified despite the tracker property's
default.

## Cleanup

Both applications printed `End of stream`, `Returned, stopping playback`,
`Deleting pipeline`, and `[NvMultiObjectTracker] De-initialized`; each exited
0. The `--rm` containers were removed. No DeepStream process remained, the
shared GPU lock was free, and GPU use returned to approximately the pre-run
2.3 GiB baseline. The two pre-existing AMC containers remained running and
unchanged. No RTSP source was reachable from the containers (`--network none`).

## Stage 1 comparison and limitation

Stage 1 exercised only PGIE and logged its post-inference counts. Stage 2 adds
the official NvDCF tracker and two vehicle attribute classifiers, then probes
metadata after all of them. Because the probe is aggregate-only, Stage 2
evidence establishes successful detector/model startup, tracker library
initialization, object metadata flow, and EOS—not numeric track-ID correctness,
ID continuity, bounding-box coordinates, detector-vs-tracker object origin,
or identity accuracy.

To close the acceptance gap, a later separately scoped diagnostic must expose
the existing `NvDsObjectMeta.object_id`, detector/tracker boxes and confidence
fields from the official sample metadata path, and produce a screenshot/clip
from a capture method that can read the EGL surface. This report does not add
that instrumentation or proceed to another stage.

## Official references

- [DeepStream 9.1 test2 source and configuration](https://github.com/NVIDIA/DeepStream/tree/v9.1.0/src/apps/sample_apps/deepstream-test2)
- [DeepStream 9.1 NvTracker plugin](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_plugin_gst-nvtracker.html)
- [DeepStream 9.1 `NvDsObjectMeta` API](https://docs.nvidia.com/metropolis/deepstream/9.1/sdk-api/struct__NvDsObjectMeta.html)
