# DeepStream 9.1 — Six-Source Real-Time Performance

**Result: PARTIAL**

The pipeline sustained approximately the recorded 20 FPS rate during a measured 60-second interval with all six sources active. The source media advanced about 3% faster than wall time in that interval, delivery was bursty, and the later portions accelerated as sources reached EOS. Queue depth and absolute pipeline latency are not exposed by the reused probe, so this is not a strict real-time PASS.

## Setup and preflight

One recorded-only run used the pinned DeepStream 9.1 image and the already validated official `deepstream-app` build. The configuration retained PeopleNet 2.6.3, Person class 0 only, stock NvDCF performance YAML at 960×544, batch size 6, the existing inference interval, 3×2 NVIDIA tiler, OSD tracker labels, hardware H.264 output and `file-loop=0`. The only pipeline config change for pacing was setting the official file sink `sync=1`; NVIDIA’s pinned sample confirms the `sync` setting is supported. No detector, tracker, batch, source, mux or model settings changed.

The cached FP16 batch-6 TensorRT engine was deserialized from a read-only mount (SHA-256 `3b75d51182b9f4679c328ac339e5d063dde681874f83e388792a933f34e9e3d2`); it was not rebuilt. The six input hashes matched the verified prior run manifests. Docker used `--network none`, read-only input/model/config mounts, no host networking/IPC and no published ports. Existing STT and RustDesk GPU processes and the two existing AMC containers were left running.

## All-six-active 60-second window

The common interval during which all six sources had tracker-probe records was 63.964 seconds. The measured 60-second window contained all six sources throughout.

| Camera | Input rate | Frames in window | Measured FPS | Source PTS / wall | Person observations | Local NvDCF IDs in window | Max PTS step |
|---|---:|---:|---:|---:|---:|---|---:|
| CAM-01 | 20.00 | 1239 | 20.65 | 1.032× | 2278 | 0, 1, 11, 14, 18 | 50 ms |
| CAM-02 | ~19.975 | 1239 | 20.65 | 1.034× | 3670 | 5, 6, 7 | 100 ms |
| CAM-03 | ~19.978 | 1239 | 20.65 | 1.034× | 96 | 10, 13, 16, 20 | 100 ms |
| CAM-04 | 20.00 | 1239 | 20.65 | 1.032× | 2308 | 2, 3, 15, 17 | 50 ms |
| CAM-05 | 20.00 | 1239 | 20.65 | 1.032× | 3512 | 8, 9, 12, 19 | 50 ms |
| CAM-06 | ~19.973 | 1240 | 20.67 | 1.035× | 1238 | 4 | 136 ms |

The frames in each selected range were consecutive, with no frame-index gaps or backwards PTS. Over the window, source PTS advanced 61.900–62.036 seconds in approximately 59.962 seconds of tracker-probe wall time. Ten-second bins varied from about 16.3 to 24.6 frames per second; DeepStream’s own rolling per-source rate settled around 20 FPS. This demonstrates near-real-time average progress, but not steady frame-by-frame pacing.

The normalized source-progress offset (PTS delta minus monotonic-time delta, aligned to each camera’s first sample) ended 1.94–2.07 seconds ahead of wall time. Across the samples its p50/p95/p99 were approximately 1.94/1.94/1.94 seconds for CAM-01/CAM-04/CAM-05, 1.96/1.98/2.01 seconds for CAM-02, 1.98/2.02/2.02 seconds for CAM-03, and 1.99/2.07/2.07 seconds for CAM-06. These are **pacing offsets, not pipeline latency**. The existing probe does not expose queue levels or camera-capture-to-inference latency, so queue growth and absolute p50/p95/p99 latency cannot be directly confirmed.

## Resource measurements

During the all-six window (28 telemetry samples):

- GPU utilization: p50 40%, p95 79.4%, p99/max 100%.
- VRAM used: 3,738 MiB; free: 8,175 MiB; GPU temperature: 49–66°C.
- Container CPU: p50 28.9%, p95 50.8%, p99 64.0%; container RAM max 837 MiB.
- Host available RAM minimum: 11,176 MiB; swap free: 4,095 MiB. Host aggregate CPU was not sampled separately.

At preflight the GPU had 9,576 MiB free and 0% utilization. The existing STT process already used about 2,056 MiB and RustDesk about 142 MiB. Device-wide GPU utilization therefore includes other workloads and cannot be attributed solely to DeepStream. During the whole run GPU utilization reached 100%, but free VRAM stayed above 8 GiB and the configured resource guard did not trip.

## EOS, full-run progress and output

All 14,612 decodable source frames reached the tracker probe, with contiguous per-source frame indexes and no backwards PTS. The observed class counts were Person class 0 only, totaling 33,055 object observations. CAM-03 remains a known limited/partially occluded view and produced only 96 low-confidence observations; no threshold was changed.

Sources reached EOS in duration order: CAM-03/CAM-06, CAM-01/CAM-04, then CAM-02/CAM-05. After the short sources ended, playback advanced faster: CAM-01/CAM-04 each covered about 120 media seconds in 94.6 wall seconds; CAM-02/CAM-05 covered about 180 media seconds in 152 wall seconds. Thus the initial all-six window was near 1×, but source-paced behavior did not hold through the remainder of the complete playback.

The annotated MP4 is H.264, 1920×1080, 20 FPS, 3,083 frames / 154.15 seconds and fully decodes. Its duration is shorter than the longest input (180.12 seconds); later tiles become empty/reflow as sources end. It is a tiled review output, not a six-source frame-complete or synchronized recording. Metadata is the source-frame record; the historical recordings are not exposure-synchronized.

## Per-camera complete-file summary

| Camera | Frames at tracker probe | Person observations | Local IDs over full file | Notes |
|---|---:|---:|---:|---|
| CAM-01 | 2400/2400 | 4591 | 2, 3, 11, 14, 18 | No frame-index gaps |
| CAM-02 | 3598/3598 | 11586 | 4, 5, 6, 22, 29, 35, 37, 40, 41 | No frame-index gaps |
| CAM-03 | 1307/1307 decodable (1310 declared) | 96 | 10, 13, 16, 20 | Known sparse/low-confidence view |
| CAM-04 | 2400/2400 | 4605 | 0, 1, 15, 17, 23, 25 | No frame-index gaps |
| CAM-05 | 3600/3600 | 10872 | 8, 9, 12, 19, 21, 24, 26, 27, 28, 30, 31, 32, 33, 34, 36, 38, 39 | No frame-index gaps |
| CAM-06 | 1307/1307 | 1305 | 7 | No frame-index gaps |

IDs remain camera-local. No identity or occupancy accuracy is inferred from them.

## Errors, video review and cleanup

DeepStream loaded the cached engine successfully, processed the sources, received bus EOS, deinitialized NvDCF and logged `App run successful` with exit code 0. There were no fatal CUDA/DeepStream errors or safety stops. Nonfatal V4L2 probing/buffer warnings and `gst_bus_remove_watch: no bus watch was present` appeared at shutdown; the MP4 decoded fully. The diagnostic container was removed, no DeepStream process remained, the GPU lock was released, and the pre-existing containers were unchanged.

Genuine extracted frames:

- [30 seconds — all six tiles with Person boxes and numeric IDs](../.runtime/six-source-realtime-performance-20261024-r1/previews/preview_30s.png)
- [70 seconds — intermediate source/EOS state](../.runtime/six-source-realtime-performance-20261024-r1/previews/preview_70s.png)
- [130 seconds — remaining long sources; empty/reflowed tile area](../.runtime/six-source-realtime-performance-20261024-r1/previews/preview_130s.png)
- [Annotated MP4](../.runtime/six-source-realtime-performance-20261024-r1/output/six_camera_people_tracking_realtime.mp4)

## Evidence index

Run directory: `.runtime/six-source-realtime-performance-20261024-r1/`

- `run-manifest.json`, `preflight.json`, `run.status.json`
- `config/deepstream_app_config.txt` and `config/config_infer_primary.txt`
- `output/tracking_observations.jsonl`
- `analysis/realtime_metrics.json`, `analysis/mp4_probe.json`, `analysis/mp4_full_decode.status`
- `pipeline.log`
- `telemetry/gpu.csv`, `telemetry/host.csv`, `telemetry/container-stats.jsonl`

**Conclusion:** the existing pipeline sustains approximately 20 FPS per source for the measured 60-second six-active interval without observed frame-index loss. Strict source-paced PASS is not established: media PTS ran slightly ahead, timing was bursty, queue depth was not instrumented, and the remaining sources accelerated after the shorter files reached EOS. No physical cameras, production services, model assets, tracker settings or persistent engine files were changed.
