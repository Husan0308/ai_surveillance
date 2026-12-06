# DeepStream 9.1 Stage 3A — Official Two-Source Baseline

**Result: PASS.** The pinned NVIDIA `deepstream-test3-app` path processed two local sample videos, formed batches, ran TrafficCamNet, emitted valid per-source frame/object metadata, and reached EOS on both sources. This is an official sample operation check, not an accuracy evaluation.

## Official sample and isolated diagnostic

Inspected the installed DeepStream 9.1.0 files:

- `sources/apps/sample_apps/deepstream-test3/README`
- `sources/apps/sample_apps/deepstream-test3/deepstream_test3_app.c`
- `sources/apps/sample_apps/deepstream-test3/dstest3_config.yml`
- `sources/apps/sample_apps/deepstream-test3/dstest3_pgie_config.yml`

The original source SHA-256 was `286a42d57fee7d3d5820be9ad96dcfa94d9689946edcfe76882a98f12f1e58dc`. The original Makefile was copied unchanged (SHA-256 `0ef66e06c1c1f8ae90c66208f441e7937277d3d18e1f10246429ecdd75215a92`). The installed NVIDIA source was not edited.

The isolated [diagnostic copy](../scripts/deepstream91_stage3a/deepstream_test3_app_diag.c) adds JSONL writing to the sample's existing PGIE-source metadata probe. One JSON record represents one mux output buffer and contains the declared frame count plus every `NvDsFrameMeta` and its `NvDsObjectMeta` detections. Fields include buffer sequence and PTS, monotonic probe time, `num_frames_in_batch`, source ID, mux pad index, batch slot, frame number, source dimensions, frame PTS/NTP metadata, object counts, class IDs, bounding boxes, and detection confidence. The optional `DEEPSTREAM_TEST3_METADATA_JSONL` environment variable enables this output. No tracker, image copy, new pipeline element, inference change, or topology change was added.

The copy compiled using NVIDIA's test3 Makefile with `CUDA_VER=13.2` against the installed DeepStream 9.1 development image (`nvcr.io/nvidia/deepstream:9.1-triton-multiarch`, digest `sha256:fd31f5b44ababdbdee8cd397a375e888191b49e402ac237254a4cdc239130f5b`). The tested binary ran in the pinned DeepStream 9.1 runtime image `nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f`; its hash is recorded at `build/binary.sha256` in the run evidence.

Compile command in the development image: `make CUDA_VER=13.2` using the copied NVIDIA Makefile. The `ldd` check in the pinned runtime with NVIDIA GPU runtime libraries injected resolved all application libraries.

## Pipeline and streammux mode

The official code creates one `uridecodebin` source bin per URI, adds each bin to the pipeline, requests `nvstreammux` pad `sink_i`, and links source-bin index `i` to that pad. It then links `nvstreammux → queue → nvinfer → queue → nvdslogger → nvmultistreamtiler → queue → nvvideoconvert → queue → nvdsosd → queue → nveglglessink`. The tiler is configured by the sample code as one row by two columns.

Both host and container environments left `USE_NEW_NVSTREAMMUX` unset; `NVDS_TEST3_PERF_MODE` was also unset. NVIDIA's DeepStream 9.1 documentation describes the default/current mux as the default and enables the new mux with `USE_NEW_NVSTREAMMUX=yes`. Therefore this run used the default (legacy/current) streammux implementation, not the new-mux mode. [NVIDIA DeepStream 9.1 nvstreammux documentation](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_plugin_gst-nvstreammux2.html)

The sample was not in performance/loop mode: its ordinary `uridecodebin` and `nveglglessink` branch ran, and the sources reached normal EOS. No host-network mode or host IPC was used; the Docker network was `none`.

## Inputs and batch configuration

The two distinct files came from the NVIDIA sample directory:

| Source order | Input | SHA-256 | Frame metadata dimensions |
|---|---|---|---:|
| 0 | `sample_1080p_h264.mp4` | `19ac58dad5eaadef15522827f245c86fd5120ef99ff6e9177872142abe6bb1cb` | 1920×1080 |
| 1 | `sample_720p.h264` | `5f29353a6ec4727bd49fb523efc207d643e6638f4e5c56f060e1b61291aa6ea2` | 1280×720 |

The original YAML configs are preserved alongside the active copies under `.runtime/deepstream91-stage3a-20261023-r2/config/`. The active sample config changes only the source list and `streammux.batch-size: 2`; the active PGIE config sets `batch-size: 2` and resolves the copied config's bundled model paths to absolute paths because that config was relocated into the evidence directory. Detector model, precision, interval, thresholds, and other PGIE properties are unchanged.

The sample source counts the two source-list URIs and creates exactly two source bins. It reads PGIE batch-size from the YAML and only overrides it if it differs from the source count. The active PGIE config is 2, the source count is 2, and the log contains no override warning. The PGIE also built and loaded the batch-2 TrafficCamNet engine successfully. `nvstreammux` and PGIE therefore both used batch size 2.

### Source and frame evidence

| Check | Result |
|---|---:|
| Source bins / `Now playing` entries | 2 / 2 |
| Source ID 0 → pad index 0 | 1,443 frame records |
| Source ID 1 → pad index 1 | 1,442 frame records |
| Mux output-buffer batch records | 1,466 |
| `num_frames_in_batch` = 2 | 1,419 buffers |
| `num_frames_in_batch` = 1 | 47 buffers |
| Declared batch frame count vs. frame-meta list mismatches | 0 |
| Valid mux-buffer PTS records | 1,466 / 1,466 |

Of the 1,419 full two-frame batches, 1,404 contained one frame from each source. Fifteen contained two different consecutive frames from source 0. The 47 single-frame batches contained 9 source-0 frames and 38 source-1 frames. This is why buffer count is not used as a source-frame count. Despite these partial/same-source batch compositions, both per-source frame-number sequences were continuous with no duplicates, gaps, or regressions.

## Detection, boxes, timestamps, and throughput

TrafficCamNet class counts are object observations, not unique people or vehicles:

| Class | Total | Source 0 | Source 1 |
|---|---:|---:|---:|
| Vehicle (0) | 53,484 | 26,967 | 26,517 |
| Two-wheeler (1) | 1,159 | 672 | 487 |
| Person (2) | 14,946 | 7,556 | 7,390 |
| Road sign (3) | 4 | 4 | 0 |

All 69,593 object boxes had finite coordinates, positive width/height, and finite confidence. No box was outside the configured mux coordinate bounds of 1920×1080. Source 1's frame metadata reports native 1280×720, while the sample config scales both streams to the mux output size. Its boxes are in post-mux coordinates: 5,592 boxes exceed the native 1280×720 coordinate range before undoing the known 1.5× resize; after that inverse scale, all fit the source bounds. Those are expected coordinate-space differences, not out-of-bounds mux boxes.

For source 0, frame numbers were 0–1442; for source 1, 0–1441. Both had zero frame-number gaps, regressions, or duplicates. Frame PTS was valid and strictly increasing for every frame, with no duplicate PTS. Median per-frame PTS step was 33,333,333 ns for both. Probe-time throughput was approximately 29.66 FPS for source 0 and 29.99 FPS for source 1. These are local-file playback measurements, not camera FPS.

The two files are unrelated sample recordings. Their PTS/NTP fields do not establish exposure synchronization or real-world temporal correspondence.

## Run, GPU, and cleanup

The successful playback ran from `2026-10-23T14:02:35Z` to `14:03:56Z` (81 seconds including engine startup) and exited 0. NVIDIA's `nvstreammux` reported EOS for both source IDs, the application reported EOS from both streams and pipeline EOS, and no `ERROR from element` was logged. The startup engine cache did not deserialize, so the official PGIE rebuilt and loaded the batch-2 engine from its bundled ONNX inside the disposable container.

GPU preflight was RTX 3060, 12,288 MiB total, 2,305 MiB used, 0% utilization, 56°C. Across 79 one-second samples, device-wide utilization peaked at 74% (mean 23.5%), VRAM use peaked at 2,770 MiB (mean 2,661.8 MiB), and temperature peaked at 65°C. After the run GPU use returned to about 2,305 MiB. Existing GPU workloads and containers were not stopped or restarted.

The EGL display path emitted DRI3/Mesa shared-memory errors (1,408 `Failed to attach to x11 shm` messages). No screenshot was captured or used for acceptance; the numeric source/frame/object metadata is the validation evidence. The disposable container exited, no test3 process remained, the GPU and camera locks were free, and the two pre-existing AMC containers remained running.

## Preserved startup failure and evidence paths

An initial invocation is preserved under `.runtime/deepstream91-stage3a-20261023-r1/`. It created both source bins but failed before the first frame because the relocated PGIE config's original relative ONNX path resolved outside the SDK sample directory. The sample returned exit code 0 despite the bus error, so that invocation is **not** counted as a passing run. The corrected evidence config uses absolute paths to the same bundled assets; no NVIDIA-installed file was edited. The successful run is `.runtime/deepstream91-stage3a-20261023-r2/`.

Key artifacts:

- `metadata_batches.jsonl` — one record per mux output buffer, containing all source frame records and object detections; 10,973,259 bytes.
- `analysis_summary.json` — per-source, batch, PTS, bbox, detection, FPS, and GPU metrics.
- `pipeline.log`, `gpu-baseline.csv`, `gpu-samples.csv`, `preflight-gpu.csv`, `run.status`, and `run-command.txt`.
- `config/` — original and active isolated YAML configs.
- `build/` — diagnostic copy, binary, build log, and hashes.

## Limitations and next step

This proves multi-source decode, mux metadata, TrafficCamNet batch inference, OSD path progression, and clean EOS for two bundled files. It does not validate visual output, synchronized exposure time, tracking, identity, or accuracy. The default mux can produce partial batches and same-source two-frame batches with these independent file inputs; source IDs and frame continuity were retained correctly. No physical cameras, tracker, custom CUDA/NV12 code, or production pipeline were used.

Recommend Stage 3B with six local sources only after reviewing this evidence. Stage 3B was not run.
