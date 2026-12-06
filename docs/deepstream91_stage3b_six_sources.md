# DeepStream 9.1 Stage 3B — Six Local Sources

**Result: PASS** for the defined metadata-level functional gates. This validates the pinned NVIDIA DeepStream 9.1 `deepstream-test3-app` multi-source path with six local NVIDIA sample assets, TrafficCamNet inference and normal EOS. It does not establish visual output quality or real-time six-camera performance.

## Implementation and exact invocation

Reused the isolated Stage 3A diagnostic build, which is the official `deepstream-test3` source with only its existing PGIE-source metadata probe extended to write JSONL. No pipeline, inference, tracker or CUDA code changed for Stage 3B. Binary SHA-256: `9bd271d5383df5f256add55d7e401488dbec1bb1bceae8c078d33c180d59db99`; diagnostic source SHA-256: `f4293a9f67adda72ab02c712e6261cc039baaafe2ebab8316dfe13f88ca62cab`.

The one-shot bounded runner was invoked as:

```bash
python3 .runtime/deepstream91-stage3b-six-sources-20261023-r1/run_stage3b.py
```

It launched one disposable container from `nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f` (DeepStream 9.1.0), with `--network none`, GPU 0, an 8 GiB container memory limit with swap disabled, and a 300-second watchdog. No host networking or host IPC was used. The image-local file inputs were the only sources. `USE_NEW_NVSTREAMMUX` and `NVDS_TEST3_PERF_MODE` were unset; the Stage 3A default mux mode and non-looping `uridecodebin` path were retained.

Active configuration: `config/dstest3_config.yml` sets six file URIs, `streammux.batch-size: 6`, `batched-push-timeout: 40000`, and mux output 1920×1080. `config/dstest3_pgie_config.yml` sets TrafficCamNet `batch-size: 6`; the other PGIE settings are carried over unchanged from Stage 3A. The app created six `uridecodebin` source bins, requested `sink_0` through `sink_5`, and linked source index `i` to pad index `i`. For six sources the official sample code computes tiler rows as `floor(sqrt(6)) = 2` and columns as `ceil(6/2) = 3`; its configured output is 1280×720. The tiler configuration is verified from code/configuration, not from a screenshot.

The batch-1 cached TrafficCamNet engine could not be deserialized for this batch-6 run. In the disposable container, `nvinfer` built and successfully serialized the batch-6 FP16 engine from the bundled ONNX (`..._b6_gpu0_fp16.engine`). No batch-size override warning occurred. The disposable container was removed, so this generated engine was not persisted or substituted into any project/model asset.

Six different NVIDIA sample file assets were used (unique file hashes; content independence was not assessed):

| Source | File | Input dimensions in frame metadata | Frames | Person observations (class 2) | Other class observations (0 / 1 / 3) | Probe FPS |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `sample_1080p_h264.mp4` | 1920×1080 | 1,443 | 7,557 | 26,954 / 672 / 3 | 43.19 |
| 1 | `sample_1080p_h265.mp4` | 1920×1080 | 1,443 | 7,410 | 26,839 / 483 / 12 | 62.01 |
| 2 | `sample_720p.h264` | 1280×720 | 1,442 | 7,386 | 26,510 / 493 / 0 | 42.24 |
| 3 | `sample_720p.mp4` | 1280×720 | 1,442 | 7,386 | 26,510 / 493 / 0 | 42.24 |
| 4 | `sample_cam5.mp4` | 1472×1384 | 120 | 0 | 392 / 0 / 0 | 26.25 |
| 5 | `sample_cam6.mp4` | 1472×1384 | 120 | 0 | 7 / 0 / 0 | 26.25 |

Class IDs follow the bundled TrafficCamNet labels: 0 vehicle, 1 two-wheeler, 2 person, 3 road sign. Counts are per-frame object observations, not unique entities. Person detections were present on sources 0–3; sources 4 and 5 produced valid vehicle metadata but no person-class observations in these clips.

## Metadata and batch validation

- Six `Now playing` entries and six source EOS messages; `nvstreammux` handled EOS for source IDs 0–5.
- Source mapping was exact: source IDs 0–5 mapped one-to-one to pad indexes 0–5, with 6,010 source-frame records total.
- Each source had a continuous frame-number sequence, no duplicate frames, valid increasing frame PTS, and no duplicate/regressing PTS. The metadata probe observed 139,107 objects. All bounding boxes had finite coordinates, positive dimensions, finite confidence, and remained within mux coordinates 1920×1080.
- There were 1,007 mux output buffers: batch sizes 1:3, 4:3, 5:11, and 6:990. There were 17 partial batches. Of the 990 full six-frame batches, 111 contained one frame from each source; 879 contained repeated source IDs. Therefore a six-frame batch did not imply one frame per source. This composition imbalance is reported as observed; the continuous source frame sequences show no frame-number or PTS loss.
- Sources 4 and 5 each contain 120 frames with a median PTS step of 500 ms; sources 0–3 contain about 1,442 frames with a median step of 33.333 ms. Source 4/5's lower counts reflect the sample inputs' sparse PTS/frame content, not a missing frame-number range. The independent files are not synchronized recordings.

The per-source probe arrival rates were 26.25–62.01 frame records/s; aggregate throughput was 175.87 source-frame records/s across the 34.17-second probe span, and 78.82 records/s including the 76.26-second run (including engine startup). These are accelerated local-file processing measurements, not six-camera real-time FPS guarantees.

## Resources, warnings, EOS, and cleanup

- GPU: RTX 3060 12 GiB. Baseline: 2,305 MiB used, 9,608 MiB free. During 37 samples: 88% peak / 36.7% mean utilization, 3,141 MiB peak / 2,843 MiB mean VRAM, 8,772 MiB minimum free, and 64°C peak. Afterward: 2,305 MiB used, 0% utilization, 45°C.
- Host RAM available remained at least 9,259 MiB; swap use peaked at 684 MiB. The disposable container used at most 1,121 MiB RAM (8 GiB cap), with mean/peak sampled CPU of 62.6% / 122.7%.
- The batch-1 engine cache miss caused an expected rebuild to batch 6. Optional GStreamer plugin scanner warnings concerned unavailable audio/optional libraries. Two source bins warned that AAC audio had no decoder; the video path still emitted complete frame and detection metadata. These warnings did not stop video processing.
- The EGL display path emitted 1,008 `Failed to attach to x11 shm` messages. No screenshot was captured, so 2×3 visual rendering is **not visually verified**; only the code/configuration layout and downstream pipeline completion are verified.
- No fatal PGIE/CUDA errors were logged. All six sources reported EOS, the pipeline reported `End of stream`, and the process exited 0 after 76.255 seconds. The diagnostic container was removed, the GPU lock released, no camera lock was held, and the two pre-existing AMC containers remained running unchanged.

## Evidence

Evidence directory: `.runtime/deepstream91-stage3b-six-sources-20261023-r1/`.

- `metadata_batches.jsonl`: batch and per-frame/object metadata.
- `analysis_summary.json`, `per_source_metrics.csv`: validated counts and per-source metrics.
- `gpu-samples.csv`, `host-memory.csv`, `container-stats.jsonl`, `preflight.json`: resource telemetry.
- `pipeline.log`, `run.status`, `run-command.json`: startup, EOS, exit and executed container arguments.
- `config/`: Stage 3A baseline, original NVIDIA YAML copies, and active six-source configs.
- `input-assets.sha256`, `build.sha256`, `artifact-hashes.sha256`: sample and output provenance.

**Stage 3B acceptance:** PASS. All six sources initialized and emitted valid frame metadata, TrafficCamNet batch-6 inference produced valid person detections on four inputs, mapping and frame continuity checks passed, all sources and the pipeline reached EOS, and cleanup succeeded. Rendering remains configuration-verified only. This does not claim ground-truth detection accuracy or real-time six-camera throughput.
