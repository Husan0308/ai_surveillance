# DeepStream 9.1 Stage 4A — Two-Source Detection and NvDCF

**Result: PASS** for the requested metadata-level operation checks. The pinned NVIDIA DeepStream 9.1 `deepstream-app` reference path decoded two local sample files, ran TrafficCamNet and the stock NvDCF profile, emitted valid tracked-object metadata for both sources, and reached EOS. This is not a detector-accuracy, visual-overlay, or identity-accuracy result.

## Reference and isolated build

Inspected the installed DeepStream 9.1 `deepstream-app` reference configuration `source4_1080p_dec_infer-resnet_tracker_sgie_tiled_display.txt`, the official TrafficCamNet primary config, both reference secondary-GIE configs, and `config_tracker_NvDCF_perf.yml`. The unmodified official app source was copied into the private Stage 4A evidence directory; only its existing common post-tracker probe was extended to write optional tracking metadata. No installed SDK source, production entrypoint, model asset, or tracker profile was changed.

The original copied `deepstream_app.c` SHA-256 is `7ab242ade07ed38c4eb2cadb3c77e18ee58b74f28817f5c48f493a925e4d215b`; the isolated instrumented copy is `1911633b25e571a0731349ac66e47f926256e21b98ac08794ad30861726a2965`. The diagnostic binary SHA-256 is `0fb35c85f95bd50856988b6b3ef049c8445700e87bb9a490253d776ff2fce167`.

It compiled using NVIDIA's DeepStream 9.1 development image `nvcr.io/nvidia/deepstream@sha256:fd31f5b44ababdbdee8cd397a375e888191b49e402ac237254a4cdc239130f5b`, with the official Makefile and `CUDA_VER=13.2`. `ldd` resolved all libraries in the exact pinned runtime image `nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f`. No compiler, linker, or unresolved-library errors were found.

The optional writer is called only from NVIDIA's `analytics_done_buf_prob`, attached to the common-chain source pad after the `nvtracker` bin. When `DEEPSTREAM_STAGE4A_TRACKING_JSONL` is unset it writes no file. When enabled, it exclusively creates a mode-0600 JSONL file, writes one record for each `NvDsFrameMeta` with its batch/source/frame/PTS fields and the associated post-tracker objects, and closes it after pipeline teardown. The tracked state is derived from `object_id != UNTRACKED_OBJECT_ID`. Fields include `source_id`, mux `pad_index`, `batch_id`, batch sequence and size, source dimensions, monotonic probe time, source and mux PTS, unsigned 64-bit `object_id`, `class_id`, post-tracker bbox, detector confidence, tracker confidence, and tracked status.

## Resolved configuration

Active derived configs are in `.runtime/deepstream91-stage4a-two-source-20261023-r1/config/`.

The active `deepstream_app_config.txt` SHA-256 is `76430e7066e6d3eca78fc64347c862b291ef3bd0bd8ae905e2427a43f5885291`; `config_infer_primary.txt` is `0591738a010d8f31881b223d8d2c51015b6a1e5f6d8de1625cb945e1e090e1b9`. The copied official reference config SHA-256 is `c9ab7c993fb4967e461bec0d58cc793876012e1e52240dbe110277dda0b2dd1b`; the stock NvDCF profile SHA-256 is `383002ab8628203a6921616adf46c371e261b9a76509943e4b61657f9102e86c`.

| Setting | Effective value |
|---|---|
| Application | Official NVIDIA DeepStream 9.1 `deepstream-app`, isolated copy with the metadata-only probe |
| Source 0 | `sample_1080p_h264.mp4`, local file URI, SHA-256 `19ac58dad5eaadef15522827f245c86fd5120ef99ff6e9177872142abe6bb1cb` |
| Source 1 | `sample_720p.h264`, local file URI, SHA-256 `5f29353a6ec4727bd49fb523efc207d643e6638f4e5c56f060e1b61291aa6ea2` |
| Streammux | Batch 2, output 1920×1080, `live-source=0`; `USE_NEW_NVSTREAMMUX` unset to retain the Stage 3 default |
| Primary detector | NVIDIA TrafficCamNet, official ResNet-18 ONNX, 4 classes, FP16, interval 0, configured/effective batch 2 |
| NvDCF | `nvtracker`; `/opt/nvidia/deepstream/deepstream-9.1/lib/libnvds_nvmultiobjecttracker.so`; stock `config_tracker_NvDCF_perf.yml`; tracker width 960, height 544 |
| Secondary classifiers | `secondary-gie0` and `secondary-gie1` disabled through the official `enable=0` options |
| Display/output | Official tiled-display branch configured 1×2, ending in FakeSink (`sink type=1`); no visual output was captured |
| File looping | Disabled (`file-loop=0`) |

The sample-derived PGIE config keeps the official TrafficCamNet preprocessing, classes, thresholds, clustering, and FP16 mode. It changes the model/label paths to their installed SDK locations and sets batch size 2. Both the app-level and PGIE config batch sizes are 2. The TensorRT build log names the generated plan with `_b2_gpu0_fp16`, and the app logs that the new model loaded successfully.

NVIDIA's DeepStream 9.1 `NvDsTrackerConfig` API documents the tracker `width`, `height`, `ll_lib_file`, and `ll_config_file` fields used here ([API reference](https://docs.nvidia.com/metropolis/deepstream/9.1/sdk-api/structNvDsTrackerConfig.html)). The 9.1 nvtracker plugin guide URL redirects to NVIDIA's archived documentation; the installed pinned SDK config and library were used to resolve the actual profile and implementation.

## Run and metadata results

One bounded run was launched with:

```bash
python3 .runtime/deepstream91-stage4a-two-source-20261023-r1/run_stage4a.py
```

The runner rechecked GPU and camera-lock ownership, model/profile/input hashes, processes and output-file uniqueness. It used a disposable DeepStream 9.1 container with `--network none`, no host networking or host IPC, GPU 0 only, an 8 GiB memory limit with swap disabled, and a 240-second watchdog. The container ran as the workspace UID. No RTSP or network source was configured.

| Metric | Source 0 | Source 1 |
|---|---:|---:|
| Source / pad mapping | 0 → 0 | 1 → 1 |
| Input dimensions in frame metadata | 1920×1080 | 1280×720 |
| Frame metadata records | 1,443 | 1,442 |
| Frame number range | 0–1,442 | 0–1,441 |
| Frame-number gaps, duplicates, regressions | 0 | 0 |
| Valid PTS records | 1,443 | 1,442 |
| PTS duplicate/regression steps | 0 / 0 | 0 / 0 |
| Median positive PTS step | 33.333 ms | 33.333 ms |
| TrafficCamNet class 2 (Person) object observations | 7,195 | 7,042 |
| Other class observations (Vehicle 0 / TwoWheeler 1 / RoadSign 3) | 19,310 / 614 / 0 | 18,509 / 450 / 0 |
| Total object observations after tracker | 27,119 | 26,001 |
| Tracked object observations / untracked observations | 27,119 / 0 | 26,001 / 0 |
| Unique camera-local tracker IDs | 399 | 392 |
| IDs seen on at least 2 frames | 384 | 378 |
| Same-ID adjacent-source-frame observation pairs | 24,910 | 23,915 |
| Duplicate tracked ID within one source/frame | 0 | 0 |
| Invalid or out-of-1920×1080-mux-bounds boxes | 0 | 0 |
| Non-finite confidence values | 0 | 0 |

Across 53,120 metadata object observations (27,119 + 26,001), 791 distinct local IDs were observed. Median per-ID observation length was 32 frames in each source; longest observed lengths were 1,348 and 1,336 frames. Some IDs had gaps between observations; the largest gap was 51 missing frames. These are tracker metadata continuity measurements only. They do not establish correct real-world identities. Numeric IDs are camera-local; equal or different values between sources must not be interpreted as cross-camera identity.

The probe emitted 2,885 source-frame records across 1,444 mux batches. There were 1,441 two-frame batches containing one frame from each source, plus three single-frame batches (two source 0 and one source 1). The JSONL batch declarations matched the number of emitted frame records in every batch. No source/frame/PTS metadata mismatches were found.

Because FakeSink was unsynchronized (`sync=0`) and the sources were local files, playback was accelerated. The post-tracker probe span was 3.190 seconds for source 0 and 3.186 seconds for source 1, or about 452 frame records/s per source. This is accelerated file-processing throughput, not camera or real-time FPS. The two recordings are independent and are not exposure-synchronized.

## Resources, warnings, and cleanup

The run started at `2026-10-23T15:14:01Z` and finished at `15:14:38Z` (37.223 seconds including TensorRT engine construction). GPU preflight on the RTX 3060 showed 9,608 MiB free, 0% utilization, and 55°C. During 19 device-wide samples, utilization peaked at 91% (mean 41.63%), VRAM use peaked at 2,699 MiB (mean 2,519.6 MiB), minimum reported free memory was 9,214 MiB, and temperature peaked at 64°C. Existing STT and RustDesk GPU processes were present before the run and were not interrupted, so device-wide utilization is not attributable solely to this test. The GPU guard did not trip.

Container CPU averaged 62.09% and peaked at 154.88%; peak container RAM was 1,145.9 MiB. Host available memory stayed at or above 9,372 MiB; swap use stayed at 683 MiB. Afterward, the RTX 3060 returned to 2,303 MiB used, 9,610 MiB free, 0% utilization, and 57°C.

The log reports both source EOS events, application EOS, `Quitting`, NvDCF deinitialization, `App run successful`, and exit code 0. A single `gst_bus_remove_watch: no bus watch was present` ERROR-category message appeared after EOS during teardown. It did not prevent exit or resource cleanup; it is retained as a nonfatal shutdown diagnostic, not hidden. The engine cache path did not exist at startup; `nvinfer` built the batch-2 FP16 engine from the bundled ONNX and loaded the model successfully, but failed to serialize the generated cache beside the read-only SDK model. No persistent engine was created or modified.

The diagnostic container was removed; no DeepStream process remained; camera and GPU locks were free; and the two pre-existing AMC containers remained unchanged. Optional-plugin scanner and V4L2 format-probing warnings occurred, but both sources produced complete continuous metadata. The FakeSink run has no screenshot or human visual review, so visual detection quality is not evaluated.

## Evidence files

Evidence is preserved privately under `.runtime/deepstream91-stage4a-two-source-20261023-r1/`:

- `tracking_observations.jsonl` — source/frame/PTS and object/tracker metadata.
- `analysis_summary.json`, `per_source_metrics.csv` — parsed metrics and checks.
- `pipeline.log`, `gpu-samples.csv`, `container-stats.jsonl`, `host-memory.csv` — logs and telemetry.
- `preflight.json`, `run-command.json`, `run.status` — safety and cleanup evidence.
- `config/`, `reference/`, `build/` — copied official configs, original references, isolated diagnostic source/build and hashes.

## Limitations

This PASS establishes operation of the official multi-source decode → nvstreammux → TrafficCamNet → NvDCF → metadata path on two NVIDIA sample files with clean EOS and resource release. It does not establish visual overlay quality, detector accuracy, tracker identity accuracy, synchronization, cross-camera identity, or real-time throughput. The only remaining run-level caveats are the nonfatal post-EOS bus-watch message and nonpersistent TensorRT plan serialization.
