# DeepStream 9.1 Stage 2A — NvDCF Metadata Validation

**Result: PASS — metadata-level tracking operation.** This validates numeric tracker metadata on NVIDIA's bundled sample; it does not establish ground-truth identity accuracy.

## Isolated diagnostic

The installed NVIDIA reference application was not modified. The diagnostic copy is [deepstream_test2_app_diag.c](../scripts/deepstream91_stage2a/deepstream_test2_app_diag.c), alongside the unchanged upstream [Makefile](../scripts/deepstream91_stage2a/Makefile). The copied source matched the official DeepStream 9.1 test2 source before instrumentation (SHA-256 `61296e3b7715481ab419b5e9759f20c08d7f08fe3a737ed44fc007aa67fa8d7b`); the Makefile remains the copied official file (SHA-256 `7a4695f7bdc3ec5e166f82556312514a969cc3fd1c01e9510c1362806bf07805`). The instrumented C copy has SHA-256 `31f689e7ec9f8d91fc8762c068f0e71218b816e8aaf8914e8eb395a748a28f6b`; the compiled binary has SHA-256 `adc08abf23e619f0b40e5082af1c10122a9342d471fbd83768c61211048a9dec`.

The only instrumentation is in the existing OSD sink probe. With `--metadata-jsonl PATH`, it writes one JSON object per `NvDsObjectMeta`: `source_id`, `frame_num`, unsigned 64-bit `object_id`, `class_id`, `bbox` (`x`, `y`, `width`, `height`), `detection_confidence`, `tracker_confidence`, and `tracked`. `UNTRACKED_OBJECT_ID` maps to `tracked:false`. Numeric values that are not finite are written as JSON `null`. Without the flag, the JSONL file is not opened and the existing sample behavior is retained. No image extraction, CUDA copy, tracker decision, metadata value, or pipeline link was changed.

The diagnostic build succeeded against DeepStream 9.1.0, CUDA 13.2, TensorRT 10.16 in the installed development image `nvcr.io/nvidia/deepstream:9.1-triton-multiarch` (image digest `sha256:fd31f5b44ababdbdee8cd397a375e888191b49e402ac237254a4cdc239130f5b`). The tested application ran in the pinned DeepStream 9.1 runtime image `nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f`. The binary's shared-library check found no unresolved dependencies.

## Resolved NVIDIA sample configuration

Input configuration: NVIDIA's `dstest2_config.yml`, plus its bundled primary and two secondary GIE configuration files. The primary is TrafficCamNet; the secondary components are VehicleMake and VehicleTypes. All three reported successful model load. Their TensorRT engine caches were absent/unusable in the disposable runtime, so DeepStream rebuilt the engines from the bundled ONNX files in that container; no host model files were changed.

The active tracker stanza resolves to:

- Tracker: `nvtracker`
- Low-level library: `/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so`
- Low-level profile: `/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml`
- Profile SHA-256: `383002ab8628203a6921616adf46c371e261b9a76509943e4b61657f9102e86c`
- Tracker dimensions: 960×544; GPU ID 0
- `nvstreammux` output: 1920×1080

The log contains both `With tracker` and `[NvMultiObjectTracker] Initialized`; the selected low-level library was loaded. The official sample reached stream EOS and logged tracker deinitialization.

## Run and evidence

One run used only the bundled `sample_720p.h264`, inside a Docker container with `--network none`; no RTSP source was opened. The run was capped at 240 seconds, completed normally, and took 150 seconds wall time including TensorRT engine initialization. The command was:

```bash
timeout --signal=INT --kill-after=10s 240s docker run --rm --pull=never \
  --network none --log-driver=none --gpus device=0 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics,display \
  -e DISPLAY="$DISPLAY" -e XAUTHORITY=/tmp/deepstream-stage2a.Xauthority \
  -e GST_DEBUG=2 -e GST_DEBUG_NO_COLOR=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$XAUTHORITY:/tmp/deepstream-stage2a.Xauthority:ro" \
  -v "$PWD/.runtime/deepstream91-stage2a-20261023-r1:/evidence:rw" \
  --workdir /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-test2 \
  --entrypoint /evidence/build/deepstream-test2-app-diag \
  nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f \
  dstest2_config.yml --metadata-jsonl /evidence/tracking_observations.jsonl
```

Evidence is under `.runtime/deepstream91-stage2a-20261023-r1/`:

- [tracking_observations.jsonl](../.runtime/deepstream91-stage2a-20261023-r1/tracking_observations.jsonl) — 29,704 rows, SHA-256 `551856186a65d2f31970e3d963ac15fa2704747ff165b550a57598af76641bae`
- [analysis_summary.json](../.runtime/deepstream91-stage2a-20261023-r1/analysis_summary.json) — per-ID and aggregate frame-number statistics
- [pipeline.log](../.runtime/deepstream91-stage2a-20261023-r1/pipeline.log)
- [gpu-samples.csv](../.runtime/deepstream91-stage2a-20261023-r1/gpu-samples.csv) and [gpu-baseline.csv](../.runtime/deepstream91-stage2a-20261023-r1/gpu-baseline.csv)
- [run.status](../.runtime/deepstream91-stage2a-20261023-r1/run.status), start/finish timestamps, and build provenance under `build/`

## Metadata results

| Check | Result |
|---|---:|
| JSONL observations | 29,704 |
| Malformed JSON or missing required fields | 0 |
| Source IDs | `{0}` (single bundled source) |
| Valid tracked observations | 29,704 |
| Untracked observations (`UNTRACKED_OBJECT_ID`) | 0 |
| Unique NvDCF IDs | 437 |
| Duplicate `(source_id, frame_num, object_id)` observations | 0 |
| Tracked-flag/ID-sentinel disagreements | 0 |
| Positive finite bounding boxes | 29,704 / 29,704 |
| Boxes outside 1920×1080 mux bounds | 0 |
| Person-class observations (class ID 2) | 6,222 |
| Vehicle class 0 / two-wheeler class 1 observations | 23,084 / 398 |

Frame-number continuity is measured between successive observations belonging to the same `(source_id, object_id)`. There were 29,267 such pairs; 27,350 had adjacent frame numbers, a 93.45% adjacent-pair ratio. 411 of 437 IDs had at least one adjacent-frame pair. There were 1,917 non-adjacent gaps, with up to 50 missing frame numbers in one gap. This is metadata continuity only; it is not an identity-accuracy score.

Per-ID observed frame-span was: minimum 1, median 57, 95th percentile 346, maximum 1,439 frames. Exact seconds are not reported: the JSONL intentionally records frame numbers but not PTS, and `ffprobe` on the raw H.264 sample reports `avg_frame_rate=25/1` and `r_frame_rate=60/1`. The input is 1280×720 and contains 1,442 decoded frames, but the conflicting rate fields do not support a precise frame-to-wall-time conversion here. `tracker_confidence` is preserved as the raw metadata field; it is not interpreted as an identity probability or accuracy measure.

Between adjacent observations for the same ID, bounding-box center displacement had median 1.86 px, p95 22.88 px, and maximum 321.43 px. These are observed metadata movements, not a motion-accuracy evaluation.

## Runtime, warnings, and cleanup

GPU preflight was RTX 3060, 12,288 MiB total, 2,307 MiB used (9,981 MiB available), 0% utilization, 44°C; the GPU lock was free. During 133 one-second samples, device-wide GPU utilization peaked at 86% (mean 34.3%), used VRAM peaked at 2,848 MiB (mean 2,661 MiB), and temperature peaked at 65°C. GPU use is device-wide and includes unrelated pre-existing STT and RustDesk processes; neither was stopped. After the run, GPU usage returned to 2,305 MiB at 0% utilization and 44°C.

The application exited 0. `nvstreammux` handled EOS for source 0; the log then recorded `End of stream`, `Returned, stopping playback`, `Deleting pipeline`, and `[NvMultiObjectTracker] De-initialized`. No `ERROR` records were present. There were no tracker/NvDCF warnings. General warnings included unavailable optional audio plugins, V4L2 capability probing, and engine-cache deserialization followed by successful engine rebuilds. The display path printed repeated `MESA: error: Failed to attach to x11 shm`; visual review is therefore **unavailable** and was not used as evidence.

The disposable container exited and was removed, no diagnostic application process remained, the shared GPU lock was released, and the two pre-existing AMC containers remained running. No camera, RTSP source, production service, or host model artifact was changed.

## Limitations

- This confirms that official DeepStream 9.1 test2 and NvDCF emitted valid, temporally recurring numeric IDs and boxes for the bundled sample.
- Continuity is calculated from `source_id` and `frame_num`; no source PTS was emitted by this requested schema.
- No valid display screenshot was captured because of the Mesa/X11 issue.
- No ground-truth labels were available. Do not interpret these IDs as proof that one ID corresponds to one real-world individual, or as tracker accuracy, ID-switch rate, MOTA, or IDF1.
- No Stage 3 work was started.
