# DeepStream 9.1 Stage 1: Official Detection Baseline

## Scope

This is an isolated, single-stream detection baseline using NVIDIA's installed
DeepStream 9.1 sample application, bundled detector, and bundled H.264 sample.
It does not replace or modify the existing six-camera application. No RTSP
camera, tracker, custom parser, custom frame-copy path, or production service
was used.

## Repository protection

- Branch at inspection: `backup/ai-surveillance-20261013`.
- Existing modified tracked files and untracked dependencies were preserved.
- No reset, clean, staging, commit, or production configuration change was made.
- The existing NvDCF profile discrepancy was not changed in Stage 1.

## Pinned runtime and official components

The run used the locally available image pinned by
`config/deepstream-platform.json`:

- DeepStream SDK: `9.1.0`.
- Image: `nvcr.io/nvidia/deepstream@sha256:10eca409b3894e91c1bac915c9f1346307e56695e552487cbe8cf2f58a3f998f`.
- Official executable: `/usr/bin/deepstream-test1-app`.
- Official application source in the image:
  `/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-test1/deepstream_test1_app.c`.
- Official application configuration:
  `.../deepstream-test1/dstest1_config.yml`.
- Official primary detector configuration:
  `.../deepstream-test1/dstest1_pgie_config.yml`.
- Official input: `/opt/nvidia/deepstream/deepstream/samples/streams/sample_720p.h264`.
- Official detector: TrafficCamNet, ONNX at
  `/opt/nvidia/deepstream/deepstream/samples/models/Primary_Detector/resnet18_trafficcamnet_pruned.onnx`.
- Official labels: `.../Primary_Detector/labels.txt`.

Preflight SHA-256 values from the pinned image:

| Asset | SHA-256 |
|---|---|
| `sample_720p.h264` | `5f29353a6ec4727bd49fb523efc207d643e6638f4e5c56f060e1b61291aa6ea2` |
| `dstest1_config.yml` | `26955b1c7b705618dcc365edf3f28df6b5a93dcc20b6b033e30aab5324ef2d60` |
| `dstest1_pgie_config.yml` | `005724fc20693bee5a8586dc5c3c56f9954da7110c19369154e7a2b75177627d` |
| `resnet18_trafficcamnet_pruned.onnx` | `d92f97bd840b68850a33c83e480fc6bd83b3097ff4cb517e0ea12671046bab7d` |
| `labels.txt` | `b8fc01e784d4b3e2f0c9daf5c96da4c41afe0895b3143cb4243c631aea8851a2` |

The application config selects the bundled 720p H.264 file, `nvstreammux`
batch size 1, 1920x1080 mux output, and the official PGIE YAML. The PGIE uses
the TrafficCamNet ONNX, FP16 TensorRT mode, batch size 1, four classes, and
the sample's own thresholds and clustering settings. No project thresholds
were applied.

## Official pipeline architecture inspected

The installed `deepstream-test1` source constructs the single-file path:

```text
filesrc → h264parse → nvv4l2decoder → nvstreammux → nvinfer
        → nvvideoconvert → nvdsosd → nveglglessink
```

The test1 probe reads `NvDsBatchMeta` and each frame's object metadata after
inference, counts the four TrafficCamNet classes, and the OSD draws the
metadata-provided boxes and labels. The tested sample included the `Person`
class. `nvstreammux` was configured for one input, so its batch contained one
source frame.

Other official examples inspected inside the same image:

- `deepstream-test2` inserts NVIDIA `nvtracker` after PGIE and before its
  secondary inference elements. Its source reads tracker library/config and
  dimensions from the sample configuration. This is the next official sample
  to evaluate for Stage 2; it was not run here.
- `deepstream-test3` demonstrates dynamic source bins, mux request pads,
  batched inference, tiling, conversion and OSD for multiple streams.
- `deepstream-app` is NVIDIA's configuration-driven reference application for
  source groups and processing/output components. It remains a separate
  application, not a replacement installed or configured by this stage.

These inspected implementations correspond to the pinned SDK files under
`/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/` in the image.
Version-pinned source references: [DeepStream 9.1 sample applications](https://github.com/NVIDIA/DeepStream/tree/v9.1.0/src/apps/sample_apps)
and [DeepStream 9.1 nvstreammux documentation](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_plugin_gst-nvstreammux2.html).

## Reproducible launcher

Added `scripts/deepstream91_stage1/run_official_sample.sh`. It uses the pinned
image and NVIDIA's in-image executable/configuration directly; it does not
copy or rewrite NVIDIA application code or configuration.

```bash
# Static assets, image pin, and resource preflight; no pipeline is started.
bash scripts/deepstream91_stage1/run_official_sample.sh --preflight

# Execute the official bundled-video detection sample and show its window on
# DISPLAY=:0. No network is available to the disposable container.
bash scripts/deepstream91_stage1/run_official_sample.sh --run
```

The `--run` mode requires a free shared GPU validation lock, at least 6 GiB
free VRAM, GPU utilization below 70%, temperature below 80 C, and the host X11
display/authentication socket. The container uses `--network none`, an
automatic 120-second cap, temporary lifetime (`--rm`), and no host networking
or IPC. It writes private evidence under a unique `.runtime/deepstream91-stage1-*`
directory. Its TensorRT engine is generated from the official ONNX on first
use inside the disposable container and is not copied into the repository.

## Commands actually executed

- `bash -n scripts/deepstream91_stage1/run_official_sample.sh` — passed.
- `bash scripts/deepstream91_stage1/run_official_sample.sh --preflight` —
  passed before and after the run.
- `bash scripts/deepstream91_stage1/run_official_sample.sh --run` — completed
  once, with exit code 0.
- Read-only `gst-launch-1.0` parsing of the bundled H.264 confirmed 1280x720,
  30/1 fps. No additional camera or inference pipeline was started.

## Run evidence and measured result

Evidence directory:
`.runtime/deepstream91-stage1-20261023T125745Z/`

- `pipeline.log`: official test1 output, metadata probe, warnings and EOS.
- `gpu-samples.csv`: one-second GPU telemetry samples.
- `gpu-baseline.csv`: pre-run GPU row.
- `official-assets.sha256`: pinned sample/config/model hashes.
- `image-pin.txt`: image identity.
- `result.txt`: `pipeline_exit_code=0`.

Results from `pipeline.log`:

- 1,442 frame metadata records (`Frame Number` 0 through 1441).
- Person detections were reported on 1,441 of those records; total reported
  Person boxes: 7,388. The final record had zero objects.
- Vehicle detections were also reported. These are model outputs on NVIDIA's
  sample video, not validation against independent labels.
- The mux reported `Successfully handled EOS for source_id=0`; the application
  printed `End of stream`, `Returned, stopping playback`, and `Deleting
  pipeline`.
- TensorRT did not find a prebuilt engine in the disposable container, built
  one from the pinned official ONNX, and loaded the PGIE successfully.
- The sample's encoded caps were 1280x720 at 30/1. The display sink was
  synchronized to playback; observed application throughput was approximately
  30 fps including the sample playback interval. This is not a performance
  benchmark of the six-camera application.
- GPU telemetry: 2,311 MiB baseline, 2,672 MiB peak (about +361 MiB), 68% peak
  sampled GPU utilization, 60 C peak temperature. GPU utilization samples
  were collected once per second; the peak can miss shorter transients.
- No CUDA/TensorRT inference failure occurred. The expected missing-engine
  deserialize warning was followed by a successful engine build/load.

Display caveat: the official EGL window was launched on `DISPLAY=:0`, but the
log included a DRI3 warning and repeated `MESA: Failed to attach to x11 shm`
messages. The configured sink pipeline completed, but no screenshot was
captured; therefore visible rendering is not independently verified by saved
evidence. The window was for the recorded NVIDIA sample, not a live physical
camera.

The disposable container exited and was removed. Afterward the only listed
containers were the pre-existing AMC UI and service; GPU use returned to the
2,311 MiB baseline, and the shared validation lock was released.

## Differences from the existing application

| Stage 1 baseline | Existing project path |
|---|---|
| One bundled local sample | Six configured camera sources |
| NVIDIA TrafficCamNet | Accepted project YOLO26m |
| NVIDIA test1 PGIE metadata probe/OSD | Existing project metadata, UI, and validation code |
| No tracker | Existing NvDCF profile selection |
| No ReID or Global ID | Experimental OSNet/identity path remains untouched |
| Official `nveglglessink` window | Existing six-camera preview/UI |

This baseline proves that the pinned DeepStream runtime can decode a local
H.264 sample, batch it through `nvstreammux`, run NVIDIA TensorRT inference,
produce object metadata, and reach clean EOS. It does not validate YOLO26m,
NvDCF, camera feeds, six-camera throughput, or production readiness.

## Eventual replacement opportunities

If later stages justify migration, the official `nvstreammux`, `nvinfer`,
`nvtracker`, `nvmultistreamtiler`, `nvvideoconvert`, `nvdsosd`, and NVIDIA
metadata structures should remain the video-processing building blocks.
Custom application logic should be limited to source configuration, business
decisions, and UI integration where an official plugin has no equivalent.
This stage makes no migration or replacement.

## Next step

Evaluate the official `deepstream-test2` detector-plus-`nvtracker` sample and
its pinned tracker configuration in a separate offline stage. First compare
its stock profile with the repository's stable-person profile; do not change
the repository's current NvDCF selection based on this detection-only run.

## Official references

- [DeepStream 9.1 installation guide](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_Installation.html)
- [DeepStream 9.1 Gst-nvstreammux](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_plugin_gst-nvstreammux2.html)
- [DeepStream 9.1 Gst-nvinfer](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_plugin_gst-nvinfer.html)
- [DeepStream 9.1 Gst-nvtracker](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_plugin_gst-nvtracker.html)
- [DeepStream 9.1 sample application sources](https://github.com/NVIDIA/DeepStream/tree/v9.1.0/src/apps/sample_apps)
