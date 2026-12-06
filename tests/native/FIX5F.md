# Fix 5F synthetic plugin integration test

This test is prepared but **must not be run without separate operator authorization**.
It uses generated NV12 buffers from six `appsrc` elements, converts them to NVMM,
then runs the real DeepStream 9.1 `nvstreammux`, PeopleNet `nvinfer`, NvDCF
`nvtracker`, and `fakesink`. It has no camera, NVR, RTSP, recording, or external
network input.

`fix5_plugin_pipeline_test.c` includes the isolated Fix 5E
`six_live_monitor.c` and attaches its actual lineage and metadata probes at the
synthetic source output and the mux, PGIE, and tracker output pads. The test
forces a pre-mux tokenized buffer to remain held across synthetic generation
changes 0→1→2, then releases it. It also injects missing, malformed, duplicate,
and wrong-source token cases after the candidate source probe. A separate
read-only audit on each mux request pad records token acceptance/rejection
before NVIDIA metadata transformation; output-pad audits then record mux,
PGIE, and NvDCF outcomes by source and generation. The test exits
nonzero on metadata loss, incorrect source/pad mapping, false progress,
timeout, bus error, or incomplete NULL transition. It does not verify that a
real RTSP decoder/source-bin NULL transition drains decoder buffers.

## Inputs

- Candidate source and binary:
  `.runtime/deepstream-fix5-generation-20261031/`
- PeopleNet engine:
  `.runtime/six-source-recorded-validation-20261024-r1/engine-cache/resnet34_peoplenet.onnx_b6_gpu0_fp16.engine`
  SHA256 `3b75d51182b9f4679c328ac339e5d063dde681874f83e388792a933f34e9e3d2`
- PeopleNet config:
  `.runtime/cam-all-live-fontfix-20261026-r1/infer_config.txt`
- NvDCF config: the pinned DeepStream 9.1 SDK sample
  `config_tracker_NvDCF_perf.yml`, matching the production live config builder.
- SDK image:
  `nvcr.io/nvidia/deepstream@sha256:fd31f5b44ababdbdee8cd397a375e888191b49e402ac237254a4cdc239130f5b`
- The app uses the legacy mux implementation selected by the production
  configuration when `USE_NEW_NVSTREAMMUX` is unset.
- Synthetic test executable SHA256: `3b06b5eda20fb3bb21bd31c7bae3b199b3b56aa312fd4d5a835c3361798dacf5`
- Synthetic test executable Build ID: `b0d942aa444a2bfaa7626ae6ab793b789dd8fac8`

## Compile-only command (no GPU access)

From the project root, inside the pinned SDK image with the repository mounted
read-only at `/workspace` and only the candidate `review` directory mounted
writable at `/out`:

```bash
make -C /workspace/.runtime/deepstream-fix5-generation-20261031/sources/apps/sample_apps/deepstream-app \
  -f /workspace/tests/native/fix5_plugin_pipeline_test.mk \
  CUDA_VER=13.2 NVDS_VERSION=9.1 \
  FIX5_ROOT=/workspace FIX5_OUT=/out/fix5_plugin_pipeline_test \
  fix5_plugin_pipeline_test
```

## Authorized execution command

After separate authorization only, run the guarded host wrapper below. It
rechecks candidate/config/image identities, requires at least 8 GiB free on
GPU 0 and no active GPU compute process, rejects existing labelled test
containers, and records private JSONL/log evidence. The current observed GPU
users are STT and RustDesk; the wrapper fails closed while either is active and
never stops them.

The wrapper uses exactly one GPU, `--network none`, read-only source/model
mounts (only the ONNX/engine directory and detector-label directory are
mounted; no model-run outputs, videos, screenshots, or logs), an 8 GiB
container RAM limit, and a total 120-second cap including
preflight and exact-owned cleanup. The native test budget is 60 seconds; an
in-container GNU timeout provides an independent 65+5 second safeguard if the
host wrapper exits. Startup is capped at 20 seconds, and host cleanup begins
after that inner deadline with reserved time inside the 120-second outer limit.

```bash
.runtime/full-stack-venv/bin/python -B \
  scripts/six_camera_live/run_fix5f_plugin_test.py \
  --operator-authorized-gpu-test
```

The CLI flag is a second execution latch, not a substitute for explicit
operator authorization in the conversation. If the test is authorized, the
wrapper inspects state before removing the exact randomly named container only
after its run label matches. It never cleans up by image name. This command is
not approved for execution until the operator separately authorizes Fix 5F.
