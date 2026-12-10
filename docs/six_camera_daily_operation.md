# Six-camera daily operation

Run as the existing Ubuntu desktop user. These commands use the local,
SHA-pinned six-camera person-filter viewer candidate, the PeopleNet 2.6.3 FP16
batch-6 engine, stock NvDCF, camera configuration, credential resolver and
main PySide6 Camera Wall. The candidate applies source-specific empty-floor and
sofa false-person suppression before NvDCF; it does not change the detector
configuration or accepted asset manifest. The previously accepted viewer is
retained separately as the documented baseline/rollback artifact.

Start:

```bash
bash /home/apsidal/ai_surveillance-gate3j/scripts/six_camera_live/monitor.sh start
```

Stop from another terminal as the same user:

```bash
bash /home/apsidal/ai_surveillance-gate3j/scripts/six_camera_live/monitor.sh stop
```

Start runs in the foreground until stopped. Closing the Camera Wall or pressing
Ctrl+C also stops monitoring. Closing the owning terminal requests shutdown too.
The wrapper opens one native six-source pipeline and one mosaic-backed Camera
Wall. It neither starts the historical full stack nor opens per-camera preview
readers. It does not record camera footage.

Normal shutdown sends one SIGINT to NVIDIA's application and allows up to 15
seconds for EOS and pipeline teardown. Forced container removal is a fallback;
cleanup is bounded to 20 seconds. The stop command waits up to 25 seconds and
verifies the monitoring owner through the existing process lock and process
start identity. Use the stop command rather than killing the launcher.

The start command verifies the local person-filter viewer SHA256 and the
launcher verifies the batch-6 engine SHA256, camera ownership and current
runtime preflight. No
600-second test timer is used in daily mode. Startup still requires all six
source FPS streams to become ready within 120 seconds; later lost/stale source
progress stops monitoring. No automatic restart or login/boot service is installed.

Keep these existing production inputs in place:

- `.runtime/full-stack-venv/` (supported PySide6 environment)
- `.runtime/six-camera-person-filter-v1/sources/apps/sample_apps/deepstream-app/deepstream-app` (daily monitor candidate, SHA256 `a145783ea643207196bfade652570ec0f034620d232cd87a87ef87f11f5a9cb6`)
- `.runtime/six-camera-person-filter-v1/CANDIDATE.json` (candidate purpose and base/config/engine hashes)
- `.runtime/deepstream-rtsp-pause-suppression-reporting-20261030-r1/sources/apps/sample_apps/deepstream-app/deepstream-app` (accepted baseline viewer, SHA256 `2602a28a191e3b8671e5e9e4d4fda1fc98d428b70b2d4235bfea8684c269483e`)
- `.runtime/six-source-recorded-validation-20261024-r1/` (model/engine/labels)
- `.runtime/cam-all-live-fontfix-20261026-r1/infer_config.txt` (model mount paths)
- `config/cameras.yaml` and its existing protected credential source

The existing Docker bridge and host firewall are preserved. The bridge does not
claim camera-only egress isolation. The start command needs the operator's X11
session; it defaults an unset DISPLAY to `:0` and reuses the user's private GDM
Xauthority when available. It does not change X11 permissions or start API, ML,
AMC, STT or other services. The main window's API/ML status headers can therefore
remain unavailable independently of native detection/tracking video.

The final production acceptance record is in
[deepstream91_production_acceptance_20261030.md](deepstream91_production_acceptance_20261030.md).
Core camera operation is accepted from the bounded production smoke test. Visual
evidence and overlay acceptance remain separately scoped as documented there.
