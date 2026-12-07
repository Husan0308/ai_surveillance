# Six-camera daily operation

Run as the existing Ubuntu desktop user. These commands use the validated
DeepStream 9.1 viewer, PeopleNet 2.6.3 FP16 batch-6 engine, stock NvDCF,
camera configuration, credential resolver and main PySide6 Camera Wall.

Start:

```bash
bash /home/apsidal/ai_surveillance-gate3j/scripts/six_camera_live/monitor.sh start
```

The start command runs the idempotent rebuild helper before opening cameras. If
the staged viewer hash already matches the manifest, this is a quick no-op. On
a fresh checkout it makes a clean build from the preserved v1 source under
`.runtime`, using the local DeepStream 9.1 build image, and updates only the
staged viewer hash. It refuses to overwrite a different v2 candidate. The
prior 800-second exit came from a stale native object file that still contained
an 800-second alarm; the clean rebuild removes that stale object and verifies
the alarm symbol is absent before pinning the new candidate. The accepted
detector/model settings, camera config, and production asset manifest are not
changed by this step.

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

The start command verifies the pinned viewer SHA256 and the launcher verifies
the batch-6 engine SHA256, camera ownership and current runtime preflight. No
600-second test timer is used in daily mode. Startup still requires all six
source FPS streams to become ready within 120 seconds; later lost/stale source
progress stops monitoring rather than reporting a false healthy state. No
automatic restart or login/boot service is installed; start this command for
each operating session and use `stop` for an intentional shutdown.

Keep these existing production inputs in place:

- `.runtime/full-stack-venv/` (supported PySide6 environment)
- `.runtime/six-camera-person-filter-v2/sources/apps/sample_apps/deepstream-app/deepstream-app` (clean-built person-filter viewer; hash pinned in `config/runtime-manifest.json`)
- `.runtime/six-source-recorded-validation-20261024-r1/` (model/engine/labels)
- `.runtime/cam-all-live-fontfix-20261026-r1/infer_config.txt` (model mount paths)
- `config/cameras.yaml` and its existing protected credential source

The existing Docker bridge and host firewall are preserved. The bridge does not
claim camera-only egress isolation. The start command needs the operator's X11
session; it defaults an unset DISPLAY to `:0` and reuses the user's private GDM
Xauthority when available. It does not change X11 permissions or start API, ML,
AMC, STT or other services. The main window's API/ML status headers can therefore
remain unavailable independently of native detection/tracking video.

The 2026-10-30 acceptance report covers the previous viewer, not the current staged candidate. The historical production acceptance record is in
[deepstream91_production_acceptance_20261030.md](deepstream91_production_acceptance_20261030.md).
Core camera operation is accepted from the bounded production smoke test. Visual
evidence and overlay acceptance remain separately scoped as documented there.

The daily release is described by `config/runtime-manifest.json`. Its
`staged_unvalidated` status must not be promoted until current six-camera,
tracking, overlay, reconnect and soak evidence is recorded. The runtime
monitor runs until the operator stops it; it may stop early only when its
fail-closed source-health checks detect genuinely stale/missing camera progress.
Fix7C is a separate historical validation profile.
