# Current Runtime Boundaries

Status: six-camera person-detection application; offline source review updated 2026-11-10.

## Supported daily application

The only supported daily startup is:

```bash
bash scripts/six_camera_live/monitor.sh start
```

The foreground monitor selects the pinned production DeepStream viewer, starts the existing `services.gpu.runtime.live_launcher`, owns the six RTSP sources and child Camera Wall, and performs bounded shutdown and exact resource cleanup. `monitor.sh stop` requests an orderly stop from the same user account.

## Runtime dependency graph

```text
monitor.sh
  -> services.gpu.runtime.live_launcher
      -> validated six-camera configuration and source-ownership locks
      -> one owned DeepStream 9.1 container
          -> RTSP sources -> hardware decode -> nvstreammux
          -> PeopleNet (Person class) -> stock NvDCF -> native OSD
          -> mosaic/telemetry/tracked-object IPC
      -> services.frontend.app.main / CameraWall
          -> six cards, fullscreen, local NvDCF IDs, paint/freshness evidence
```

The fixed camera order is CAM-01..CAM-06 with NVR channels 101, 201, 301, 601, 501, 401. Camera/source identity and frame/PTS checks are part of the retained metadata path. Mosaic IPC v4 reports composite freshness but does not establish exact per-tile source-frame identity.

## Retained shared boundaries

- `services/shared/camera_config.py`: camera configuration and credential resolution.
- `services/shared/credential_redaction.py`: redact credentials and RTSP endpoints before diagnostics.
- `services/shared/source_ownership.py`: per-camera ownership locks.
- `services/gpu/runtime/live_config.py`, `live_health.py`, and `live_launcher.py`: validated configuration, progress guards, process/container ownership, resource checks and cleanup.
- `services/camera_v11/*_ipc_v1.py` and `services/gpu/runtime/mosaic_preview/`: native-to-host contracts required by the daily viewer and its validators.
- `services/frontend/app/`: the single Qt Camera Wall implementation.

The API and ML service entry points are retained as health adapters used by deployment checks; their removed video, analytics, identity, and room-pair paths are not supported features.

## Isolated validation tools

`scripts/six_camera_live/validate_18m.py` and `scripts/six_camera_live/soak_13h.sh` are opt-in validation procedures. They are not imported by or started from normal daily operation. They retain separate duration, telemetry, resource, protected-service, and cleanup contracts. Their commands require separate operational authorization and are not run by this documentation.

Legacy YOLO, MV3DT, calibration, mapping, face/enrollment, cross-camera identity, and duplicate camera-processing source workflows were decommissioned from the active tree. Historical audit documents, private runtime evidence, model assets, and protected configuration were preserved. The historical rollback record remains available at [the source commit's cleanup audit](https://github.com/Husan0308/ai_surveillance/blob/5587fd9bfe1351b05598ea1760093f5c356237d3/docs/cleanup_audit_20261110.md).
