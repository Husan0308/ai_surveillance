# Six-Camera DeepStream 9.1 Person Viewer

The supported daily application uses one DeepStream pipeline for six RTSP cameras, NVIDIA hardware decoding, PeopleNet person detection, and camera-local NvDCF tracking IDs. The existing Qt application displays a 3×2 Camera Wall and per-camera fullscreen views.

## Daily operation

Start the foreground application from the desktop session:

```bash
bash scripts/six_camera_live/monitor.sh start
```

Stop it from another terminal as the same user:

```bash
bash scripts/six_camera_live/monitor.sh stop
```

The fixed mapping is CAM-01→101, CAM-02→201, CAM-03→301, CAM-04→601, CAM-05→501, CAM-06→401. Credentials are resolved from protected local configuration and are not documented or stored here.

Daily operation has no 13-hour timeout. The launcher verifies the pinned production viewer, owns one DeepStream container and the camera locks, checks progress/resource conditions, and performs bounded shutdown and exact-container cleanup. It does not record video or automatically restart the application.

## Detection and presentation

PeopleNet filtering and native metadata provide person boxes and local NvDCF IDs. IDs are camera-local tracker identities; they do not identify the same person across cameras. Qt preview and native per-source stage progress are separate evidence. Mosaic IPC v4 does not prove exact source-frame-to-tile pixel identity.

## Isolated validation

These are distinct opt-in tools and do not change normal startup:

- `scripts/six_camera_live/validate_18m.py start` — the existing 18-minute acceptance procedure.
- `scripts/six_camera_live/validate_18m.py start --short-live-300s` — the explicitly labeled short validation mode.
- `bash scripts/six_camera_live/soak_13h.sh start --fix7c` — isolated endurance validation.

Do not use these validation commands as a daily launcher. A successful offline check does not authorize camera access or establish live acceptance.
