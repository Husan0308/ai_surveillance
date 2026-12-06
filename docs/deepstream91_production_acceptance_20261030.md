# DeepStream 9.1 six-camera production acceptance

Date: 2026-10-30

Status: **CORE PRODUCTION OPERATION ACCEPTED**

Full visual and overlay evidence: **PARTIAL**

## Accepted production identity

- Viewer: `.runtime/deepstream-rtsp-pause-suppression-reporting-20261030-r1/sources/apps/sample_apps/deepstream-app/deepstream-app`
- Viewer SHA256: `2602a28a191e3b8671e5e9e4d4fda1fc98d428b70b2d4235bfea8684c269483e`
- Launcher: `scripts/six_camera_live/monitor.sh`
- Launcher SHA256: `fab0c7339ae627cd84cc6aa1b44e0b8919661767d04cfb72d5eafa2d551f0585`
- Rollback viewer SHA256: `900f490ae1ed66a8a1f8e8b801e858ec7976fe09fd0b40f2f8f6d61dfaf90004`

The production viewer and launcher were re-hashed after the smoke test and
remain at the accepted identities above. No rollback or further promotion was
performed.

## Core functionality observed in the production smoke test

One authorized run through the normal `monitor.sh` path completed in 98.116
seconds, within its 120-second total limit. All six sources progressed at about
20 FPS, the API reported fresh monitoring, ML analytics reached six-camera
`READY`, and the main Qt grid showed six labeled camera tiles. PeopleNet and
NvDCF were enabled in the existing single pipeline.

CAM-04 fullscreen delivered and presented 135 correlated 1920×1080 frames.
The sampled Qt presentation history advanced from source frame number 47 to 196
and from PTS 2.549 s to 9.996 s. The source identity was `source_id=3`,
selection generation 1, with `gst_buffer_pts_exact` correlation. These results
establish fullscreen video progression and frame identity for that run.

Shutdown evidence showed one shutdown PAUSE request suppressed and one TEARDOWN
forwarded for each of CAM-01 through CAM-06. `GST_STATE_NULL` completed; native,
container, Docker-run and launcher exit codes were all 0. Cleanup predicates
passed with no owned RTSP sessions, containers, locks, preview slots or
telemetry IPC left behind. Total elapsed time was 98.116 seconds.

## Visual and overlay evidence

The genuine Qt grid capture is
`.runtime/fullscreen-sequence-20261030T171058Z-CxOWTX/wall.png`. Its JSONL record
is
`.runtime/fullscreen-sequence-20261030T171058Z-CxOWTX/fullscreen-sequence.jsonl`.
The capture is a direct Qt widget capture of the 3×2 wall. It shows the six
camera labels mapped to source IDs 0–5 and visible imagery in each tile.
CAM-05 was nonblack in this capture: 3,108 sampled points, mean luma 111.418,
and 2,361 distinct sampled colors at mosaic publication sequence 4. This is one
pixel observation; it does not prove independent CAM-05 pixel progression in
later Qt paints.

No fullscreen screenshot was saved for the latest CAM-04 selection because the
previous verifier required a matching Person metadata row before writing the
screenshot. No class-0 Person metadata was observed in that 135-frame window.
Accordingly, the latest-run outcomes are:

- Fullscreen video presentation: **PASS**.
- Source-frame identity and PTS progression: **PASS**.
- Person metadata observed in CAM-04 fullscreen: **NOT OBSERVED**.
- Person-box alignment and NvDCF ID alignment in CAM-04 fullscreen: **NOT OBSERVED**.

This absence does not invalidate the observed video presentation and does not
prove that no person was physically present outside the sampled metadata.

### Historical overlay evidence, kept separate

An earlier live fullscreen validation retained
`.runtime/fullscreen-object-order-live-20261028-zRKlXI/fullscreen-sequence.jsonl`
and six screenshots named `fullscreen-CAM-01.png` through `fullscreen-CAM-06.png`
in the same directory. Its exact scope was reported as follows: CAM-01 through
CAM-05 passed visual fullscreen metadata-isolation checks. For CAM-06, source
identity and displayed tracking-ID metadata matched, but the observed PGIE
result placed a Person box on a chair/workstation and missed the seated person;
that CAM-06 box was not accepted as aligned. These are historical observations
from that earlier run, not Person-overlay evidence from the 2026-10-30 smoke
test.

## Confirmed verifier and preflight corrections

The offline verifier now reports fullscreen video, frame identity, Person
observation, box alignment and tracking-ID alignment as separate results. It
captures a Qt fullscreen screenshot when the video frame and source identity
are valid even if no Person metadata is present. Person-box and ID status stay
`NOT_OBSERVED` without a matching Person row. The verifier still requires the
selected source ID, exact frame identity and PTS correlation, generation,
1920×1080 geometry, Qt paint acknowledgment and two distinct advancing frames.
A frozen image still fails motion confirmation.

The TCP/554 preflight checker uses the valid `ss` filter expression
`( dport = :554 )` as a separate argv element and fails closed on command
failure, stderr, malformed rows or a result whose peer port is not 554. The
checker reported zero sessions in its read-only verification. Its CPU tests
cover empty and active results, command failure and malformed output.

Focused tests: **48 passed** using `QT_QPA_PLATFORM=offscreen`. Python
compilation and `git diff --check` passed. The fullscreen Qt tests do not record
paint acknowledgments under the ambient xcb test invocation in this headless
test context; the offscreen Qt event loop does. This is a test-environment
limitation, not evidence of a production display failure.

## Residual risks and severity

These items are open observations or evidence opportunities. None is a
confirmed active failure in the accepted smoke test:

- **Evidence gap:** the earlier CAM-05 black initial frame remains unexplained;
  subsequent nonblack rendering was observed.
- **Evidence gap:** independent CAM-05 pixel progression over later Qt-painted
  frames is unverified.
- **Evidence gap:** CAM-04 had no Person metadata in the latest run, so its
  latest-run box and ID alignment are not observed.
- **Hardening opportunity:** fullscreen request ownership and stale-request
  lifecycle could be made more explicit.
- **Test-environment limitation:** fullscreen paint acknowledgment tests need
  the offscreen Qt platform in this environment; ambient xcb did not deliver
  those paint acknowledgments.
- **Reliability limitation:** one or more graceful shutdowns do not establish
  long-term shutdown reliability.

The production smoke test does not require another physical run for the core
streaming, readiness, grid, CAM-04 video, shutdown or cleanup results already
observed. A future bounded run is optional unless live evidence is specifically
needed for successive CAM-05 Qt pixels or for Person-box/ID alignment while a
person is visible.

## Rollback artifacts and procedure

The pre-promotion script, viewer, inference config and checksums are retained
under `.runtime/final-release-gate-prep-20261030-r1/`. Its `SHA256SUMS` manifest
verified successfully. The exact pre-promotion launcher is
`monitor.sh.production-original` (SHA256
`3670080a19fcb4d0d31e6f80bea22168d65a9d29701cd4126d4a09ecd6e345de`); the
rollback viewer is retained as `production-viewer.original` and at its original
runtime path. The reversible launcher patch is `rollback.patch`.

Rollback has **not** been executed. If separately authorized, from the
repository root the prepared patch can be checked and applied with:

```bash
(cd scripts/six_camera_live && \
  patch --dry-run -p0 < ../../.runtime/final-release-gate-prep-20261030-r1/rollback.patch)
(cd scripts/six_camera_live && \
  patch -p0 < ../../.runtime/final-release-gate-prep-20261030-r1/rollback.patch)
sha256sum scripts/six_camera_live/monitor.sh
```

The expected restored `monitor.sh` SHA256 is
`3670080a19fcb4d0d31e6f80bea22168d65a9d29701cd4126d4a09ecd6e345de`. The
rollback changes the launcher back to the previous viewer and removes the
telemetry-publication and shutdown-PAUSE opt-ins. Do not run this procedure
without separate rollback authorization.

## Production smoke-test evidence

- Run log: `.runtime/post-promotion-smoke-20261030-ZOuzmM/monitor.log`
- Timing and exit: `.runtime/post-promotion-smoke-20261030-ZOuzmM/timing.txt`
- Read-only preflight record: `.runtime/post-promotion-smoke-20261030-ZOuzmM/preflight.txt`
- Qt grid screenshot and sequence records: `.runtime/fullscreen-sequence-20261030T171058Z-CxOWTX/`
- RTSP PAUSE/TEARDOWN counters: `.runtime/six-live-rtsp-pause-reports/six-live-rtsp-pause-1793380356372972062-2141960-22c52553.json`
