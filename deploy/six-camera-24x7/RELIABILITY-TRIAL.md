# Controlled six-camera reliability trial — preparation only

No units are installed or started by this document. Deployment of the units and any physical camera use each require separate approval.

## Configuration under test

Use the current `monitor.sh`, SHA256 `57db7f418185c5f990e80d1b33564229d349af879b02728ef58bae1511f73309`, and its local person-filter viewer candidate, SHA256 `a145783ea643207196bfade652570ec0f034620d232cd87a87ef87f11f5a9cb6`. The candidate applies source-specific empty-floor/sofa suppression; it is not a detector/config/manifest promotion. The accepted baseline viewer remains separately available for rollback. The monitor keeps the 10 FPS publication cap and 40 ms mosaic reader polling configuration, not the unpromoted 12 FPS/10 ms polling experiment. The existing launcher enables ML telemetry and shutdown PAUSE suppression. Its six source IDs 0–5 map to CAM-01–CAM-06 and channels 101, 201, 301, 601, 501, 401 respectively. The batch-6 PeopleNet engine SHA256 remains `3b75d51182b9f4679c328ac339e5d063dde681874f83e388792a933f34e9e3d2`.

## Controlled deployment and rollback

Follow the exact staged unit installation and rollback commands in [README.md](README.md). Before starting the units, record the existing standalone API and ML process identities, start times, command lines, environment key names and health responses without exporting secrets. Confirm no preexisting units of the same name. Gracefully stop only those verified owners, confirm ports 8100 and 8101 are free, then start one ML unit and one API unit. Confirm loopback-only listeners, real HTTP health, and authentication behavior. Do not enable or start the monitor as part of backend migration. Keep the original commands and the prior viewer and script for rollback.

## Staged validation after approvals

1. **Backend-only:** verify API and ML `/health`, API-to-ML health, the expected offline/not-ready camera state, and no duplicate listeners. Exercise one controlled backend failure and recovery only under the deployment approval; observe the restart limit and journal. Do not expose the ports publicly.
2. **Session and ownership:** before camera authorization, verify the actual authenticated X11 display and Xauthority, Docker access, candidate hashes, engine, GPU free memory, no RTSP sessions, all locks, IPC ownership and no existing `ai-surveillance-six-live-` container. The staged guard refuses an orphan, including a stopped container; inspect and recover it manually rather than deleting it automatically. The staged health timer runs only while the user manager is alive.
3. **Short camera startup/stop:** after separate camera authorization, start the user monitor once. Establish all six source and tracker counters and ML readiness within the existing 120-second startup budget. Confirm the real Qt grid and telemetry. Stop with `systemctl --user stop ai-surveillance-monitor.service`, then check NULL, exact exit status, Docker removal, TCP/554, camera/monitor/IPC locks, telemetry invalidation and ML offline state. One short successful start does not prove 24-hour reliability.
4. **Recovery:** after a separate scope-specific authorization, exercise one controlled monitor failure and observe restart behavior, existing source ownership, and the three-start limit. Do not kill a container or unrelated service. If a launcher crash leaves an orphan, the guard must block restart; preserve the evidence and stop for manual review. This intentionally exercises a failure and must not be confused with the uninterrupted trial.
5. **24-hour wall-clock trial:** only after explicit 24-hour physical authorization, keep the authenticated graphical session available. Establish an independent user-manager deadline before starting the monitor so the stop begins at 23 hours 55 minutes, leaving five minutes for cleanup within the 24-hour wall-clock window:

   ```bash
   systemd-run --user --unit=ai-surveillance-trial-stop --on-active=23h55min \
     --timer-property=AccuracySec=1s /usr/bin/systemctl --user stop ai-surveillance-monitor.service
   systemctl --user start ai-surveillance-monitor.service
   ```

   These commands are for the future authorized trial only. Check that the timer was created and scheduled before starting cameras. Confirm the stop at the deadline, cancel the transient timer if the trial ends early, and verify cleanup. If the user manager or graphical session disappears, the timer and wall may stop; investigate any surviving container immediately. This is not proof of unattended operation across logout or reboot.

   Before starting the monitor, after creating the private evidence directory, a separately authorized operator can start the bounded, read-only sampler below. It collects one sample per minute, stops after 23h55m, caps its output at 8 MiB, and does not start or stop the pipeline. Its CPU figures are per-core percentages and may exceed 100%; the first sample and any changed process identity have no CPU rate. Missing Qt process data remains unknown. Stop the sampler and wait for its exit if the trial ends early.

   ```bash
   umask 077
   .runtime/full-stack-venv/bin/python -B deploy/six-camera-24x7/trial_sampler.py \
     --duration-seconds 86100 --interval-seconds 60 --output "$EVIDENCE_DIR/trial-samples.jsonl" &
   TRIAL_SAMPLER_PID=$!
   ```

## Evidence and acceptance

Create a private mode-0700 evidence directory before the trial. Record UTC start/end, monotonic elapsed time, hashes, approved scope, and baseline disk availability. Sample the staged health timer at its existing approximately 60-second cadence; retain its user journal records and monitor/service state transitions. A sample must show API and ML healthy, and, after the 120-second startup allowance, fresh telemetry and all-six readiness while monitoring is expected active. A missing sample or journal gap over 90 seconds is **unknown**, not healthy uptime. Health checks are snapshots and can miss short outages; retain unit restart counts and journal events as well.

The bounded sampler records GPU utilization and memory, the exact recognized owned container's Docker CPU/memory, monitor and Qt process CPU/RSS when identifiable, restart count, and individual source FPS and freshness. It re-resolves ownership on every sample and marks missing or ambiguous values unknown. It stores no RTSP URLs or tokens. Baseline free GPU memory must meet the launcher's 3,500 MiB startup check. Below that value during operation is a warning, not proof of GPU exhaustion; actual OOM, errors, or inability to maintain progress require investigation. A sustained source rate below 15 FPS for three consecutive one-minute observations is an investigation trigger, not a substitute for checking native counters. Sampling and journal retention must be sized and checked before the trial; stop or rotate private evidence before it exceeds the approved disk budget.

Acceptance requires six operational sources and fresh telemetry during the observed interval; no unexplained restart, stale camera, IPC publication error, OOM or repeated restart failure; stable memory and disk use; and successful graceful NULL/exit/cleanup. Report transient events, sampled gaps, missing data and any resource limits instead of converting them to PASS. Stop early on serious failure. A genuine 24-hour summary cannot assert continuous uptime from one-minute samples alone.

At the end, export the private health journal as JSON lines and run the offline summary tool:

```bash
journalctl --user -u ai-surveillance-health.service --since "@$TRIAL_START_EPOCH" --until "@$TRIAL_END_EPOCH" -o json > "$EVIDENCE_DIR/health-journal.jsonl"
.runtime/full-stack-venv/bin/python -B deploy/six-camera-24x7/reliability_summary.py \
  "$EVIDENCE_DIR/health-journal.jsonl" --start-us "$TRIAL_START_US" --end-us "$TRIAL_END_US" \
  --samples-jsonl "$EVIDENCE_DIR/trial-samples.jsonl" \
  --output "$EVIDENCE_DIR/health-summary.json"
```

Set these trial-specific variables explicitly from the recorded times and directory; use `umask 077`. The summary reports sampled states, readiness, issue counts, FPS and resource distributions, and gaps. It does not calculate guaranteed uptime. Review the per-sample container statistics and service restart events separately. Retain evidence privately under an approved size/retention policy.

## Blockers for unattended operation

The current user has `Linger=no`; an authenticated X11 session must survive for the entire trial. The health timer has no external alert destination, and journal retention has not been sized for 24 hours. An inactive unit does not prove whether a stop was intentional. Abrupt launcher termination may leave a container that requires human review. The stop timer cannot be relied upon after its user manager disappears. Resolve these operational choices before claiming autonomous operation across logout or reboot.
