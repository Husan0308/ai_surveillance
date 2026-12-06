# Offline supervision candidate

These files are staged in the repository. No unit is installed, enabled, or started by this preparation. System units run the existing API and ML modules as `apsidal`; the monitor is a manually started user unit. The API only orders itself after the ML unit: `After=` orders process launch and does not assert HTTP readiness. Both endpoints remain loopback-only. Restart attempts are limited to three per 300 seconds. Logs go to the existing journal. The monitor unit filters repetitive progress, mosaic statistics, playing heartbeats and FPS lines from journal output; the launcher still consumes them internally and publishes telemetry. Error and shutdown records remain. Journal disk retention is controlled by the host journal configuration and needs operational review.

The optional `/etc/ai-surveillance/backend.env` can carry the existing `SURVEILLANCE_API_TOKEN` and other service environment settings if required. The current standalone processes had no token in their inherited environment and used `PYTHON_DOTENV_DISABLED=1`. Before deployment, compare the effective configuration and authentication of the running processes with the unit environment without printing secrets. If a token is needed, provision this root-owned file privately under separate approval; do not put secrets into unit files. The explicit `env` arguments pin both binds and URLs to loopback even if the optional file contains conflicting addresses.

## Controlled installation after separate approval

1. Record the current standalone API and ML PIDs, command lines, ownership, effective environment and logs. Verify no units with these names already exist. Do not install over an unrelated unit.
2. With approval for backend migration, install the two system units, then reload systemd:

   ```bash
   sudo install -m 0644 deploy/six-camera-24x7/ai-surveillance-{ml,api}.service /etc/systemd/system/
   sudo systemctl daemon-reload
   ```

3. Confirm each standalone PID still belongs to the previously recorded service and stop those two owned processes gracefully. Confirm ports 8001 and 8100 are free. Do not signal a PID whose identity changed. Only then enable and start the system units:

   ```bash
   sudo systemctl enable --now ai-surveillance-ml.service ai-surveillance-api.service
   ```

4. Verify both loopback listeners and real `/health` responses. Confirm the API's `ml_accessible` and ML's readiness accurately reflect current state. Preserve existing authentication.
5. To prepare user-session monitoring, install the following files without enabling or starting the monitor:

   ```bash
   install -d -m 0700 ~/.config/systemd/user
   install -m 0644 deploy/six-camera-24x7/ai-surveillance-{monitor,health}.service deploy/six-camera-24x7/ai-surveillance-health.timer ~/.config/systemd/user/
   systemctl --user daemon-reload
   ```

   After separate camera authorization and within an authenticated X11 session, import `DISPLAY` and `XAUTHORITY`, then run `systemctl --user start ai-surveillance-monitor.service`. The unit has no install target and does not start monitoring at boot. Start the optional health timer only with separate deployment approval: `systemctl --user enable --now ai-surveillance-health.timer`.

## Stop and rollback

For an intentional monitor stop, use `systemctl --user stop ai-surveillance-monitor.service`; its `ExecStop` calls the existing `monitor.sh stop`. A normal Camera Wall close exits cleanly and is not restarted. Verify container, RTSP sessions, locks and IPC before another start. An abrupt launcher death can leave its Docker container alive. The staged unit's read-only guard refuses a start when any `ai-surveillance-six-live-` container remains, even if it is temporarily disconnected or stopped. The launcher then checks existing sessions and locks. The guard does not remove orphan containers; inspect the recorded owner before any manual recovery.

After approval, stop monitoring first if it is running, then remove only the installed units:

```bash
systemctl --user stop ai-surveillance-monitor.service
systemctl --user disable --now ai-surveillance-health.timer
rm -f ~/.config/systemd/user/ai-surveillance-monitor.service ~/.config/systemd/user/ai-surveillance-health.service ~/.config/systemd/user/ai-surveillance-health.timer
systemctl --user daemon-reload
sudo systemctl disable --now ai-surveillance-api.service ai-surveillance-ml.service
sudo rm -f /etc/systemd/system/ai-surveillance-api.service /etc/systemd/system/ai-surveillance-ml.service
sudo systemctl daemon-reload
```

Verify cleanup and free ports before recreating the original standalone processes with their previously recorded commands. The staged files and current viewer/monitor script remain available; this rollback does not remove the optional private environment file.

## Remaining requirements

The monitor and Qt share one lifecycle. Closing the desktop session stops the wall and therefore monitoring. A 24/7 camera service across logout or reboot requires an approved persistent graphical session or a separately designed headless mode. The health timer runs in the user manager and is unavailable while that manager is stopped; `Linger=no` currently. It writes snapshots to the journal and does not send alerts. An inactive unit means stopped or not started; it cannot prove operator intent. The free-GPU threshold is the launcher's startup threshold, not proof of runtime exhaustion. No systemd restart, orphan-container recovery, or physical camera behavior has been tested in this offline preparation.
