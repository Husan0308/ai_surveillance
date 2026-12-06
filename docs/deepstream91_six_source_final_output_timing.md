# DeepStream 9.1 — Final Output Timing Verification

**Result: PARTIAL**

## Run

One offline replay ran to natural EOS for 147.182 seconds. It used the six verified local recordings, the pinned DeepStream 9.1 image, PeopleNet 2.6.3 / Person class 0, the stock NvDCF performance profile, batch size 6, and the existing read-only TensorRT engine. No RTSP or external network was used. Inference, tracking, mux, tiler and OSD settings were retained. The isolated diagnostic config used NVIDIA `deepstream-app` sink type 1 (`fakesink`) with `sync=1`; the output was not encoded or saved as an MP4.

The selected pipeline clock was `GstSystemClock`. The final BaseSink logged `do_sync=1`. The previous MP4 profiling run also had sink `sync=1`; its MP4 did not preserve usable per-frame timestamps for a cadence calculation.

## Results by boundary

| Boundary | Result |
|---|---|
| Source decode/tracker metadata | 14,612 source-frame records; frame numbers contiguous per source; 33,055 Person observations; no untracked IDs, invalid boxes or duplicate local IDs in a source/frame. |
| Source frame progress in first 60 s of source PTS | 1,196–1,201 frames/camera; tracker probe advanced each 60 s source-PTS interval in 58.147–58.395 s wall time (20.55–20.56 tracker frames/s; 1.0275–1.0289× media-PTS/wall progression). This is processing progress at the post-tracker probe, not sink output FPS. |
| Clock-synchronized tiled sink | 2,841 tiled output buffers rendered, 0 BaseSink drops. Output running-time targets stepped by 50.05 ms. In target time 0–59.9599 s, 1,198 clock returns spanned 58.605 s (20.425 buffers/s); interval p50/p95/p99 was 50.043/50.110/52.222 ms, max 2,060.5 ms. |
| Sink clock lateness, all-six first minute | 238/1,198 (19.9%) returned `GST_CLOCK_EARLY` (scheduled too late); signed jitter p50 −47.7 ms, p95 +1,515 ms, p99 +2,171 ms, max +2,361 ms. Most late returns occurred in the first 30 s; there were none in the 40–60 s target bins. |
| Subsequent sink interval, target 60–120 s | 1,199 buffers over 59.960 s (19.980/s); 42 returns were late, max lateness 722 ms, and the largest return gap was 772 ms. CAM-03 and CAM-06 had reached EOS during this later interval, so it is not a six-source acceptance window. |
| GStreamer source-pad → configured fakesink input-pad latency, first 60 s | 1,220 tracer samples; p50/p95/p99/max 943.5/1,697.0/3,396.0/4,032.5 ms. This includes upstream flow and queueing to the sink pad; it excludes the BaseSink clock wait/render and there is no encoder/mux in this diagnostic route. |

The BaseSink clock return evidence is direct output scheduling evidence, unlike the post-tracker FPS. A positive jitter/`GST_CLOCK_EARLY` means the buffer reached the sink after its scheduled clock time; negative jitter reflects time spent waiting. GStreamer documents that BaseSink synchronizes before calling `render`, and that `max-lateness=-1` disables late-buffer dropping. The pinned DeepStream sink implementation sets that value, so `dropped=0` does not mean every buffer met its deadline. [GstBaseSink](https://gstreamer.freedesktop.org/documentation/base/gstbasesink.html), [GstClock wait/jitter](https://gstreamer.freedesktop.org/documentation/gstreamer/gstclock.html).

## Why the MP4 did not settle cadence

The previous file route's source-pad-to-file-sink-pad tracer endpoint was before the final BaseSink synchronization/write. That approximately 1.949 s p95 included preceding processing, buffering/queues, tiling/OSD and the file route's encoder/mux stages; it did not measure completion at the sink. The saved MP4 had no usable per-frame PTS or format duration, and `avg_frame_rate=25` conflicted with approximately 50.05 ms packet durations. Therefore the MP4 could not independently establish output cadence. The current fakesink run bypassed encoding/muxing and measured the clock boundary instead.

The tiled sink has one common mosaic-buffer presentation timestamp, not a per-camera output timestamp. Tracker metadata showed 2,841 consecutive batch sequences and 2,841 sink wait/return pairs, but 850 batches contained multiple frames from at least one source. Sink logs do not carry the contributing camera/frame list, so the sink clock samples cannot be joined to a particular source frame inside each tile. The source-frame metadata is still valid at the tracker probe.

Queue occupancy was not exposed: no `current-level-*`, overrun or underrun samples were recorded. `GST_TRACERS=stats` produced tracer schemas but no usable queue-level samples. QoS was not enabled in the sink config and no QoS events were logged. Thus there is no direct queue-depth series. The source-to-sink-pad latency did not rise monotonically after startup, but queue growth cannot be ruled out from latency alone.

## Resources, warnings and cleanup

- GPU utilization: device-wide p50 36%, p95 55.5%, peak 88%; VRAM used began at 2,333 MiB and peaked at 3,664 MiB. Existing STT/RustDesk GPU processes were present, so these are not DeepStream-only attribution.
- Host available RAM minimum 9,249 MiB; diagnostic container RAM peak 756 MiB; container CPU p50 112.6%, p95 138.7%, peak 177.2%.
- The pipeline reached EOS and exited 0. The GPU lock was released, the diagnostic container and DeepStream process were gone, network mode was `none`, and the pre-existing containers were unchanged.
- The log contained 15 optional-plugin load warnings, four GStreamer `category != NULL` critical assertions during startup, and one `gst_bus_remove_watch: no bus watch was present` error after EOS. No fatal CUDA error was logged.
- Per-buffer tracing produced a 543 MB `pipeline.log`; this volume can perturb scheduling. There was no tracing-disabled comparison, so the timing values characterize this instrumented run.

## Decision

**FINAL OUTPUT TIMING: PARTIAL**. Clock-synchronized output timing is now directly observed, and the later part of the replay settled near 20 buffers/s. However, the all-six window showed substantial early sink lateness (up to 2.361 s), a 2.061 s sink-return gap, and no queue occupancy series. Heavy tracing may have contributed, so this run cannot establish uninstrumented six-camera real-time readiness or attribute the late arrivals to a specific queue/stage. No further replay was run.

## Evidence

Run directory: `.runtime/six-source-final-output-timing-20261024-r1/`

- `run.status.json`, `preflight.json`, `run-command.json`
- `config/deepstream_app_config.txt`, `config/config_infer_primary.txt`
- `pipeline.log`
- `output/tracking_observations.jsonl`
- `telemetry/gpu.csv`, `telemetry/host.csv`, `telemetry/container-stats.jsonl`

The previous MP4 run and profiling report remain unchanged at `.runtime/six-source-final-profiling-20261024-r1/` and `docs/deepstream91_six_source_final_profiling.md`.

## References

- [NVIDIA DeepStream 9.1 streammux documentation](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_plugin_gst-nvstreammux2.html)
- [GStreamer latency tracer](https://gstreamer.freedesktop.org/documentation/coretracers/latency.html)
- [GStreamer stats tracer](https://gstreamer.freedesktop.org/documentation/coretracers/stats.html)
