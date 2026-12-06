# DeepStream 9.1 — Final Six-Source Performance Profiling

**Result: PARTIAL**

The replay processed all six files through PeopleNet and NvDCF with contiguous source-frame metadata and bounded source-to-sink-pad latency during the common 60-second window. It did not establish source-paced output: post-tracker progress and source PTS were about 3.1% faster than wall time, while the sink's clock-wait/completion endpoint could not be measured. Queue occupancy values were also unavailable. The strict real-time acceptance criteria therefore remain unverified.

## Run and configuration

One recorded-input replay ran on 2026-10-24 for 144.124 seconds, ending at natural EOS with exit code 0. It used the same six verified recordings, pinned DeepStream 9.1 image, PeopleNet 2.6.3 Person-only config, stock NvDCF performance profile, batch size 6, and read-only FP16 batch-6 engine as the previous run. The engine hash remained `3b75d51182b9f4679c328ac339e5d063dde681874f83e388792a933f34e9e3d2`. The only run-specific changes were output paths and opt-in diagnostics; source, detector, tracker, sink `sync=1`, and pipeline topology were unchanged.

The run enabled NVIDIA's `NVDS_ENABLE_LATENCY_MEASUREMENT=1` and `NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT=1`, plus GStreamer's `latency(flags=pipeline+element+reported)` tracer and queue debug. NVIDIA documents the latency switches in its [DeepStream 9.1 troubleshooting guide](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_troubleshooting.html); GStreamer documents source-to-sink and per-element tracer modes [here](https://gstreamer.freedesktop.org/documentation/coretracers/latency.html).

Exact command executed:

```bash
python3 .runtime/six-source-final-profiling-20261024-r1/run_six_source_final_profiling.py
```

Docker used `--network none`, a read-only model/config/input/engine mount, and a unique output directory. No physical cameras were accessed.

## All-six-active 60-second window

The common all-six tracker-output interval was 63.464 seconds. The measured 60-second window contained all six sources throughout. All observed frames were Person class 0, with valid boxes and camera-local NvDCF IDs.

| Camera | Nominal source FPS | Frames | Tracker-output FPS | PTS advance / wall | Person observations | Local IDs | Frame gaps / backward PTS |
|---|---:|---:|---:|---:|---:|---|---:|
| CAM-01 | 20.000 | 1237 | 20.63 | 1.03078× | 2270 | 1, 2, 11, 14, 18 | 0 / 0 |
| CAM-02 | 19.975 | 1236 | 20.63 | 1.03170× | 3661 | 7, 8, 9 | 0 / 0 |
| CAM-03 | 19.979 | 1236 | 20.63 | 1.03169× | 96 | 10, 13, 16, 20 | 0 / 0 |
| CAM-04 | 20.000 | 1236 | 20.63 | 1.03049× | 2300 | 5, 6, 15, 17 | 0 / 0 |
| CAM-05 | 20.000 | 1236 | 20.63 | 1.03049× | 3506 | 3, 4, 12, 19 | 0 / 0 |
| CAM-06 | 19.973 | 1236 | 20.63 | 1.03192× | 1235 | 0 | 0 / 0 |

Tracker-probe frame records advanced 61.750–61.8618 seconds of media PTS in 59.923–59.955 seconds of monotonic wall time. Mux-buffer PTS steps were 50.05 ms, consistent with the input media timeline; source PTS did not regress. The tracked batch sequence and source-frame indices were contiguous.

NVIDIA's rolling performance counters reported per-source current rates of 19.6–20.4 FPS during the minute and a rolling average of 20.63 FPS by approximately 60 seconds. This agrees with the tracker-probe throughput, but it is above the media's nominal cadence. Across complete files, the two long sources advanced about 180 media seconds in 137.7 wall seconds after the shorter files reached EOS (about 1.31×). Playback therefore did not remain source-paced through the full replay.

## Timing boundaries and findings

The ~3% difference is **not evidence of damaged PTS or dropped frames**. It compares source media PTS with monotonic time at the post-tracker observation point. The official DeepStream app's latency probe was attached to the tiled final sink pad, which is after tiling and before the sink chain's clock wait. It ran 2,790 times but produced zero per-frame latency rows; the log repeatedly said `Batch meta not found for buffer`. DeepStream's latency API relies on batch/frame metadata available after `nvstreammux` and before `nvstreamdemux`, so this post-tiler endpoint did not provide the needed source/frame records ([DeepStream 9.1 latency API](https://docs.nvidia.com/metropolis/deepstream/9.1/sdk-api/group__ee__nvlatency__group.html), [streammux latency note](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_plugin_gst-nvstreammux2.html)).

GStreamer tracing did capture the source-bin `source` pad to the configured file-sink input-pad path. This endpoint is **before** `GstBaseSink` clock synchronization/render completion, so these values are pipeline transit latency, not sink-output or camera-to-display latency.

| Measurement in the common 60-second window | Samples | p50 | p95 | p99 | Max |
|---|---:|---:|---:|---:|---:|
| GStreamer source pad → file-sink input pad | 1218 | 1196.8 ms | 1948.9 ms | 1951.1 ms | 2101.7 ms |
| `nvv4l2decoder*` element tracer, pooled across instances | 6211 | 498.8 ms | 552.0 ms | 613.6 ms | 1501.0 ms |
| `primary_gie` element interval, per mux batch | 1236 | 19.54 ms | 21.24 ms | 23.22 ms | 39.33 ms |
| `tracking_tracker` element interval, per mux batch | 1236 | 2.62 ms | 4.26 ms | 6.55 ms | 16.58 ms |
| `tiled_display_tiler` | 1234 | 49.56 ms | 51.31 ms | 53.83 ms | 253.16 ms |
| `nvosd0` | 1234 | 0.76 ms | 1.75 ms | 2.69 ms | 85.99 ms |

Decoder and queue element tracer intervals include flow/wait behavior and are not pure hardware execution times. Decoder element names were not safely mapped back to logical camera IDs, so the decoder row is pooled rather than per camera. DeepStream's component-latency environment option was enabled, but the reused application did not persist component-latency metadata; the table's component intervals come from GStreamer's element tracer.

The source-to-sink-input p95 by successive 10-second bins was 1898, 1950, 1949, 1949, 1949, and 1948 ms. This does not show steadily increasing measured transit latency within the minute. GStreamer queue-element latency was measurable, but no queue occupancy properties were logged: six `multiqueue` instances had p50 near 300 ms; the general `queue` had p50 301.9 ms, p95 452.4 ms, p99 456.4 ms, max 1443 ms; `primary_gie_queue` had p95 72.5 ms and max 1263 ms; and `sink_sub_bin_queue1` had p50 147.6 ms, p95 150.6 ms, p99 153.1 ms, max 347.3 ms. These are element latency observations, not queue-depth measurements. No QoS/drop events or `current-level-*` samples were present.

The tracer wrote 58.6 MB across 262,715 log lines. Per-buffer debug tracing can perturb scheduling; there was no tracing-disabled A/B run, so the timings describe this instrumented execution and should not be treated as an uninstrumented benchmark.

The tracer and metadata clocks aligned within about 87 ms when paired by tracker batch order. This does not resolve the 3.1% rate difference: the measured tracker/probe boundary is upstream of sink synchronization, and the final output file had no usable per-frame PTS or format duration to measure completed sink cadence.

## Output, resources, and cleanup

- Tracker metadata: 14,612 frame records, all source frame indices contiguous; 33,055 Person observations, zero untracked IDs, zero duplicate IDs within a source/frame, and zero invalid boxes.
- DeepStream output: 2,790-frame H.264 1920×1080 MP4 fully decoded without decoder errors. `ffprobe` had no usable frame PTS/format duration, and reported `avg_frame_rate=25` while per-frame packet duration was 50.05 ms; output cadence is therefore unverified.
- GPU: p50 37%, p95 54%, peak 76%; VRAM used peaked at 3,734 MiB, free stayed at least 8,179 MiB, temperature peaked at 57°C. Device-wide utilization includes existing workloads.
- Diagnostic sampling: 71 GPU/host samples over 144.1 seconds; sample interval p50 2.05 s, p95 2.06 s, max 2.07 s. Container CPU p50 56.17%, p95 66.28%, max 127.16%; container RAM max 813 MiB. Host available RAM minimum 11,048 MiB; swap free stayed at 4,095 MiB.
- Shutdown: natural EOS, exit 0, MP4 decodable, no diagnostic DeepStream process remained, GPU lock released, temporary container removed, network mode `none`, and the pre-existing two containers were unchanged. One nonfatal `gst_bus_remove_watch: no bus watch was present` error was logged after EOS; no fatal CUDA error occurred.

## Conclusion

The run demonstrates complete source-frame delivery to the tracker probe and bounded observed pipeline transit latency during the all-six-active minute. It does **not** establish that the synchronized file sink emitted frames at the recorded sources' exact cadence or that no hidden queue occupancy accumulated. The repeated ~3.1% tracker-boundary speed difference and missing sink-output timestamps leave source pacing unresolved. Verdict remains **PARTIAL**, not PASS.

## Evidence

Run directory: `.runtime/six-source-final-profiling-20261024-r1/`

- `run.status.json`, `preflight.json`, `run-command.json`
- `config/deepstream_app_config.txt`, `config/config_infer_primary.txt`
- `pipeline.log` — DeepStream counters, DeepStream latency probe messages, GStreamer per-element/pipeline traces, EOS and warnings
- `output/tracking_observations.jsonl`
- `output/six_camera_people_tracking_realtime.mp4`
- `telemetry/gpu.csv`, `telemetry/host.csv`, `telemetry/container-stats.jsonl`
- `analysis/final_profiling_metrics.json`
- `analysis/all_six_window_latency_metrics.json`
- `analysis/tracking_output_summary.json`

Previous baseline retained unchanged: `.runtime/six-source-realtime-performance-20261024-r1/`.
