# E5 target 10 ms, three measured rounds

This is an independent campaign using the shared E5 engine. Historical results are not overwritten.

Only three files belong to this directory:

- `run_matrix.py`: selects 10 ms polling, three measured rounds and observed-cadence coverage, then calls `../e5/run_matrix.py` for both scheduling and workers.
- `launch.sh`: starts the campaign on the selected device and records the queue log.
- `README.md`: describes this protocol and its commands.

Inference uses `../pipeline_profile.py`; Jetson/Pi sampling and cadence statistics use `../power_monitor.py`. Real-window integration and campaign management live in `../e5/run_matrix.py`. The original E5 entry still defaults to 100 ms and ten rounds. Deploy the shared modules together with this directory. Each plan hashes its entry point and shared implementation; use a new output directory after this code change.

Four model variants, Jetson CUDA/CPU and Pi CPU, workloads 384 px / 16 output tokens and 768 px / 64 tokens, three independent single-image conditions (139/285/632). Each configuration warms up every image once and measures every image three times. Total planned formal requests: 216 (Jetson 144; Pi 72). Process isolation, checkpoint revisions, captions, thread counts, idle baseline and cooldown match the preceding E5 protocol.

Requested polling interval: 10 ms. If a sensor read takes longer, the sampler does not fabricate intermediate observations. Raw CSV retains monotonic timestamps, Unix timestamps, raw sensor readings, watts, read durations and temperatures. Each request and idle baseline also saves observed median/P90/max inter-sample gaps and observed sample rate. Polling cadence does not establish independent sensor bandwidth; original sensor averaging metadata is retained without reconfiguration.

The original 0.5 s request-level maximum-gap rule is retained. Standalone stage coverage requires at least three samples and each sub-window to span five times the larger of the requested interval and observed P90 gap. Unsupported short-stage energies remain null. Two actual contiguous group windows and all original hook windows are preserved. No interpolation over rejected gaps is reported as valid energy.

From ~/edgemmeval-pilot/exp1 on each host:

```bash
bash e5_10ms_r3/launch.sh jetson results/e5_10ms_r3_jetson
bash e5_10ms_r3/launch.sh rpi5 results/e5_10ms_r3_rpi5
```

Run only the appropriate command on its host. Both physical hosts can run concurrently; Jetson CUDA and CPU remain sequential. Resume the same directory only with the unchanged protocol/code. Completed configurations are skipped; incomplete configurations create a new attempt. No swap/cache clearing or power-mode changes are performed.

Three-round timing at the prior observed speed is approximately 5.2 h for the Jetson queue and 13.1 h for Pi, including warm-ups/loading/pauses. Higher polling load may increase these times; 12 h is not guaranteed. Three repeats support only limited variability estimates; nearest-rank P90 is the observed maximum.
