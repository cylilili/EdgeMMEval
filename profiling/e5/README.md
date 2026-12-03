# New E5: caption power and energy campaign

This campaign does not import, resume or analyze the older FP32 classification experiment.

## Code layout

Only three files belong to this campaign: `run_matrix.py`, `launch.sh` and this
README. In `run_matrix.py`, `run_campaign()` schedules isolated workloads and
monitors memory/timeouts. Children re-enter the same file with `--worker`;
`run_worker()` creates the shared `PipelineProfiler` and device power monitor.
`run_workload()` owns image ordering, progress and failure records. The interval
helpers in this same file partition real hook windows and integrate their energy.

Inference and timing use `../pipeline_profile.py`; generation settings and INT4
support use the existing parent helpers. Device sampling uses the unified
`../power_monitor.py`, which selects the Jetson or Raspberry Pi backend behind the
same interface. Deploy these shared files with the campaign; the E5 directory is
not a standalone copy of the profiler.
`Protocol` selects campaign defaults and sampling coverage. The separate
`../e5_10ms_r3/run_matrix.py` entry selects 10 ms / three rounds and observed-P90
coverage while reusing this driver; this entry keeps 100 ms / ten rounds.
The plan hashes all of these dependencies, so changed code requires a new output
directory.

## Experimental design

| Variable | Fixed selection |
| --- | --- |
| Model variants | SmolVLM2-500M FP32; SmolVLM2-500M INT4; Qwen3-VL-2B INT4; SmolVLM2-2.2B INT4 |
| Hardware | Jetson CUDA, Jetson CPU, Raspberry Pi 5 CPU |
| Workloads | External longest-side cap 384 px / exactly 16 tokens; cap 768 px / exactly 64 tokens |
| Images | 000000000139.jpg, 000000000285.jpg, 000000000632.jpg; one image per request |
| Repetition | One unmeasured warm-up per image, then ten measured rounds per image |
| Isolation | Fresh process and model load per hardware/model/workload; three image conditions share only that fixed workload |
| Profiling | Five-stage hooks ON; synchronize CUDA around hooked operations |
| Power | Independent sensor subprocess; requested 100 ms interval; raw voltage/current/power, clocks, temperature and read duration |
| Idle | Loaded-model idle for 30 s before warm-ups, separately recorded for each process |
| Environment | Six CPU threads on Jetson, four on Pi; pinned checkpoints/revisions; FP32 compute; language-model linear INT4 weights where selected |
| Between processes | 30 s pause; no swap clearing, OS cache clearing, sensor reconfiguration or power-mode changes |

Default matrix: 24 model/workload processes and 720 formal requests. Jetson has 16 processes / 480 requests; Pi has 8 / 240. Each process also records three warm-up requests. Image ordering rotates and reverses across rounds. The caption prompt and decoding settings match the E2-E4 campaign.

All selected images have an original longest side below 768 px. The large external cap retains the originals; it does not upscale them. SmolVLM processors may normalize both caps to identical visual tensors. Save actual processor shapes, visual placeholders and grid metadata rather than interpreting the cap as effective computational resolution.

## Stage energy and measurement boundaries

`stage_windows_perf_counter_s` records true timestamp interval sets. Vision removes merger windows where the merger is inside the visual module. Prefill contains the first language forward and first LM-head window. Projection is the remaining actual first-forward intervals and includes embedding preparation and residual overhead. Generation includes request time outside preprocessing and the first forward; it can be noncontiguous.

Do not construct stage timestamps by cumulatively adding durations. The exclusive sets must cover the request exactly; their integrated energy must close to request energy when samples are valid.

Every sub-window must span at least five requested polling intervals and contain at least three samples before standalone stage energy is exposed as `energy_j`. Otherwise it remains null with coverage reasons. `integral_j_for_closure` is retained as diagnostic arithmetic, not a supported short-stage energy result. This conservative coverage rule does not establish sensor bandwidth or remove sensor averaging lag. Original Jetson sensor averaging and Pi sensor limitations are recorded without changing them.

Two additional actual contiguous windows are saved: `image_and_prefill` (request start through first-forward end) and `decode_and_postprocess` (first-forward end through request end). These permit coarser integration when finer stages are unsupported. They are not renamed five-stage measurements.

Jetson VDD_IN is module-input power. Pi values sum uncalibrated monitored PMIC rail outputs and exclude unmonitored loads/converter losses. Neither is wall power. CPU/CUDA energy ratios on Jetson share a measurement boundary; absolute Pi/Jetson energy is not a calibrated whole-system comparison.

## Files in every attempt

- `profile.json`: metadata, loaded idle, warm-ups, each measured request, actual generated tokens, original/external dimensions, processor tensors, stage durations, raw hook intervals, exclusive stage windows, request/group/stage energy, coverage flags, errors and incremental saves.
- `profile.power.csv`: monotonic power timestamp, Unix timestamp, raw voltage/current readings, watts, sensor read duration and sampled temperature. Sampling spans loading through process exit; request energy excludes loading/warm-up/output writes.
- `memory.csv`: labeled 0.5 s available RAM, estimated system RAM, process RSS and swap observations.
- `run.log`, `state.json`, `system_context.json`, `status.json`: errors, progress, launch arguments, sensor boundary, environment and completion.

Campaign root: `plan.json`, `sensor_preflight.json`, append-only `queue.log` and final `queue_status.json`. Code hashes and image hashes are pinned in the plan.

Incomplete/failed runs and invalid power windows are retained. There is no automatic retry loop during one queue execution. Restarting with the same output directory skips fully completed processes and creates a new attempt for incomplete processes; it never merges partial measured rounds into one ten-round result. Changed plans/code require a new output directory.

## Run on each server

From `~/edgemmeval-pilot/exp1`:

```bash
source ../.venv/bin/activate
python e5/run_matrix.py --host jetson --preflight-only
bash e5/launch.sh jetson results/e5_new_jetson_r10
```

Use `rpi5` and `results/e5_new_rpi5_r10` on Pi. `--preflight-only` reads the sensor interface, memory, disk and active experiment list; it does not load a model or start an experiment. Two GiB free disk space is required. The queue refuses a second E5 queue and refuses known active E1/E2-E4 experiment processes.

Optional independent smoke output (never mixed with formal results):

```bash
python e5/run_matrix.py --host jetson --devices cuda --models smol500_int4 --workloads 384:16 --rounds 1 --out results/e5_smoke_jetson --execute
```

Use `--host rpi5 --devices cpu` on Pi. This smoke measures three images once plus their warm-ups; it does not validate every larger model or memory-heavy workload.

## Runtime estimate

Based on the recorded E4 caption runs for these same two workloads, including one additional warm-up per image, successful inference alone took approximately 11.70 h on Jetson CPU, 1.00 h on the successful Jetson CUDA subset, and 26.38 h on Pi CPU. Allowing for missing CUDA conditions if they succeed, fresh loads, idle windows, pauses and power-monitoring contention, budget approximately 15-19 h for the whole Jetson queue and 29-34 h for Pi. They can run concurrently on different hosts. These are estimates, not deadlines; memory guards, previous CUDA allocator failures, load compilation and thermal/swap behavior can change them.

Several Jetson CUDA image conditions failed in E4. E5 records new attempts for all requested conditions but does not guarantee those conditions become runnable. Results that stop early are recorded as failures, not successful low-energy measurements.

## Validation

Verify interval partitioning, energy closure, short-window coverage, invalid gaps
and isolated-worker commands when changing this driver. Mac comparisons use real
model inference and explicitly synthetic power traces; they validate computation
and output compatibility, not Jetson/Pi sensor readings or calibrated energy.
Real-device sensor preflight and model smoke remain separate validation steps.
