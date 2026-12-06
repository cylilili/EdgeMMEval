# Run edge profiling experiments

Activate the environment from the [setup guide](../README.md#setup) and run
the commands below from the repository root. Use `--host jetson` for Jetson
CPU and CUDA, or `--host rpi5` for Raspberry Pi 5 CPU.

## Cache models and preview a plan

The workers use pinned, locally cached checkpoints. Cache each model on the
target host:

```bash
for model in smol500 qwen3 smol22; do
  python profiling/final_exe/e1.py cache --model "$model"
done
```

```bash
python profiling/final_exe/e1.py --host jetson --out profiling/results/e1_jetson
python profiling/final_exe/e234.py --host jetson --out profiling/results/e234_jetson
python profiling/final_exe/e5.py --host jetson --protocol 10ms --out profiling/results/e5_10ms_jetson
```

Add `--execute` to run a campaign. Use a fresh output directory for a new plan
or changed code. The scripts use the current directory to resolve relative
`--out` paths. E1 writes its own `queue.log`. To capture the E2–E4 or E5
queue output, use `tee` as shown below.

## E5 protocols

E5 measures power and latency during the same single-image caption request.
Both protocols use the [E5 driver](e5.py), the
[inference profiler](../pipeline_profile.py) and the [power monitor](../power_monitor.py).

| Saved campaign | CLI option | Requested polling | Measured rounds per image |
| --- | --- | --- | --- |
| `E5` | `--protocol 100ms` (default) | 100 ms | 10 |
| `E5_2` | `--protocol 10ms` | 10 ms | 3 |

Each campaign uses Jetson CPU, Jetson CUDA and Raspberry Pi 5 CPU. The model
variants are SmolVLM2-500M FP32 and INT4, Qwen3-VL-2B INT4, and SmolVLM2-2.2B
INT4. Each model and backend runs two separate workloads, 384 px with 16
generated tokens and 768 px with 64 generated tokens. COCO images 139, 285
and 632 are measured individually. Both campaigns pin checkpoint revisions,
use FP32 compute, enable stage hooks, and use six CPU threads on Jetson or
four on Pi. The 768 px cap preserves each source image's original resolution.

Each device, model and workload combination starts with a fresh process and
model load. The driver records 30 seconds of loaded idle power, warms up each
image once, then rotates and reverses image order across measured rounds. A
30-second pause separates configurations. The 100 ms campaign plans 720
measured requests across the two hosts. The 10 ms campaign plans 216. Keep
the campaigns separate when analyzing energy or variability.

## Run E5 on the testbed

Use the same protocol selection for preflight, the hardware check and the
full run. On Raspberry Pi 5, use `--host rpi5` and a Pi-specific output path.

```bash
python profiling/final_exe/e5.py --host jetson --protocol 10ms --preflight-only
```

Preflight checks the sensor interface, free memory, active experiments and
available disk space. Keep at least 2 GiB free for raw traces. For a short
hardware check, run one model and workload in a separate output directory.

```bash
python profiling/final_exe/e5.py --host jetson --protocol 10ms --devices cuda \
  --models smol500_int4 --workloads 384:16 --rounds 1 \
  --out profiling/results/e5_smoke_jetson --execute
```

Use `--devices cpu` for the Pi hardware check. To run the full 10 ms campaign
and save its terminal output:

```bash
set -o pipefail
out=profiling/results/e5_10ms_jetson
mkdir -p "$out"
python -u profiling/final_exe/e5.py --host jetson --protocol 10ms --out "$out" --execute \
  2>&1 | tee -a "$out/queue.log"
```

Resume only when the saved plan matches the current settings and source
hashes. Completed configurations are skipped. Incomplete configurations
start a new attempt, and their prior records remain separate.

## Energy measurement

| Device | Power boundary |
| --- | --- |
| Jetson Orin Nano | INA3221 VDD_IN module input |
| Raspberry Pi 5 | Sum of monitored, uncalibrated PMIC output rails |

Compare Jetson CPU and CUDA within the same sensor boundary. Report Pi
rail energy with its own boundary. It excludes unmonitored loads and
conversion losses.

The driver integrates sampled power over each measured request and over
two contiguous windows split at the end of the first model forward.

- `image_and_prefill` runs from request start through the first forward.
- `decode_and_postprocess` runs from first-forward end through request end.

The profiler also records actual hook intervals for the five latency
stages. Standalone stage energy requires at least three samples in each
sub-window and a duration of at least five polling intervals. The
10 ms protocol uses the larger of the requested interval and the observed
P90 sample gap for that duration check. Request integration rejects gaps
over 0.5 seconds. Unsupported stage energies are saved as null with a
coverage reason. The internal closure integral is diagnostic.

Requested polling and observed sample cadence describe software reads.
The sensor's averaging and update rate also affect which stage energies
can be resolved. With three repeats, nearest-rank P90 is the measured
maximum for that condition.

## Saved records

| File | Contents |
| --- | --- |
| `profile.json` | Load and idle metadata, warm-ups, request timing, hook intervals, generated tokens, energy and coverage flags |
| `profile.power.csv` | Time-stamped power samples, raw sensor readings, read duration and temperature |
| `memory.csv` | Sampled host memory, process RSS and swap across process phases |
| `run.log`, `state.json`, `status.json`, `system_context.json` | Runtime context, progress and failures |
| `plan.json`, `sensor_preflight.json`, `queue_status.json` | Campaign settings, source and image hashes, sensor checks and final coverage |

The [results index](../results/README.md#edge-experiments) identifies the saved
tables and figures for each protocol.

## E6 latency and selected energy configurations

E6 runs SmolVLM2-500M INT4 and Qwen3-VL-2B INT4 at 384/768 px caps and
16/32/48/64 fixed output tokens. It uses the E234 images, caption prompt,
FP32 compute and five-stage timing. Each configuration loads the model once
in a fresh process, warms up each of the three images once and runs five
measured requests per image. The queue waits 30 seconds between configurations.

| Host | Configurations | Measured requests | Warm-ups |
| --- | ---: | ---: | ---: |
| Jetson CPU and CUDA | 32 | 480 | 96 |
| Raspberry Pi 5 CPU | 16 | 240 | 48 |
| Total | 48 | 720 | 144 |

Preview the Jetson and Pi plans from the repository root.

```bash
python profiling/final_exe/e6.py --host jetson --dry-run
python profiling/final_exe/e6.py --host rpi5 --dry-run
```

After caching `smol500` and `qwen3` on each target host, start the respective
latency session. Repeating the same command resumes that session, skips
complete configurations and saves retries in a new attempt directory. Use a
fresh `--out` for an independent model reload or a change to the filters,
repeat count or code.

```bash
python profiling/final_exe/e6.py --host jetson --out profiling/results/e6/jetson_latency_01 --execute
python profiling/final_exe/e6.py --host rpi5 --out profiling/results/e6/rpi5_latency_01 --execute
```

Use the filters to run an individual configuration. Here `--repeats 1`
plans three measured requests and three warm-ups.

```bash
python profiling/final_exe/e6.py --host jetson --models qwen3_int4 --devices cuda \
  --caps 384 --output-lengths 32 --repeats 1 \
  --out profiling/results/e6/jetson_smoke_01 --execute
```

For energy measurements, add `--energy` and use a separate session. E6 uses
the E5 10 ms worker and retains its loaded-idle baseline, power boundaries
and coverage rules. Start with a matched CPU/CUDA comparison on Jetson. Report
any Pi measurements under the Pi PMIC boundary as a separate series.

```bash
python profiling/final_exe/e6.py --host jetson --models qwen3_int4 --devices cuda cpu \
  --caps 384 --output-lengths 32 --energy \
  --out profiling/results/e6/jetson_energy_01 --dry-run
```

Replace `--dry-run` with `--execute` when ready to collect power. Each measured
request reports average power, total energy and the two contiguous energy groups
when the samples meet the [E5 coverage rules](#energy-measurement).

```text
<out>/
  plan.json
  queue_status.json
  .session.lock
  <device>/<model>/cap_<px>_tokens_<n>/attempt_001/
    profile.json
    profile.power.csv   # energy sessions
    memory.csv
    run.log
    state.json
    status.json
    system_context.json
```

`profile.json` preserves warm-up and measured requests individually, with stage
latencies, generated token counts, visual input metadata and diagnostics.
