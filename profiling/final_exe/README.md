# Run edge profiling experiments

Activate the environment from the [setup guide](../README.md#setup) and run
the commands from the repository root. Use `--host jetson` for Jetson Orin Nano
CPU and CUDA, or `--host rpi5` for Raspberry Pi 5 CPU.

## Cache checkpoints

Cache the pinned checkpoints once on each target device.

```bash
for model in smol500 qwen3 smol22; do
  python profiling/final_exe/e1.py cache --model "$model"
done
```

## Preview experiment plans

These commands print the planned runs. Replace `jetson` and the output
directory names for a Raspberry Pi run.

```bash
python profiling/final_exe/e1.py --host jetson \
  --out profiling/results/runs/jetson_e1
python profiling/final_exe/e234.py --host jetson \
  --out profiling/results/runs/jetson_e234
python profiling/final_exe/e5.py --host jetson --protocol 100ms \
  --out profiling/results/runs/jetson_e5_100ms
python profiling/final_exe/e6.py --host jetson --dry-run
```

Add `--execute` to run a campaign. For E6, replace `--dry-run` with
`--execute` and supply `--out`. Use a separate output directory for each host
and a fresh directory when changing the plan or code.

## E5 paper energy protocol

The paper uses `--protocol 100ms`, with ten measured repeats per image
condition. E5 measures individual images at 384 px with 16 generated tokens
and at 768 px with 64 generated tokens. Each configuration records 30 seconds
of loaded idle power and warms up each image once before measurement.

Check the sensor interface and local resources before running E5.

```bash
python profiling/final_exe/e5.py --host jetson --protocol 100ms --preflight-only
```

To collect the full Jetson campaign, run the E5 preview command above with
`--execute`. Use a Pi-specific output directory for `--host rpi5`.

## Energy measurement

| Device | Power boundary |
| --- | --- |
| Jetson Orin Nano | INA3221 VDD_IN module input |
| Raspberry Pi 5 | Sum of monitored, uncalibrated PMIC output rails |

Report the two sensor boundaries separately. The profiler integrates power
over each request and over two contiguous windows. `image_and_prefill` runs
from request start to first-forward end. `decode_and_postprocess` covers the
remainder of the request. Report a window only when it meets the coverage
rules. For the 100 ms protocol, phase windows need at least three samples and
a duration of at least five polling intervals. Integration rejects gaps over
0.5 seconds.

## E6 latency protocol

E6 measures SmolVLM2-500M INT4 and Qwen3-VL-2B INT4 at 384/768 px caps and
16/32/48/64 fixed output tokens. Each configuration uses one warm-up and five
measured requests per image. The archived runs cover 48 configurations and
720 measured requests across Jetson CPU, Jetson CUDA, and Pi 5 CPU.

The drivers support additional options. E5 `--protocol 10ms` and E6
`--energy` are supplementary and do not supply the paper's energy results.

## Saved records

Keep the session plan, individual profiles, failure and status records, and
system context. E5 also saves the raw power trace as `profile.power.csv`.
See the [results index](../results/README.md) for the archived experiments and
their provenance.