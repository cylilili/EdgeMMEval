# Vision-language model profiling

Measure where single-image inference spends time, how the dominant stage changes
with the model, workload and device, and how latency relates to energy. The
experiments use PyTorch and Transformers. They record performance for batch size
one. The existing EdgeMMEval benchmarks cover task accuracy.

## Setup

Run commands from the repository root. Use your existing environment on the
target device, or create one with the device's Python.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r profiling/requirements.txt
python profiling/pipeline_profile.py --check-env
```

Install the device-appropriate PyTorch and torchvision builds. The recorded
edge runs used Python 3.12 with CUDA-enabled PyTorch on Jetson Orin Nano and
Python 3.11 with CPU PyTorch on Raspberry Pi 5. Mac profiling used Python 3.12.
Check the recorded `environment` in each run's `profile.json` for exact
versions. Install the optional dependencies for INT4 and plotting as needed.

```bash
python -m pip install -r profiling/requirements-quantization.txt
python -m pip install matplotlib
```

## Profile one image

This runs Qwen3-VL-2B once as a warm-up and once as a measured request. The
first run downloads any missing model files. Use `--device mps` on an Apple
Silicon Mac or `--device cuda` on a CUDA host.

```bash
python profiling/pipeline_profile.py \
  --image profiling/pics/coco/000000000139.jpg \
  --model-id Qwen/Qwen3-VL-2B-Instruct \
  --device cpu --max-image-side 384 --max-new-tokens 16 \
  --stage-profiling on --output profiling/results/quickstart.json
```

The example caps generation at 16 new tokens. It may stop earlier. The
experiment drivers below require and verify exact output lengths.

## Edge experiments

| Experiment | Question | Driver |
| --- | --- | --- |
| E1 | Which FP32 and INT4 configurations can run, and how much memory do they use? | [e1.py](final_exe/e1.py) |
| E2 | Which stages dominate at 384 px and 16 output tokens? | [e234.py](final_exe/e234.py) |
| E3 | How do two external caps and two output lengths change latency and the dominant stage? | [e234.py](final_exe/e234.py) |
| E4 | How does hardware change stage latency for matched workloads? | [e234.py](final_exe/e234.py) |
| E5 | How do latency, power and request energy relate? | [e5.py](final_exe/e5.py) |
| E6 | How do model, workload and hardware jointly affect latency, bottlenecks, model rankings and latency–energy trade-offs? | [e6.py](final_exe/e6.py) |

Use the [edge experiment guide](final_exe/README.md) to cache models, preview
plans and run campaigns on Jetson or Pi.

E1 profiles image 139 at a 384 px cap and 16 generated tokens, with one warm-up,
five measured requests and stage hooks off. E2 and E4 select subsets of the E3
campaign. E3 uses 384/768 px caps, 16/64 generated tokens, and three separate
image conditions (139, 285, 632) with ten measured requests per condition. E5
runs a separate campaign with synchronized power readings. The
[results index](results/README.md) maps each experiment to its source tables.

## Measurement boundaries

- [`PipelineProfiler`](pipeline_profile.py) loads one model per session. Its
  timed request starts at image loading and includes RGB conversion, resizing,
  processing, device transfer, generation and text decoding. Model loading
  and warm-ups are recorded separately.
- The five stages are preprocessing, vision encoding, multimodal projection
  and preparation, LLM prefill, and generation. Projection includes the
  remaining first-forward work after accounting for vision and prefill.
  Generation includes decoding and request overhead. Stage sums check
  accounting against the request timer.
- External image caps control resizing before the model processor. Use the
  recorded visual tensor shapes, grids and token counts to compare the
  effective model inputs.
- [INT4 support](weight_quantization.py) applies weight-only quantization to
  language-model linear layers. Edge INT4 runs use FP32 compute.
- [Power sampling](power_monitor.py) records Jetson module input or the sum of
  monitored Pi PMIC output rails. The [E5 guide](final_exe/README.md#energy-measurement)
  describes the integration windows and sample coverage.

## Mac experiments and checks

Use the [Mac baseline guide](docs/MAC_BASELINE.md) for early end-to-end runs,
the [fixed-output comparison](docs/FIXED_LENGTH_10_IMAGES.md) for controlled
generation length, and the [CPU/MPS comparison](docs/CPU_MPS_STAGE_EXPERIMENT.md)
for backend-specific stage timing. The [results index](results/README.md#mac-experiments)
includes commands to redraw figures from saved runs.

```bash
python -m unittest discover -s profiling/test -p 'test_*.py'
```
