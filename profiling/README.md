# Vision-language model profiling

Profile single-image inference at batch size one on Jetson Orin Nano and
Raspberry Pi 5. The experiments measure deployment feasibility, stage latency,
workload scaling, model rankings, and request energy.

## Code

- [Inference and stage timing](pipeline_profile.py)
- [Power sampling and energy integration](power_monitor.py)
- [INT4 weight quantization](weight_quantization.py)
- [System diagnostics](diagnostic_capture.py)
- [Experiment drivers and run guide](final_exe/README.md)
- [Paper plotting scripts](analysis/paper/README.md)
- [Local results and provenance](results/README.md)

## Setup

From the repository root, use a Python environment with PyTorch and torchvision
builds appropriate for the target device.

```bash
python -m pip install -r profiling/requirements.txt
python profiling/pipeline_profile.py --check-env
```

For INT4 runs, also install `profiling/requirements-quantization.txt`. See the
paper plotting guide for its analysis dependencies.

## Experiments used in the paper

| Experiment | Measurements | Driver |
| --- | --- | --- |
| E1 | FP32 and INT4 deployment feasibility and memory. The formal archive is `E1_2`. | [e1.py](final_exe/e1.py) |
| E2 | Five-stage latency at 384 px and 16 output tokens, selected from E3. | [e234.py](final_exe/e234.py) |
| E3 | Stage latency across 384/768 px caps and 16/64 output tokens, with ten measured repeats per image condition. | [e234.py](final_exe/e234.py) |
| E4 | Stage speedup across devices for matched workloads. The E4 results retain their own selection and provenance records and reuse E3 source files. | [e234.py](final_exe/e234.py) |
| E5 | Request latency, power, and energy from the 100 ms campaign with ten repeats per image condition. | [e5.py](final_exe/e5.py) |
| E6 | Latency and model rankings across 384/768 px caps and 16/32/48/64 output tokens, with five measured repeats per image. | [e6.py](final_exe/e6.py) |

The edge workloads use COCO images `000000000139.jpg`, `000000000285.jpg`,
and `000000000632.jpg`. E1 uses image 139 only.

## Measurement boundaries

Request latency starts at image loading and ends when output text decoding
completes. Model loading and warm-ups are recorded separately. The five timed
stages are preprocessing, vision encoding, multimodal projection and
preparation, LLM prefill, and generation.

E5 uses Jetson module input power and the sum of monitored Raspberry Pi PMIC
output rails. Report these measurement boundaries separately. See the
[energy measurement guide](final_exe/README.md#energy-measurement) for coverage
rules and integration windows.