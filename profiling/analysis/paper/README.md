# Paper figures

The [results archive](../../results/README.md) provides the saved inputs.
The plotting scripts use existing measurements and run independently with
Matplotlib's noninteractive Agg backend.

## Regenerate figures

From the repository root, use Python 3.10+ with NumPy 1.24+, pandas 2.0+, and
Matplotlib 3.8+. Use a fresh output directory to preserve the saved paper figures.

```bash
figure_dir=$(mktemp -d)
python profiling/analysis/paper/plot_latency.py --output-dir "$figure_dir"
python profiling/analysis/paper/plot_energy.py --output-dir "$figure_dir"
```

The latency script exports nine figures and the energy script exports four.
Each export includes a PNG and a CSV of the plotted values.
`stage_contributions` also has a PDF export.

## Paper figures and inputs

| Figure | Export | Data and calculation |
| --- | --- | --- |
| 1 | `deployment_feasibility` | E1_2. Show completion, memory-guard stops, and allocator errors by model, precision, and hardware. |
| 4 | `stage_contributions` | E3 baseline, image 139 at 384 px and 16 output tokens. Divide mean stage time by mean request time over ten requests per INT4 model and backend. |
| 5 | `effective_visual_workload` | E3, image 139. Show visual placeholder counts and matched 768/384 ratios of median vision and prefill times. |
| 6 | `dominant_stages` | E3. Compare 16 and 64 output tokens within matched image conditions. Mark missing and unpaired measurements. |
| 7 | `hardware_speedup` | E4 `stage_speedup.csv`. Summarize matched per-image stage ratios with medians and observed ranges. |
| 8 | `model_ranking` | E6. Plot the Qwen-to-Smol mean latency ratio on Jetson CPU and mark the crossover interval between measured lengths. |
| 9 | `latency_components` | E6, Jetson CPU. Subtract Smol mean latency from Qwen mean latency by stage and workload. |
| 10 | `cuda_energy_reduction` | E5, 100 ms. Pair Jetson CPU and CUDA requests with valid energy and summarize latency, power, and energy ratios. |
| 11 | `phase_energy_distribution` | E5, 100 ms. Compare energy shares for the two contiguous inference phases using phase-valid requests. |
| 12 | `latency_energy_ranking` | E5, 100 ms. Compare Qwen-to-Smol latency and energy ratios on Jetson CPU using matched valid repeats. |

Figures 2 and 3 are methodology illustrations. The scripts also export
`model_ranking_all_modes`, `latency_variability`, and `energy_scaling` as
supplementary analyses.

## Provenance and inclusion

- E3 and E4 retain their own selection tables, source manifests, and failure
  records. E4 reads the shared raw profiles from E3 and verifies them against
  the E4 manifest. E3 coverage counts the shared requests once.
- E6 uses the archived plans and selected attempts to verify request counts,
  warm-ups, and configuration means.
- E5 energy figures use the 100 ms campaign. Pair eligible requests within
  the same measurement boundary. Keep invalid energy windows in the coverage
  records and use only valid windows for energy comparisons.
- Performance and energy figures use INT4. Figure 1 includes FP32 and INT4
  to show deployment feasibility.