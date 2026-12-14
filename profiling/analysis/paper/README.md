# EdgeMMEval paper figures

## Run from the repository root

Use Python 3.10+ with NumPy 1.24+, pandas 2.0+ and Matplotlib 3.8+.

```bash
python -m pip install 'numpy>=1.24' 'pandas>=2.0' 'matplotlib>=3.8'
python profiling/analysis/paper/plot_latency.py
python profiling/analysis/paper/plot_energy.py
```

Each script runs independently with Matplotlib's noninteractive Agg backend.
They read the local archive and need only the analysis packages above. The
default destination is `profiling/results/Edge_Results/paper_figures/`.
Both commands accept `--output-dir PATH` to change it. Each figure is exported
as a 300 dpi PNG and a CSV with the
plotted values, units in field names, grouping keys and available provenance.
Source paths in the CSVs are relative to the corresponding experiment
directory under [Edge_Results](../../results/Edge_Results/).

## Archive and inclusion rules

- **E1_2** uses `feasibility_matrix.csv` and `all_runs.csv` as the selected formal run index, with `analysis_policy.json` and `source_manifest.{json,csv}` as archive metadata. The script checks the archived `source/e1.json` status and the first five measured entries of each successful `source/profile.json` in acquisition order. All 18 INT4/FP32 matrix cells are reported. The four FP32 failures retain their recorded memory-guard or allocator classification.
- **E3 and E4** use `configuration_results.csv` as the selected image-condition index, `analysis_policy.json` and `source_manifest.{json,csv}` for provenance, and `*/source/profile.json` for raw request timings. The script verifies source hashes and checks measured request identities and latencies against `requests.csv`. A usable image condition has ten exact-length measured repeats. Usable images in a partially completed process are retained. The E2 baseline is part of E3. The 500 eligible E4 records match E3 by source hash and request identity and enter only the E4 panel of the hardware figure.
- **E6** uses the two latency session plans in `raw/*/plan.json`, with `tables/configuration_summary.csv` as the selected attempt index. The selected `raw/*/*/*/*/attempt_*/status.json` and `profile.json` establish completion and supply timings. Each selected attempt contains three images, one warm-up per image and five measured rounds per image. The script cross-checks recomputed mean request latency with the archive summary and reports other attempts found under the planned configurations.
- **E5** uses the same archived condition, policy and manifest inputs as E3/E4. Raw `*/source/profile.json` files contain the measured latency, already integrated gross request energy, and actual power-window coverage fields. The requested interval must be 100 ms. The two contiguous phases use real timestamps from request start to first-forward end and from first-forward end to request end. Both phases must have reportable integrals on a request with valid total energy. Each phase must span at least five requested intervals and have at least three samples. Integrals use the archive's interpolated boundaries and maximum 0.5 s sample gap. The scripts use E5 exclusively for energy.

All performance and energy figures use INT4. The scripts report exclusions,
missing matches, and their available archive reasons to standard output.
Warm-ups, failed image conditions and nonselected retries are outside the
plotted data. Unexpected duplicate records, source discrepancies, inconsistent
token counts, invalid stage durations or timing closure failures raise explicit
errors. All eligible latency observations are retained, including the unusually
slow requests in the Pi 5 series. Energy validity is separate from completed
inference and invalid energy windows are excluded before energy pairing. Data
remain at batch size one throughout.

## Figure inputs and calculations

The archive paths below use the experiment-relative naming described above.
The first command generates eight figures and the second generates four.

| Figure | Source and calculation |
| --- | --- |
| `deployment_feasibility` | E1_2 selected `e1.json` and `profile.json`. Check first-five validity; show completed, memory guard and allocator error for each hardware, model and precision. |
| `stage_contributions` | E6 raw measured profiles. For Qwen3-VL-2B and SmolVLM2-500M at 384 px / 16 tokens, divide each mean stage latency by the mean end-to-end request latency. Each mean uses all 15 requests across the three images in a configuration. |
| `effective_visual_workload` | E3 raw profiles, image 139. Verify a consistent placeholder count per model/cap across available hardware, output lengths and repeats. For Qwen3-VL-2B, compute 768/384 ratios of the per-image median vision and prefill times at fixed hardware and output length. |
| `dominant_stages` | E6 raw profiles. The stage with the largest mean stage/mean request contribution determines the cell color and its contribution determines the percentage. E6 counts are paired across workloads after aggregation across images. The latency command also prints E3's corresponding paired counts, formed within each image condition. |
| `hardware_speedup` | E6 raw profiles supply Jetson CPU/CUDA stage ratios. Dots use ratios of configuration means over the three images. Lines span matched per-image median ratios across workloads and images. E4 raw profiles supply Pi 5 CPU/Jetson CPU generation ranges for the three INT4 models at 384 px / 16 tokens and 768 px / 64 tokens, paired by model, image and workload. |
| `model_ranking` | E6 raw profiles. Divide Qwen's mean request latency by SmolVLM2-500M's at each matching hardware and workload, with equal representation of the three images. The script reports reversals bracketed by adjacent measured output lengths and reversals between caps at fixed output length. |
| `latency_components` | E6 raw profiles, Jetson CPU. Subtract the SmolVLM2-500M configuration mean from the matched Qwen mean separately for each stage. Positive differences indicate longer Qwen stage time. |
| `latency_variability` | E6 raw profiles, Pi 5 CPU, SmolVLM2-500M, 384 px and 32/48/64 tokens. Divide each request's generation-stage seconds by its actual output count. Plot the recorded execution index separately within each source attempt. The original interleaving of images is preserved. |
| `cuda_energy_reduction` | E5 raw power records. Pair Jetson CPU/CUDA requests by model, precision, image, workload and repeat, with valid energy on both sides. Plot within-image medians of `100 × (1 − E_CUDA / E_CPU)`, `t_CPU / t_CUDA` and `P_CUDA / P_CPU`. |
| `phase_energy_distribution` | E5 raw contiguous power windows. For each phase, divide its sum by gross request energy summed over the same phase-valid repeats, within each image. Average those shares with equal image weight within a hardware/model/workload. SmolVLM2-2.2B on Jetson CUDA contributes image 139 only. |
| `energy_scaling` | E5 raw power records for Qwen3-VL-2B and SmolVLM2-500M. Pair 768 px / 64 tokens with 384 px / 16 tokens by model, hardware, precision, image and repeat, requiring valid energy on both sides. Plot the per-image median request ratio and the observed request-pair extrema. The CSV contains each pair. The two workloads change both cap and output length. |
| `latency_energy_ranking` | E5 raw latency and power records, Jetson CPU. For each image and workload, match repeat numbers with valid energy for both models, then take the ratio of per-model medians separately for latency and energy. Values below one favor Qwen and values above one favor SmolVLM2-500M. |

Coverage diagnostics report the number of completed image conditions and
measured requests, stage transitions, ranking reversal intervals, excluded
energy windows, and ranges for hardware and energy comparisons. Ranges are
observed minimum and maximum values. The Jetson INA3221 VDD_IN measures module
input. The Pi PMIC total is the sum of the monitored, uncalibrated output rails.
Ratios in the hardware and energy figures use the explicitly shown comparison
and energy remains within each measurement boundary.
