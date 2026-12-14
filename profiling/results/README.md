# Profiling results

This repository includes selected summary tables and paper figures. The full
local archive contains individual request profiles, raw power traces, warm-ups,
failures, and provenance records. The plotting scripts require that archive.

| Experiment | Role in the paper | Published tables |
| --- | --- | --- |
| [E1_2](Edge_Results/E1_2/) | Deployment feasibility and memory | `feasibility_matrix.csv`, `formal_summary_first5.csv` |
| [E3](Edge_Results/E3/) | Resolution and output-length scaling, including the E2 baseline at 384 px and 16 output tokens | `configuration_results.csv`, `effective_visual_inputs.csv`, `scaling_ratios.csv` |
| [E4](Edge_Results/E4/) | Stage speedup for matched workloads | `stage_speedup.csv` |
| [E5](Edge_Results/E5/) | Request energy and phase breakdown at 100 ms, with ten repeats per image condition | `configuration_results.csv`, `jetson_paired_efficiency.csv`, `sampling_validation.csv`, `stage_energy_coverage.csv` |
| [E6](Edge_Results/E6/tables/) | Latency, dominant stages, and model rankings | `configuration_summary.csv`, `matched_model_comparisons.csv` |

## Local archive sources

- For E1_2, use `all_runs.csv` and the selected `source/e1.json` and
  `source/profile.json` files to trace the deployment matrix.
- E2 selects records from E3. E4 also reuses E3 records. For an E4
  `archived_file` entry, read the matching relative path under `E3/` and
  verify it with the size and SHA-256 from the E4 manifest. E4 retains its
  own condition index, request table, and failure records.
- E5 retains individual request profiles, raw power traces, and coverage
  flags. Use valid energy windows for energy comparisons and keep failed
  or invalid measurements in the coverage counts.
- E6 retains the session plans, selected attempts, and request profiles
  for the two latency sessions.

The [paper figures directory](Edge_Results/paper_figures/) contains the
results figures and their CSV data. See the [plotting guide](../analysis/paper/README.md)
for figure inputs and calculation details. Legacy runs and supplementary
figures are stored in the separate local archive.
