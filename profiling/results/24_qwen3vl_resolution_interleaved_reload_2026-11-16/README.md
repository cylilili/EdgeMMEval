# Experiment 24 — Qwen3-VL-2B Interleaved Resolution Sweep

- Date: 2026-11-16.
- Model: Qwen/Qwen3-VL-2B-Instruct.
- Configuration: classification, 16-token limit, MPS FP16, stage profiling enabled.
- Execution: 10 rounds with counterbalanced order across 224, 384, 512 px, and original size.
- Each size in each round uses a fresh Python process and model load, followed by one unmeasured warm-up and 10 measured requests.
- Raw records: 40 JSON files and 40 logs in [sweep/](sweep/), grouped by round.
- Input set: [10 COCO images from experiment 15](../15_three_model_sweeps_20261031_153748/images.txt), in the recorded order.
- Report: [summary_metrics.png](summary_metrics.png).
- Execution order: [plan.json](plan.json).
