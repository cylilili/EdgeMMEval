# Experiment 23 — Qwen3-VL-2B Resolution Sweep, 10 Rounds

- Date: 2026-11-16.
- Model: Qwen/Qwen3-VL-2B-Instruct.
- Configuration: classification, 16-token limit, MPS FP16, stage profiling enabled.
- External longest-side limits: 224, 384, 512 px, and original size.
- Execution: one process per size, one unmeasured warm-up per process, then 10 passes through the same 10 images.
- Raw records: four JSON files and four logs in [sweep/](sweep/), covering 400 measured requests.
- Input set: [10 COCO images from experiment 15](../15_three_model_sweeps_20261031_153748/images.txt), in the recorded order.
- Report: [summary_metrics.png](summary_metrics.png).
