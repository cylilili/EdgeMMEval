# Experiment 25 — Qwen and Smol Caption Token Limit Sweep

- Date: 2026-11-16.
- Models: Qwen/Qwen3-VL-2B-Instruct and HuggingFaceTB/SmolVLM2-500M-Video-Instruct.
- Configuration: captioning, 384 px external longest-side limit, MPS FP16, natural stopping, stage profiling enabled.
- Output limits: 16, 32, 64, 80, 88, 96, 100, 104, 112, 120, 128, 160, and 192 new tokens.
- Execution: one unmeasured warm-up and 10 measured requests for each model and limit.
- Raw records: 26 JSON files and 26 logs in [qwen_2b/sweep/](qwen_2b/sweep/) and [smol_500m/sweep/](smol_500m/sweep/).
- Input set: [10 COCO images from experiment 15](../15_three_model_sweeps_20261031_153748/images.txt), in the recorded order.
- Report: [summary_metrics.png](summary_metrics.png).
