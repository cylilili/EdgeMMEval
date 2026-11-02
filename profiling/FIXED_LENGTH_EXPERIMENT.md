# Fixed generation length comparison — preparation only

Historical experiment20 (three images, 48 requests). For the current ten-image, 160-request entry and slow-request flag-only policy, use `FIXED_LENGTH_10_IMAGES.md`. Preserve experiment20 results; do not resume them with the new schedule.

No device execution has been performed for this experiment. Default and `--dry-run` read saved JSON and source hashes only. Heavy imports and loading are inside the explicit worker execution path. Analysis imports plotting libraries only.

## Fixed workload

Pinned model IDs, revisions, image processors and full chat templates are copied from experiment 19 metadata, which identifies the checkpoints used by the original three-model sweep. The original sweep itself did not pin/save revisions: these are recovered local snapshot revisions, not proof of historical pinning.

- Qwen/Qwen3-VL-2B-Instruct @ 89644892e4d85e24eaac8bacfd4f463576704203
- HuggingFaceTB/SmolVLM2-500M-Video-Instruct @ 7b375e1b73b11138ff12fe22c8f2822d8fe03467
- Transformers 5.2.0 required. MPS, FP16, eager, batch 1, eval/inference_mode, external thumbnail cap 384. Processor and internal visual budgets unchanged.
- Exact caption prompt: "Describe the visible objects and their spatial relationships in this image in two or three sentences. Do not speculate about things that are not visible."
- Greedy, one beam, use_cache=True, min_new_tokens=max_new_tokens=N. EOS IDs remain configured: min_new_tokens suppresses them before N. Forced EOS/BOS, stop strings and max_time are explicitly disabled. No custom stopping criteria, assistant, beam early stopping or user stop callback. Actual counts include special tokens; failures remain saved and stop execution.
- Local installed source: generation/utils.py:1257 (minimum-new-token processor), :1283 (forced EOS), :1395–1420 (maximum length, max_time, strings, EOS criteria). Length validity still requires device smoke verification.

## Complete formal schedule

In each group the image IDs below are suffixes of 12-digit IDs. Every process loads one model and exits before the next. A 30-second wait follows each successful process except the last.

| Process | Round/model | Exact formal request sequence: length:image |
|---|---|---|
| 1 | R1 Qwen | 16:139,776,802; 64:776,802,139; 128:802,139,776; 256:139,776,802 |
| 2 | R1 Smol | Same as P1 |
| 3 | R2 Smol | 256:802,776,139; 128:776,139,802; 64:139,802,776; 16:802,776,139 |
| 4 | R2 Qwen | Same as P3 |

Each new process first performs four complete warmups: image139 at N=16,64,128,256, ascending, with identical processing and length control. Thus 16 warmups plus 48 formal requests. All warmups and slow first requests are retained. Each formal request is measured once per round. This balances reversal, not every possible ordering effect.

Smoke: separate output directory, Qwen then Smol, image802, N=8; each process performs one full N=8 warmup and one measured smoke request. These two requests are not part of the 48 formal observations.

## Timing, diagnostics and failure handling

Reuse minimal_smol_baseline.run_request. Its optional post-input callback is disabled for old callers. Total includes image open/RGB/thumbnail, processor, transfer, FP16 cast, generate and final text decode. Synchronize before/after the request and retain the old preprocessing boundary sync. No stage hooks, sampler threads, periodic OS probes or per-token diagnostic copies. Small input/output checks, view filtering checks and JSON writes occur after timing. No full CPU pixel tensor is retained for diagnostics.

Each attempt records system/physical memory/software/parameters and boundary snapshots before loading, before the warmup/formal block, and after the attempt. Per-request files reference that attempt metadata; there are no per-request OS snapshots. Allocation metrics are not physical residency; swap is system-wide context, not request-specific swapping.

Requests are saved atomically individually. OOM, interruption and length failures preserve prior files, log and attempt error metadata. No automatic cache clearing, dtype/watermark changes, retries or additional requests. A subsequent same-condition latency at least 2x the previous observation triggers a conservative manual-review stop; this is an operational guard, not a statistical claim. A >10% max/min repeat difference is flagged during analysis, not a universal stability criterion.

Resume only with an identical plan/source hashes. Completed request IDs are skipped, including recorded failed-length requests (they remain invalid for analysis). Incomplete requests are retried only by explicit resume, in a new attempt directory. Every recovered process repeats its warmups; interpret resumed data with this changed context. A failed configuration is not silently repaired. A force-killed process may lack its final snapshot; partial results and log remain available.

## Commands (run manually on the Mac)

Plan only; no loading and no output directory creation:

```bash
cd /Volumes/thinkplus/MyEdgeMMEval/EdgeMMEval &&
source env-profile312/bin/activate &&
python profiling/fixed_length_comparison.py --mode formal --output-dir profiling/results/20_fixed_length_formal --dry-run
```

Separate smoke test:

```bash
cd /Volumes/thinkplus/MyEdgeMMEval/EdgeMMEval &&
source env-profile312/bin/activate &&
python profiling/fixed_length_comparison.py --mode smoke --output-dir profiling/results/20_fixed_length_smoke --execute
```

Formal experiment (only after reviewing smoke results):

```bash
cd /Volumes/thinkplus/MyEdgeMMEval/EdgeMMEval &&
source env-profile312/bin/activate &&
python profiling/fixed_length_comparison.py --mode formal --output-dir profiling/results/20_fixed_length_formal --execute
```

Analysis only (also works on partial runs):

```bash
cd /Volumes/thinkplus/MyEdgeMMEval/EdgeMMEval &&
source env-profile312/bin/activate &&
python profiling/fixed_length_comparison.py --output-dir profiling/results/20_fixed_length_formal --analyze
```

Explicit recovery:

```bash
cd /Volumes/thinkplus/MyEdgeMMEval/EdgeMMEval &&
source env-profile312/bin/activate &&
python profiling/fixed_length_comparison.py --mode formal --output-dir profiling/results/20_fixed_length_formal --execute --resume
```

For smoke analysis, replace the analysis output directory with `profiling/results/20_fixed_length_smoke`.

## Reading results

`requests/*.json`: all formal/smoke requests, actual lengths, full IDs, text, shapes/masks, view counts, metadata and timings. `attempts/*/warmup_n*.json`: warmups. `attempts/*/metadata.json`: model loading time, actual settings, resolved generation configuration by N, boundary states and errors. Process logs never overwrite earlier logs.

Analysis outputs: three `latency_IMAGEID.png` curves using actual generated lengths and all repeat points, `repeats.png`, `warmups.png`, `crossings.png`, and machine-readable `analysis.json`. A ranking requires matching IDs/input metadata, correct lengths, <=10% repeat range, and separated observed latency ranges whose gap exceeds within-condition variation. Adjacent eligible lengths with opposite rankings identify candidate crossing intervals. Otherwise report no observed crossover across the complete 16–256 range or uncertainty/incompleteness. No interpolation-derived precise crossover, larger lengths, extra experiment or learned router is launched. Full pixel values and real encoder intermediate tensors are not compared.
