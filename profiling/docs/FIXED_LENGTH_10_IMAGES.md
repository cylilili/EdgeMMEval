# Fixed-length comparison: ten Phase4 images

See the saved formal run in the [results index](../results/README.md#mac-experiments).

## Cohort and workload

`docs/configs/fixed_length_phase4_images.json` fixes the common image order from all three original Phase4 caption result files and records source/file SHA256 hashes:

139, 285, 632, 724, 776, 785, 802, 872, 885, 1000 (each padded to 12 digits).

Models/revisions, processor configuration, caption prompt and chat templates remain pinned to the existing experiment-19 evidence. Compare Qwen/Qwen3-VL-2B-Instruct and HuggingFaceTB/SmolVLM2-500M-Video-Instruct only. MPS, FP16, eager, batch 1, 384 external cap, eval/inference_mode; no stage hooks or request memory sampling threads. No internal visual budget changes.

Formal: 2 models × 10 images × 4 actual lengths (16,64,128,256) × 2 repeats = 160 measured requests. Every new process performs one full warm-up on image139 at each length ascending (four warmups, sixteen total normally), saved separately. Resume performs warmups again in each restarted process; extra warmups are also retained.

## Balanced schedule

Let C be the fixed ten-image list. Round 1 uses ascending lengths and rotates C left by 0,1,2,3 positions respectively for N=16,64,128,256. Round 2 reverses the entire 40-request sequence, including length groups and images within groups.

1. Qwen round 1, 40 formal requests.
2. Smol round 1, 40 formal requests.
3. Smol round 2, 40 formal requests.
4. Qwen round 2, 40 formal requests.

Processes run serially with 30 seconds between successful process exits and the next launch. Each process has the same warmup rule. Exact request IDs/order are saved in `docs/configs/fixed_length_10_images_formal_plan.json` and each experiment's `plan.json`.

Smoke remains deliberately small: only image802 at N=8, one warmup and one measured request per model, serial Qwen then Smol. These two smoke requests are not part of the 160 formal measurements.

## Validation and failure policy

Length controls remain min_new_tokens=max_new_tokens=N, greedy, one beam, use_cache=True; disable forced EOS/BOS, stop strings and time-based stopping. Actual counts include special tokens. Length mismatch is saved and treated as an actual validation exception.

A request >=2x slower than its previous same-condition measurement receives `slow_request_flag=true`, is saved and CONTINUES. Slow-only requests never trigger an exception or automatic retry. With no previous observation this flag is unavailable/false, not evidence of stability. Analysis also flags >10% max/min variation; this is a preliminary screen, not a statistical standard.

Actual errors (OOM, changed inputs, length mismatch, interruption, loading/config errors) are separate from slow flags: `attempts/*/error.json`, metadata and process logs preserve the context and all completed request files. Stop on actual exceptions rather than altering settings or continuing in a potentially broken device state. No cache clearing, precision/watermark changes or automatic experiment expansion.

Explicit resume skips saved request IDs, reruns the common warmups in a new attempt, and runs missing requests only. A failed-length request already saved remains invalid and is not silently overwritten/retried. Interrupted requests without a final atomic JSON are missing and can be rerun. Plans and source hashes must match. Do not resume old experiment20 using this new 160-request schema; preserve it and use experiment21.

## Run or analyze

From the repository root, activate the environment described in the
[setup guide](../README.md#setup). The current plan builders read the saved
Phase 4 cohort and processor metadata in experiments 15 and 19. The cohort
manifest paths are relative to the repository root. Start a fresh output
directory for a new plan. Archived plans retain their original paths
and source hashes.

Preview a new run:

```bash
python profiling/mac_ex/fixed_length_comparison.py --mode formal \
  --output-dir profiling/results/mac_fixed_length_repeat --dry-run
```

Replace `--dry-run` with `--execute` to collect new measurements. Add
`--resume` to continue only the missing requests. Use `--mode smoke` with a separate output directory for a short run. Keep the saved plan fixed when resuming the formal run.

Rebuild the analysis for the recorded run using a temporary copy:

```bash
analysis_copy=$(mktemp -d)
cp -R profiling/results/21_fixed_length_10_images_formal/. "$analysis_copy/"
python profiling/mac_ex/fixed_length_comparison.py --output-dir "$analysis_copy" --analyze
```

## Analysis outputs

Ten per-image actual-length/total-latency plots include every saved repeat. `repeats.png` and `analysis.json` show all 80 model/image/length conditions, including missing repeats; missing comparisons are not labeled as matching inputs/IDs. `warmups.png` retains warmup history. `crossings.png` gives per-image candidate crossings or explicit uncertainty/no crossover. Check actual length, input metadata, output IDs and repeatability first. An eligible ranking also requires the between-range gap to exceed the larger within-condition range. No forced conclusion from missing data or high variation, and no generalization claim from this fixed cohort.
