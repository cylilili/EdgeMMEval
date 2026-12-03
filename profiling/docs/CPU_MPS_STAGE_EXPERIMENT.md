# CPU / MPS FP32 stage profiling — preparation only

No models/processors loaded or downloaded, and no device checks, warmups or inference performed while preparing this experiment. Default/--dry-run uses standard-library plan construction only. --execute is required to launch model workers. --analyze only reads saved experiment files and renders figures.

## Fixed configuration

- Qwen/Qwen3-VL-2B-Instruct, revision 89644892e4d85e24eaac8bacfd4f463576704203.
- HuggingFaceTB/SmolVLM2-500M-Video-Instruct, revision 7b375e1b73b11138ff12fe22c8f2822d8fe03467.
- Source: experiment19 metadata/config evidence for the original Phase4 checkpoints. Original Phase4 did not pin/save revisions; these are the recovered local snapshots. The pinned processor dictionaries, full chat templates and original caption prompt are copied into plan.json and checked when loading locally cached models.
- Ten-image fixed cohort: configs/fixed_length_phase4_images.json, verified against all three Phase4 result lists and image hashes. IDs: 139,285,632,724,776,785,802,872,885,1000 (12 digits).
- CPU and MPS on the same Mac; both FP32, eager, batch 1, eval and inference_mode, external longest-side thumbnail cap 384. Actual parameter and input devices/dtypes and attention backends are checked and saved.
- Fixed actual new length16: min_new_tokens=max_new_tokens=16, greedy, one beam, use_cache=True. EOS suppressed before N; forced EOS/BOS, time/string stops disabled. Counts include special tokens. All output IDs and text saved. Length mismatch is a validation exception. CPU/MPS differing text/IDs is recorded and is not automatically a failure.
- CPU intra-op threads4, inter-op1, set for BOTH devices before loading. OMP_NUM_THREADS and MKL_NUM_THREADS set in workers. Actual values saved. Override --cpu-threads only before starting a fresh experiment; resume must match.
- All stage hooks ON. No request memory sampler thread or periodic OS probes. Boundary snapshots: before load, before warmup/formal block, after attempt; requests refer to attempt metadata. Driver allocation is not physical residency, system swap does not attribute request-specific swap I/O.

## Schedule

| Process | Model | Device | Round | Image order |
|---|---|---|---|---|
| 1 | Qwen | CPU | 1 | Fixed list forward |
| 2 | Qwen | MPS | 1 | Forward |
| 3 | Smol | CPU | 1 | Forward |
| 4 | Smol | MPS | 1 | Forward |
| 5 | Smol | MPS | 2 | Fixed list reverse |
| 6 | Smol | CPU | 2 | Reverse |
| 7 | Qwen | MPS | 2 | Reverse |
| 8 | Qwen | CPU | 2 | Reverse |

One model per fresh process; strictly serial. Wait30 seconds after successful exit before next process. Every process first makes ONE full image139 fixed16-token warmup using the identical function and settings; save it separately. Normal completion: 8 warmups + 80 formal requests. Recovery repeats the same warmup in every restarted process and flags recovery context. No automatic sample removal or extra repeats.

## Measurement audit

Uses pipeline_profile.ModuleTimer, calculate_preprocessing_stage and decompose_stage_timings. CPU clocks use perf_counter with a no-op synchronizer, never MPS synchronization. MPS uses torch.mps.synchronize at boundaries and hook entry/exit; timings are synchronized host wall intervals, not device kernel times.

Independent TOTAL: start after request-start synchronization, before image open/RGB/thumbnail. Includes processor, transfer, cast, generate, text decode, request-end synchronization. End clock sampled directly. Model loading, metadata checks, JSON/log writes and OS snapshots outside. No total inferred by summing stages.

- Preprocessing: directly timed through processor and device transfer, ending after synchronization.
- Qwen Vision: visual parent minus main merger + three DeepStack merger intervals. All other nested hook/synchronization overhead remains. Smol Vision: vision_model timer; connector is separate.
- Projection/preparation: first root forward minus Vision minus first language and LM head. Includes projection modules, embedding preparation and residual Python/hook/sync costs; not pure projection.
- LLM Prefill: first language forward plus first LM-head interval. First-token logits belong here; token selection is Generation.
- Generation: total minus preprocessing minus first root forward. Includes subsequent forwards, loop control, token selection, final text decode, setup outside first forward and remaining synchronization costs; not pure token-forward compute.

Root/language/vision hooks are nested. Never sum their raw totals. Decomposition removes the explicit overlaps above. Raw module call counts/durations are saved separately. Stage closure follows from residual construction and is not evidence of correct causal attribution. CPU and MPS synchronize differently by necessity; instrumented ratios must not be presented as uninstrumented device speedups.

## Errors and recovery

Slow requests (>=2x earlier same-condition observation) are flagged only and continue. All records retained. Real exceptions preserve request context/error.json, metadata, logs and completed files; no dtype/watermark changes or empty_cache. Request results are saved before stage decomposition so decomposition errors also retain raw timing/IDs. Resume reruns missing/incomplete measurements, backing up incomplete raw records in the new attempt; completed invalid-length results remain saved and invalid, not silently rerun. Plans/source hashes must match. A force kill may leave no final snapshot. Do not run two coordinators into the same output directory.

## Manual commands

Plan only:

```bash
cd /Volumes/thinkplus/MyEdgeMMEval/EdgeMMEval &&
source env-profile312/bin/activate &&
python profiling/mac_ex/cpu_mps_stage_comparison.py --output-dir profiling/results/22_cpu_mps_fp32_stages --cpu-threads 4 --dry-run
```

Formal experiment:

```bash
cd /Volumes/thinkplus/MyEdgeMMEval/EdgeMMEval &&
source env-profile312/bin/activate &&
python profiling/mac_ex/cpu_mps_stage_comparison.py --output-dir profiling/results/22_cpu_mps_fp32_stages --cpu-threads 4 --execute
```

Resume:

```bash
cd /Volumes/thinkplus/MyEdgeMMEval/EdgeMMEval &&
source env-profile312/bin/activate &&
python profiling/mac_ex/cpu_mps_stage_comparison.py --output-dir profiling/results/22_cpu_mps_fp32_stages --cpu-threads 4 --execute --resume
```

Read-only analysis (partial runs allowed):

```bash
cd /Volumes/thinkplus/MyEdgeMMEval/EdgeMMEval &&
source env-profile312/bin/activate &&
python profiling/mac_ex/cpu_mps_stage_comparison.py --output-dir profiling/results/22_cpu_mps_fp32_stages --analyze
```

## Outputs

requests/: formal raw JSON with independently measured total, stages, raw nested hook timings, full output IDs/text, length check and actual input shape/device/dtype/masks. attempts/: warmups, errors, boundary states, load duration, actual threads, parameter device/dtype, backend and effective generation config. Existing results remain untouched.

Analysis: total_and_stages.png (total comparison + absolute stacked stages), stage_seconds_and_shares.png (absolute seconds beside every percentage), repeats.png (per-image repeated requests/variation), cpu_mps_ratios.png (same-image/round CPU/MPS total and five-stage ratios), analysis.json (counts, missing pairs, cross-device normalized input comparison and output-ID equality). Plots/tables explicitly say stage profiling ON and not unprofiled performance. Aggregates use available valid-length measurements; inspect counts and repeats before comparing means. Differences in cross-device generated IDs can affect compute after initial tokens and must be considered when interpreting ratios.
