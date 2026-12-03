# Mac baseline experiments

This procedure covers the early Qwen3-VL classification and captioning
sweeps on Apple M2. Follow the [environment setup](../README.md#setup) and
run commands from the repository root. See the [results index](../results/README.md#mac-experiments)
for the later five-stage and model comparison results.

## 1. Create an experiment directory

Set a fresh identifier for your Qwen repeat.

```bash
EXPERIMENT_ID="mac_qwen3vl_repeat_$(date +%Y%m%d_%H%M%S)"
EXPERIMENT_DIR="profiling/results/${EXPERIMENT_ID}"
MODEL_ID="Qwen/Qwen3-VL-2B-Instruct"

mkdir -p "$EXPERIMENT_DIR/sweep" "$EXPERIMENT_DIR/stability"
```

Use the same terminal for the commands below.

## 2. Run a one-image pilot

Run a pilot before a new model or a memory-intensive configuration:

```bash
python profiling/mac_ex/single_image.py \
  --model-id "$MODEL_ID" \
  --image-dir profiling/pics/coco \
  --max-images 1 \
  --task caption \
  --device mps \
  --dtype float16 \
  --max-image-side 224 \
  --max-new-tokens 64 \
  --memory-sample-interval-ms 10 \
  --output "$EXPERIMENT_DIR/pilot_caption.json"
```

Confirm that the command completes and that `answer` is nonempty in the JSON.
Pilot files stay at the experiment root, so they are not included in the formal
summary report.

## 3. Resolution scaling

This group runs classification and captioning at 224, 384, 512, 768, and
original resolution. It is the only group that records system Swap and memory
pressure. Swap is a system-wide cumulative value, so begin from a known low-Swap
state if the goal is to identify a pressure threshold.

Check current Swap first:

```bash
/usr/sbin/sysctl vm.swapusage
```

Define this helper in the current terminal:

```bash
capture_resolution_run() {
  local output="$1"
  shift
  local prefix="${output%.json}"

  /usr/sbin/sysctl vm.swapusage > "${prefix}_swap_before.txt"
  /usr/bin/memory_pressure -Q > "${prefix}_pressure_before.txt"

  python profiling/mac_ex/single_image.py "$@" --output "$output"
  local run_exit=$?

  /usr/sbin/sysctl vm.swapusage > "${prefix}_swap_after.txt"
  /usr/bin/memory_pressure -Q > "${prefix}_pressure_after.txt"

  return $run_exit
}
```

Run all ten configurations:

```bash
for resolution in 224 384 512 768 0; do
  if [[ "$resolution" == "0" ]]; then
    tag="original"
  else
    tag="$resolution"
  fi

  capture_resolution_run \
    "$EXPERIMENT_DIR/sweep/resolution_cls_${tag}.json" \
    --model-id "$MODEL_ID" \
    --image-dir profiling/pics/coco \
    --max-images 10 \
    --task classification \
    --device mps \
    --max-image-side "$resolution" \
    --max-new-tokens 16 \
    --memory-sample-interval-ms 10

  capture_resolution_run \
    "$EXPERIMENT_DIR/sweep/resolution_cap_${tag}.json" \
    --model-id "$MODEL_ID" \
    --image-dir profiling/pics/coco \
    --max-images 10 \
    --task caption \
    --device mps \
    --max-image-side "$resolution" \
    --max-new-tokens 64 \
    --memory-sample-interval-ms 10
done
```

If a larger setting may exhaust memory, test that setting with `--max-images 1`
and a separate pilot filename before running the ten-image configuration.

## 4. Generation length

Captioning is used because classification normally stops after only a few
tokens. The report fits latency against the actual generated-token count.

```bash
for tokens in 16 32 64 128; do
  python profiling/mac_ex/single_image.py \
    --model-id "$MODEL_ID" \
    --image-dir profiling/pics/coco \
    --max-images 10 \
    --task caption \
    --device mps \
    --max-image-side 384 \
    --max-new-tokens "$tokens" \
    --memory-sample-interval-ms 10 \
    --output "$EXPERIMENT_DIR/sweep/generation_cap_${tokens}.json"
done
```

## 5. Sample scaling and stability

The image directory must contain at least 50 images. Both sample sizes use
original resolution. Swap is intentionally not collected for this group.

```bash
for n in 10 50; do
  python profiling/mac_ex/single_image.py \
    --model-id "$MODEL_ID" \
    --image-dir profiling/pics/coco \
    --max-images "$n" \
    --task classification \
    --device mps \
    --max-image-side 0 \
    --max-new-tokens 16 \
    --memory-sample-interval-ms 10 \
    --output "$EXPERIMENT_DIR/stability/classification_n${n}.json"

  python profiling/mac_ex/single_image.py \
    --model-id "$MODEL_ID" \
    --image-dir profiling/pics/coco \
    --max-images "$n" \
    --task caption \
    --device mps \
    --max-image-side 0 \
    --max-new-tokens 64 \
    --memory-sample-interval-ms 10 \
    --output "$EXPERIMENT_DIR/stability/caption_n${n}.json"
done
```

This group is optional. If it is omitted, the report simply leaves out the
sample-scaling table.

## 6. Hardware backend comparison

Run this group only when a CPU-versus-MPS comparison is needed. Swap is not
collected or attributed to these runs.

```bash
for device in mps cpu; do
  python profiling/mac_ex/single_image.py \
    --model-id "$MODEL_ID" \
    --image-dir profiling/pics/coco \
    --max-images 10 \
    --task classification \
    --device "$device" \
    --max-image-side 384 \
    --max-new-tokens 16 \
    --memory-sample-interval-ms 10 \
    --output "$EXPERIMENT_DIR/sweep/hardware_cls_${device}.json"

  python profiling/mac_ex/single_image.py \
    --model-id "$MODEL_ID" \
    --image-dir profiling/pics/coco \
    --max-images 10 \
    --task caption \
    --device "$device" \
    --max-image-side 384 \
    --max-new-tokens 64 \
    --memory-sample-interval-ms 10 \
    --output "$EXPERIMENT_DIR/sweep/hardware_cap_${device}.json"
done
```

With `--dtype auto`, MPS uses FP16 and CPU uses FP32. Therefore, default
speedup includes both backend and precision differences. Use `--dtype float32`
on both backends only when a precision-controlled comparison is required.

## 7. Generate the PNG report

Generate the report for one experiment directory:

```bash
python profiling/analysis/summarize_results.py \
  --experiment-dir "$EXPERIMENT_DIR"
```

The script reads `sweep/*.json` and, when present, `stability/*.json`. It
writes `summary_metrics.png` in the experiment directory. Add `--no-show`
to skip opening the image in the system viewer.

Only available groups are rendered. Hardware and stability results are not
required. All JSON files included in one report must use the same model.

The older explicit-directory interface remains available:

```bash
python profiling/analysis/summarize_results.py \
  --input-dir "$EXPERIMENT_DIR/sweep" \
  --stability-dir "$EXPERIMENT_DIR/stability" \
  --output "$EXPERIMENT_DIR/summary_metrics.png"
```

## 8. Document the experiment

Add a short `README.md` inside the experiment directory. Record:

- date and model ID;
- device and dtype;
- included and intentionally skipped groups;
- sample source and sample counts;
- failures, empty outputs, or out-of-memory settings;
- the report regeneration command.

Then add one row to [the results index](../results/README.md).

## 9. Repeatability

For a direct repeat, keep these fixed:

- model ID, prompt, image directory, and sorted image order;
- `--max-images`, `--max-image-side`, and `--max-new-tokens`;
- backend, dtype behavior, and 10 ms MPS sampling interval;
- one unmeasured warm-up and batch size 1;
- power connection and background application load where possible;
- sequential execution; do not run experiments in parallel.

For a swap-threshold repeat, start with low swap usage. A 768 px cap
preserves the original size of each image whose longest side is at most 768 px.

## 10. Measurement notes

- Image loading, RGB conversion, and optional resizing happen before timing.
- Preprocessing, device transfer, generation, decoding, and synchronization are
  included in per-image latency.
- Model loading time is stored separately.
- Warm-up requests are excluded from reported statistics.
- `max_new_tokens` is an upper limit; actual generated tokens are recorded.
- P90 and P99 use the nearest-rank method.
- CUDA uses native peak-memory counters.
- MPS peak memory is estimated by periodic sampling because PyTorch MPS does
  not expose an equivalent native peak counter.
- Post-request allocated-memory trends help detect live-allocation growth.
  Metal driver-memory growth can also reflect reusable allocator pools and does
  not by itself establish a leak.
- Swap is system-wide. Interpret before/after changes alongside initial swap,
  memory pressure and other system activity.
- Classification uses a fixed ten-label prompt on COCO images and does not
  measure COCO classification accuracy.

## 11. Model-specific notes

### Qwen3-VL-2B

This is the default model and the reference configuration for the commands
above.

### SmolVLM2-2.2B

The checkpoint is public but large. Its processor requires `num2words`, which
is included in `profiling/requirements.txt`. The script uses eager attention;
`flash-attn` is not required. On a 16 GB Mac, run a one-image pilot before
each larger resolution. An unsupported setting is a feasibility result and
should not be replaced silently with a different dtype.

### Gemma 3n E2B

The Hugging Face checkpoint is separate from Ollama weights and requires model
license acceptance. If direct MPS loading fails, `--load-on-cpu-first` loads
on CPU before moving to MPS. This can still require substantial unified memory.
The 2026-10-17 pilots in Experiment 05 generated empty pad-only output under the
tested configuration; they are diagnostics, not valid caption benchmarks.
