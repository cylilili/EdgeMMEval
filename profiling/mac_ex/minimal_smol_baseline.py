"""One Smol 2.2B process: image 802, one full warm-up, three timed requests.

No stage hooks, sampler threads or between-request OS probes. --execute is
required to load weights. Raw results are JSON; the concise report is a PNG.
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
import sys

PROFILING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROFILING_ROOT))

import torch
from PIL import Image

from diagnostic_capture import digest, input_metadata, model_metadata, snapshot, system_metadata, utc_now
from pipeline_profile import SMOL_MODEL_ID, audit_stage_hooks, prompt_for_task, versions


ROOT = PROFILING_ROOT.parent
IMAGE = ROOT / "profiling/pics/coco/000000000802.jpg"
REFERENCE = ROOT / "profiling/results/17_smol_hooks_abba_20261102_124421/runs/P2_off.json"
INPUT_KEYS = ("tensor_metadata", "input_ids", "input_ids_sha256", "effective_input_lengths",
              "attention_mask", "caller_passed_kv_cache")
DISABLED = [
    "Stage timing hooks remain OFF; no per-module or per-token timing instrumentation.",
    "The 10 ms request memory sampler thread and its start/stop synchronization are removed.",
    "Per-request OS probes and after-warm-up system probes are removed; only two whole-test boundary snapshots remain.",
    "Per-request MPS allocation/peak sampling is removed; MPS allocation is read only in the two test-boundary snapshots.",
    "Extra CPU processor tensor retention and full pixel/mask tensor hashes are removed.",
    "Between-request console output and diagnostic file writes are removed; results are written after the test.",
]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n")


def make_plan():
    workload = {"model": SMOL_MODEL_ID, "device": "mps", "dtype": "torch.float16",
                "attention_backend": "eager", "max_image_side": 384, "task": "caption",
                "max_new_tokens": 64, "prompt": prompt_for_task("caption")}
    reference = json.loads(REFERENCE.read_text())
    if any(reference.get(k) != v for k, v in workload.items()):
        raise ValueError("Reference OFF configuration differs from the fixed workload")
    image_hash = digest(IMAGE.read_bytes())
    if image_hash != reference["diagnostic"]["image_sha256"][IMAGE.stem]:
        raise ValueError("Image 802 differs from the previous OFF experiment")
    original = next(i for i in reference["images"] if Path(i["image"]).stem == IMAGE.stem)
    return {"workload": workload, "image": str(IMAGE), "image_sha256": image_hash,
            "reference_run": str(REFERENCE), "reference_run_sha256": digest(REFERENCE.read_bytes()),
            "reference_output_ids": original["diagnostic"]["generated_token_ids"],
            "reference_inputs": {k: original["diagnostic"]["inputs"][k] for k in INPUT_KEYS},
            "generation_overrides": {"max_new_tokens": 64, "do_sample": False},
            "warmup_count": 1, "formal_count": 3, "disabled_relative_to_diagnostic_off": DISABLED,
            "timing_boundary": "Start after request-start synchronization, before image open/RGB/resize. Include processor, device transfer, FP16 pixel cast, generate and final CPU text decode. End after request-end synchronization. Retain the original preprocessing-complete synchronization; no stage clock is recorded.",
            "input_check_scope": "Image file SHA256 once before testing; per-request tensor shapes/dtypes/devices, input IDs and effective attention mask lengths after timing. No full pixel tensor content hash or GPU pixel readback; metadata equality does not prove pixel tensor equality.",
            "source_sha256": {str(path.relative_to(PROFILING_ROOT)): digest(path.read_bytes()) for path in
                              (Path(__file__).resolve(), PROFILING_ROOT / "diagnostic_capture.py", PROFILING_ROOT / "pipeline_profile.py")}}


def require_no_hooks(model):
    audit = audit_stage_hooks(model, False)
    if audit["modules_with_forward_hooks"] or audit["global_forward_pre_hooks"] or audit["global_forward_hooks"]:
        raise RuntimeError("Minimal baseline requires zero registered module/global forward hooks")
    return audit


def run_request(model, processor, plan, index, synchronize, post_input_check=None):
    """Return only scalars/text/small lists; release inference tensors on return."""
    synchronize()
    start_utc = utc_now()
    started = time.perf_counter()
    with Image.open(plan["image"]) as source:
        picture = source.convert("RGB")
    original_size = picture.size
    picture.thumbnail((384, 384), Image.Resampling.LANCZOS)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": picture},
        {"type": "text", "text": plan["workload"]["prompt"]},
    ]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to("mps")
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.float16)
    # Preserve the original OFF preprocessing boundary sync, without stage timing.
    synchronize()
    input_tokens = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        output = model.generate(**inputs, **plan["generation_overrides"])
    generated = output[0, input_tokens:]
    answer = processor.decode(generated, skip_special_tokens=True).strip()
    synchronize()
    elapsed = time.perf_counter() - started
    end_utc = utc_now()

    # No OS commands, memory reads or extra pixel tensor references here.
    checked_inputs = input_metadata(inputs)
    ids = generated.detach().cpu().tolist()
    record = {"request_index": index, "measured": index > 0,
            "phase": "warmup" if index == 0 else f"formal_{index}",
            "start_utc": start_utc, "end_utc": end_utc, "total_s": elapsed,
            "image_id": Path(plan["image"]).stem, "original_image_size": list(original_size),
            "image_size": list(picture.size), "answer": answer,
            "output_tokens": len(ids), "generated_token_ids": ids, "inputs": checked_inputs,
            "same_inputs_as_reference_off": checked_inputs == plan["reference_inputs"],
            "same_output_ids_as_reference_off": ids == plan["reference_output_ids"],
            "processor_instance_id": id(processor), "model_instance_id": id(model),
            "prompt_sha256": digest(plan["workload"]["prompt"].encode()),
            "generation_overrides": dict(plan["generation_overrides"]),
            "stages_seconds": None, "memory_sampling": None,
            "output_requires_grad": output.requires_grad}
    if post_input_check is not None:
        record["visual_input_check"] = post_input_check(inputs)
    return record


def collect_requests(request, record):
    """Exactly one full warm-up and three formal requests; no pauses or logging."""
    record["warmup"] = request(0)
    record["requests"] = []
    for index in range(1, 4):
        record["requests"].append(request(index))


def render_results(record, output):
    from analysis.analyze_model_comparison import render_table
    warmup, requests = record["warmup"], record["requests"]
    all_rows = [warmup, *requests]
    for row in all_rows:
        row["same_ids_as_warmup"] = row["generated_token_ids"] == warmup["generated_token_ids"]
        row["same_inputs_as_warmup"] = row["inputs"] == warmup["inputs"]
        row["same_workload_as_warmup"] = all(row[k] == warmup[k] for k in
            ("image_id", "image_size", "processor_instance_id", "model_instance_id", "prompt_sha256", "generation_overrides"))
    values = [row["total_s"] for row in requests]
    record["summary"] = {"formal_count": len(values), "mean_s": statistics.mean(values),
                         "min_s": min(values), "max_s": max(values), "range_s": max(values)-min(values),
                         "stdev_s": statistics.stdev(values) if len(values) > 1 else None,
                         "all_formal_ids_equal": all(r["generated_token_ids"] == requests[0]["generated_token_ids"] for r in requests),
                         "all_formal_ids_match_warmup": all(r["same_ids_as_warmup"] for r in requests),
                         "all_inputs_and_workload_match_warmup": all(r["same_inputs_as_warmup"] and r["same_workload_as_warmup"] for r in requests)}
    save(output / "results.json", record)
    render_table(output / "latencies.png", "Smol 2.2B | Minimal Path Observations", [
        "Image 802 only | MPS / FP16 / eager / 384 px / caption / max 64 tokens / natural EOS.",
        "Warm-up uses the identical request function and is excluded from the three formal timings. All values are seconds.",
        f"Formal range: {min(values):.3f}-{max(values):.3f} s; span {max(values)-min(values):.3f} s. Three trials describe this session only.",
        "Input checks cover file hash, shapes, token IDs and masks; full pixel tensor hashes are intentionally omitted.",
        "A faster or steadier minimal path cannot be attributed specifically to memory sampling: multiple diagnostics were removed."],
        ["Request", "Total s", "Output tokens", "IDs match warm-up", "Inputs match warm-up", "Same workload", "IDs match prior OFF"],
        [[r["phase"], f"{r['total_s']:.3f}", r["output_tokens"], r["same_ids_as_warmup"], r["same_inputs_as_warmup"], r["same_workload_as_warmup"], r["same_output_ids_as_reference_off"]] for r in all_rows],
        [1, 1, 1, 1.5, 1.5, 1.3, 1.5], footer="EdgeMMEval | Minimal inference path | No hooks, sampler threads or between-request OS probes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    # Require a new directory so no previous result, including a partial run, is overwritten.
    if output.exists():
        parser.error("Output directory already exists; choose a new directory")
    try:
        plan = make_plan()
        output.mkdir(parents=True)
        save(output / "plan.json", plan)
        if not args.execute or not torch.backends.mps.is_available():
            status = {"executed": False, "time_utc": utc_now(), "mps_available": torch.backends.mps.is_available(),
                      "reason": "Execution was not requested or MPS is unavailable; no inference timings were collected."}
            save(output / "execution_status.json", status)
            print(status["reason"])
            print(output)
            return
        from transformers import AutoProcessor, SmolVLMForConditionalGeneration
        record = {"plan": plan, "process_id": os.getpid(), "environment": versions(), "system": system_metadata()}
        print("Loading SmolVLM2-2.2B. One full warm-up and three formal requests will run without between-request logging.", flush=True)
        record["load_start_utc"] = utc_now()
        processor = AutoProcessor.from_pretrained(SMOL_MODEL_ID, local_files_only=True)
        model = SmolVLMForConditionalGeneration.from_pretrained(
            SMOL_MODEL_ID, dtype=torch.float16, device_map={"": "mps"},
            attn_implementation="eager", local_files_only=True)
        model.eval()
        torch.mps.synchronize()
        record["load_end_utc"] = utc_now()
        record["model_metadata"] = model_metadata(model, processor, 64)
        record["hooks_before_test"] = require_no_hooks(model)
        record["before_test"] = snapshot(torch, "mps", "before_warmup_and_three_requests")
        try:
            collect_requests(lambda index: run_request(model, processor, plan, index, torch.mps.synchronize), record)
        finally:
            record["after_test"] = snapshot(torch, "mps", "after_warmup_and_three_requests")
            save(output / "results.json", record)
        record["hooks_after_test"] = require_no_hooks(model)
        render_results(record, output)
        save(output / "execution_status.json", {"executed": True, "complete": True, "time_utc": utc_now()})
        for row in [record["warmup"], *record["requests"]]:
            print(f"{row['phase']}: {row['total_s']:.3f} s; output_tokens={row['output_tokens']}; same_ids_as_warmup={row['same_ids_as_warmup']}")
        print(output)
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        if output.exists():
            save(output / "execution_status.json", {"complete": False, "error": str(error), "time_utc": utc_now()})
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
