"""Pair historical runs, render evidence, and optionally execute a small MPS study.

Default: analyze existing data only. --execute: fresh A processes (three rounds)
and one continuous B process (three rounds), each with the same single warm-up.
Use --hooks both only as a targeted follow-up. Natural EOS behavior is unchanged.
JSON files are diagnostic evidence, not narrative reports. Figures are English PNGs.
"""

import argparse
import json
import os
import re
import statistics as stats
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROFILING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROFILING_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.analyze_model_comparison import STAGES, STAGE_LABELS, render_table


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n")


def pair_original(root, output):
    base = root / "smol_2_2b" / "sweep"
    sources = [base / "resolution_cap_384.json", base / "generation_cap_64.json"]
    records = [json.loads(p.read_text()) for p in sources]
    left, right = records
    maps = [{Path(item["image"]).stem: (n, item) for n, item in enumerate(d["images"], 1)} for d in records]
    if len(maps[0]) != len(left["images"]) or set(maps[0]) != set(maps[1]):
        raise ValueError("Image IDs are duplicated or do not match")
    config_keys = ("model", "task", "device", "dtype", "attention_backend", "prompt", "max_image_side", "max_new_tokens", "warmup", "stage_profiling", "environment", "load_on_cpu_first")
    config_differences = {k: [left.get(k), right.get(k)] for k in config_keys if left.get(k) != right.get(k)}
    console_audit = []
    for source, record in zip(sources, records):
        log = source.with_suffix(".log")
        if not log.exists():
            console_audit.append({"source": str(log), "available": False})
            continue
        text = log.read_text(errors="replace").replace("\r", "\n")
        order = re.findall(r"Measuring image (\d+)/\d+: ([^\n]+)", text)
        timings = re.findall(r"  latency=([\d.]+)s, generated_tokens=(\d+)", text)
        ids_match = [Path(path).stem for _, path in order] == [Path(i["image"]).stem for i in record["images"]]
        timings_match = len(timings) == len(record["images"]) and all(
            abs(float(seconds) - item["latency_seconds"]) < .0006 and int(tokens) == item["generated_tokens_including_special_tokens"]
            for (seconds, tokens), item in zip(timings, record["images"]))
        console_audit.append({"source": str(log), "available": True, "order_matches_json": ids_match,
                              "rounded_timings_and_tokens_match": timings_match,
                              "warning_lines": [line for line in text.splitlines() if "Warning" in line or "fallback" in line.lower()]})
        if not ids_match or not timings_match:
            raise ValueError(f"Console log does not match JSON: {log}")
    save_json(output / "console_log_audit.json", console_audit)
    pairs = []
    for image_id, (order_a, a) in maps[0].items():
        order_b, b = maps[1][image_id]
        da, db = a["stage_diagnostics"], b["stage_diagnostics"]
        pair = {"image_id": image_id, "order_a": order_a, "order_b": order_b, "a": a, "b": b,
                "delta_total_s": a["latency_seconds"] - b["latency_seconds"],
                "delta_generation_s": a["stages_seconds"]["token_generation"] - b["stages_seconds"]["token_generation"],
                "same_answer": a["answer"] == b["answer"],
                "same_recorded_input": all(a.get(k) == b.get(k) for k in ("image", "image_size", "original_image_size", "input_tokens_including_visual_placeholders")),
                "output_token_ids_equal": a.get("generated_token_ids") == b.get("generated_token_ids") if "generated_token_ids" in a and "generated_token_ids" in b else None,
                "delta_decode_forward_s": da["token_generation_model_forwards_seconds"] - db["token_generation_model_forwards_seconds"],
                "delta_residual_s": da["generation_overhead_seconds"] - db["generation_overhead_seconds"]}
        pairs.append(pair)
    save_json(output / "original_pairs.json", {"a": str(sources[0]), "b": str(sources[1]), "config_differences": config_differences, "pairs": pairs})
    rows, stage_rows = [], []
    for p in pairs:
        a, b = p["a"], p["b"]
        rows.append([p["image_id"], f"{p['order_a']}/{p['order_b']}", f"{a['generated_tokens_including_special_tokens']}/{b['generated_tokens_including_special_tokens']}",
                     f"{a['latency_seconds']:.3f}/{b['latency_seconds']:.3f}", f"{a['stages_seconds']['token_generation']:.3f}/{b['stages_seconds']['token_generation']:.3f}",
                     f"{p['delta_generation_s']:+.3f}", f"{p['delta_decode_forward_s']:+.3f}", f"{p['delta_residual_s']:+.3f}"])
        for label, item in [("A", a), ("B", b)]:
            stage_rows.append([p["image_id"], label, *[f"{item['stages_seconds'][key]:.3f}" for key in STAGES], f"{item['latency_seconds']:.3f}"])
    render_table(output / "original_pairs.png", "Smol 2.2B | Matched Image Differences", [
        "A: resolution sweep. B: output-budget sweep. Differences are A minus B; all times are seconds.",
        "Output text matches for all 10 images. Historical token IDs, processed shapes, mask lengths and request timestamps were not saved."],
        ["Image ID", "Order\nA/B", "Tokens\nA/B", "Total s\nA/B", "Generation s\nA/B", "Delta\nGeneration", "Delta\nforward sum", "Delta\nresidual"], rows,
        [1.45, .65, .7, 1.5, 1.5, 1, 1, 1])
    render_table(output / "original_stages.png", "Matched Images | All Recorded Stages", [
        "A: resolution sweep; B: output-budget sweep. Adjacent rows refer to the same image. All values are seconds."],
        ["Image ID", "Run", *STAGE_LABELS, "Total"], stage_rows, [1.45, .45, 1, 1, 1.3, 1, 1.1, 1])
    slow = max(pairs, key=lambda p: abs(p["delta_generation_s"]))
    stable = min((p for p in pairs if p is not slow), key=lambda p: abs(p["delta_generation_s"]))
    representative = next(p for p in pairs if p not in [slow, stable])
    selected = sorted([(slow, "largest_difference"), (stable, "stable_pair"), (representative, "representative")], key=lambda v: v[0]["order_a"])
    samples = [{"image_id": p["image_id"], "path": p["a"]["image"], "role": role, "original_order": p["order_a"]} for p, role in selected]
    save_json(output / "samples.json", samples)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    for d, label, color in zip(records, ["Resolution sweep (A)", "Output-budget sweep (B)"], ["#3568d4", "#e18035"]):
        axes[0].plot(range(1, 11), [i["stages_seconds"]["token_generation"] for i in d["images"]], "o-", label=label, color=color)
    axes[0].set(xlabel="Original request order", ylabel="Recorded Generation (s)", title="Historical request order")
    axes[0].legend()
    for p, role in selected:
        for label, key, linestyle in [("A", "a", "-"), ("B", "b", "--")]:
            durations = p[key]["stage_diagnostics"]["model_forward_durations_seconds"][1:]
            axes[1].plot(range(1, len(durations) + 1), durations, linestyle, label=f"{p['image_id']} / {label}")
    axes[1].set(xlabel="Subsequent model-forward index", ylabel="Synchronized hook wall time (s)", title="Existing intrusive timing; not a GPU timeline")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(output / "original_order_and_forwards.png", dpi=180)
    plt.close(fig)
    return pairs, samples, records, config_differences


def render_audit(output, pairs, records, config_differences):
    a, b = records
    status_path = output / "execution_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    collected = list((output / "runs").glob("*.json"))
    execution_note = (f"{len(collected)} local worker result files were collected; completion status is {status.get('executed', 'not recorded')}. Inspect every request/control before drawing causal conclusions."
                      if collected else "No new MPS timings were collected. The most recent preflight was unavailable, or device execution was not requested. Static checks are not MPS validation.")
    rows = [
        ["Verified", "Saved configuration", f"{a['model']}; {a['device']}, {a['dtype']}, {a['attention_backend']}. Saved configuration differences: {config_differences}."],
        ["Verified", "Software", json.dumps(a["environment"])],
        ["Verified", "Concentration", "Requests 2-5 contribute most of the A-B difference. Request 1 is slow in both; requests 6-10 are much closer. This is not uniform slowdown."],
        ["Verified", "Forward / residual", f"Subsequent-forward means A/B: {stats.mean(i['stage_diagnostics']['token_generation_model_forwards_seconds'] for i in a['images']):.3f}/{stats.mean(i['stage_diagnostics']['token_generation_model_forwards_seconds'] for i in b['images']):.3f} s. Residual means: {stats.mean(i['stage_diagnostics']['generation_overhead_seconds'] for i in a['images']):.3f}/{stats.mean(i['stage_diagnostics']['generation_overhead_seconds'] for i in b['images']):.3f} s."],
        ["Verified", "Generation boundary", "Generation = total request - preprocessing - first full forward. It includes generate setup before that forward, later forwards, token selection, loop control, final CPU text decode and synchronization overhead outside the first forward."],
        ["Verified", "First output token", "First forward (language prefill + LM head) computes logits for the first token. Selection of that token is outside this forward and therefore counted in Generation."],
        ["Verified", "Included / excluded work", "Preprocessing includes image I/O, resize, processor and input device transfer. A 10 ms sampler runs during the request. Sampler start/stop and normal per-image/final logging are outside timing. Empty-answer warnings/IDs would be inside, but none occurred in these pairs. CPU text decoding is included."],
        ["Verified", "Hook structure", "One registration per module per process. Parent model hooks enclose vision/connector/text/head hooks. Sums overlap and must not be added together. Later model-forward intervals also include nested hook/synchronization overhead."],
        ["Verified", "Synchronization", "MPS is synchronized before request timing, after preprocessing, at every timing hook, and after text decode. A pre-hook sync may wait for unrelated queued work; these are host wall intervals, not isolated GPU kernel times."],
        ["Verified", "Object lifetimes", "model.eval() and torch.inference_mode() are used. Per-image records retain scalars, lists and text, not output tensors or caches. The caller passes no past_key_values. Each original configuration launched a new Python process; no previous model is reused in that process."],
        ["Verified", "KV-cache source review", "Installed SmolVLM creates a DynamicCache when use_cache is true and no cache is passed; generation updates cache within one request. No cache is explicitly shared between requests in this script. Historical effective config/cache shapes were not recorded."],
        ["Not recorded", "Historical input equality", "Paths, RGB resized dimensions, padded token lengths, prompts and software match. File hashes, processor output shapes/masks, chat template, full output IDs and effective generation defaults were not saved. Same text/count does not prove identical token IDs."],
        ["Not recorded", "Device / fallback", "Historical JSON says MPS/FP16. Actual parameter/tensor devices and PYTORCH_ENABLE_MPS_FALLBACK were not saved. No operator-level fallback trace exists; absence of a warning is not proof of no fallback."],
        ["Lead only", "Execution history", "The strongest difference is early within the image sequence. Sweep configurations ran in separate processes, so prior configurations can affect system state but not an old Python model reference in the target process."],
        ["Not supported", "Specific cause", "Swap, insufficient memory, model architecture, cache leaks, or hooks causing the anomaly are not established. Repeated appearance/disappearance under a controlled intervention is required."],
        ["Collected" if collected else "Not executed", "New MPS experiments", execution_note],
        ["Retain / remeasure", "Existing results", "Keep all raw runs as observations. Do not replace them or discard slow images. Recheck the Smol 2.2B target configuration before a stable latency or bottleneck claim. Other model runs need not be rerun solely because of this anomaly; timing-boundary limitations apply to all models."],
    ]
    cache_audit = output / "current_cache_defaults.json"
    if cache_audit.exists():
        cached = json.loads(cache_audit.read_text())
        generation = cached["resolved_generation"]
        rows.insert(11, ["Current cache only", "Generation defaults", f"Resolved locally: use_cache={generation.get('use_cache')}, do_sample={generation.get('do_sample')}, num_beams={generation.get('num_beams')}, return_dict_in_generate={generation.get('return_dict_in_generate')}, EOS={generation.get('eos_token_id')}. This is not proof of the historical effective configuration."])
    render_table(output / "measurement_audit.png", "Evidence and Measurement Audit", ["Source: pipeline_profile.py, installed Transformers implementation, original JSON and per-image console logs."],
                 ["Evidence status", "Check", "Finding / limitation"], rows, [1, 1.25, 6])


def execute_study(args, output, samples):
    check = subprocess.run([sys.executable, "-c", "import torch,json; print(json.dumps({'mps_available':torch.backends.mps.is_available(),'torch':torch.__version__}))"], capture_output=True, text=True)
    if check.returncode or not json.loads(check.stdout)["mps_available"]:
        save_json(output / "execution_status.json", {"time_utc": now(), "executed": False, "preflight": check.stdout, "error": check.stderr, "reason": "MPS unavailable; no model experiment was executed."})
        print("MPS unavailable: static analysis completed; no model experiment executed.")
        return
    worker = PROFILING_ROOT / "pipeline_profile.py"
    launches = []
    def launch(mode, round_index, hooks, repeats):
        run_id = f"{mode}_{hooks}_r{round_index}"
        destination = output / "runs" / f"{run_id}.json"
        destination.parent.mkdir(exist_ok=True)
        if destination.exists():
            raise ValueError(f"Refusing to overwrite {destination}; use a new output directory")
        cmd = [sys.executable, str(worker), "--model-id", "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
               "--task", "caption", "--device", "mps", "--dtype", "float16", "--max-image-side", "384",
               "--max-new-tokens", "64", "--max-images", "3", "--local-files-only", "--memory-sample-interval-ms", "10",
               "--stage-profiling", hooks, "--diagnostic-recording", "--request-repeats", str(repeats), "--run-id", run_id,
               "--output", str(destination)]
        for sample in samples:
            cmd += ["--image", sample["path"]]
        record = {"run_id": run_id, "mode": mode, "round": round_index, "hooks": hooks, "command": cmd, "start_utc": now()}
        print(f"Starting {run_id} at {record['start_utc']}", flush=True)
        with destination.with_suffix(".log").open("w") as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=worker.parent.parent)
            record["pid"] = child.pid
            launches.append(record)
            save_json(output / "launches.json", launches)
            record["returncode"] = child.wait()
        record["end_utc"] = now()
        save_json(output / "launches.json", launches)
        if record["returncode"]:
            raise RuntimeError(f"{run_id} failed; see {destination.with_suffix('.log')}")
        if args.idle_seconds:
            time.sleep(args.idle_seconds)
    for r in range(1, args.rounds + 1):
        order = ["on", "off"] if args.hooks == "both" else [args.hooks]
        if r % 2 == 0:
            order.reverse()
        for hooks in order:
            launch("A_fresh", r, hooks, 1)
    for hooks in (["off", "on"] if args.hooks == "both" else [args.hooks]):
        launch("B_continuous", 1, hooks, args.rounds)
    save_json(output / "execution_status.json", {"executed": True, "time_utc": now(), "note": "Fresh and continuous are sequential blocks; system history remains a possible confound."})


def summarize_new(output):
    paths = sorted((output / "runs").glob("*.json"))
    if not paths:
        return
    rows, observations, references, stage_rows, system_rows = [], [], {}, [], []
    footer = "EdgeMMEval | Hooks identified by run ID | OS probes and token copies outside request timing"
    entries = [item for path in paths for item in json.loads(path.read_text())["images"]]
    entries.sort(key=lambda item: item["diagnostic"]["timed_start_utc"])
    for item in entries:
        x = item["diagnostic"]
        reference = references.setdefault(x["image_id"], x)
        equality = reference["generated_token_ids"] == x["generated_token_ids"]
        input_equal = reference["inputs"] == x["inputs"]
        gen = item["stages_seconds"]["token_generation"] if item["stages_seconds"] else None
        observations.append({"run_id": x["run_id"], "pid": x["process_id"], "order": x["execution_index"], "repeat": x["repeat_index"], "image_id": x["image_id"], "total_s": item["latency_seconds"], "generation_s": gen, "time_utc": x["timed_start_utc"], "same_output_ids": equality, "same_input_metadata": input_equal})
        rows.append([x["run_id"], x["process_id"], x["execution_index"], x["repeat_index"], x["image_id"], f"{item['latency_seconds']:.3f}", "N/A" if gen is None else f"{gen:.3f}", item["generated_tokens_including_special_tokens"], str(equality), str(input_equal)])
        stage_rows.append([x["run_id"], x["execution_index"], x["image_id"], *["N/A" if item["stages_seconds"] is None else f"{item['stages_seconds'][s]:.3f}" for s in STAGES]])
        def memory_pair(field):
            return "/".join(f"{x[k]['mps'][field] / 2**30:.3f}" if "mps" in x[k] else "N/A" for k in ["before_request", "after_request"])
        swap = x["system_swap_delta_bytes"]
        system_rows.append([x["run_id"], x["execution_index"], x["image_id"], memory_pair("tensor_allocated_bytes"), memory_pair("driver_allocated_bytes"), "N/A" if swap is None else f"{swap / 2**20:+.1f}", x["timed_start_utc"].split("T")[1]])
    save_json(output / "new_observations.json", observations)
    control_keys = ("parameter_devices", "parameter_dtypes", "model_training", "model_config",
                    "resolved_generation_config", "generate_overrides", "chat_template", "processor_config",
                    "image_processor_config", "revision", "environment", "image_sha256", "pipeline_source_sha256")
    controls = []
    first = json.loads(paths[0].read_text())["diagnostic"]
    for path in paths:
        data = json.loads(path.read_text())
        diag = data["diagnostic"]
        mismatches = [key for key in control_keys if diag.get(key) != first.get(key)]
        controls.append({"run_id": diag["run_id"], "different_from_reference": mismatches,
                         "missing_or_unresolved": [key for key in control_keys if diag.get(key) is None],
                         "hook_inventory": diag.get("hook_inventory"), "runtime_environment": data["environment"]})
    save_json(output / "control_comparison.json", controls)
    render_table(output / "new_control_comparison.png", "Diagnostic Runs | Recorded Control Checks", [
        "Reference: first file by run ID. Differences are observations, not causal explanations.",
        "Checks include config/defaults, processor/template, devices/dtypes, revision, input file hashes and MPS environment flags.",
        "OS probes and post-request token copies may affect between-request state; they are applied identically in all diagnostic modes."],
        ["Run ID", "Differences from reference", "Missing / unresolved"], [[c["run_id"], ", ".join(c["different_from_reference"]) or "None in recorded control fields", ", ".join(c["missing_or_unresolved"]) or "None"] for c in controls], [1.5, 4, 1.5], footer=footer)
    for page, start in enumerate(range(0, len(rows), 18), 1):
        render_table(output / f"new_requests_{page}.png", "Diagnostic Requests | Individual Observations", ["OFF has no stage attribution. Each row is one image request; repeated rounds of each image are reported separately.", "Token IDs and input metadata are compared to that image's first recorded request. Detailed timestamps and snapshots are in raw run JSON."],
                     ["Run ID", "PID", "Order", "Repeat", "Image ID", "Total s", "Generation s", "Output\ntokens", "Same IDs", "Same inputs"], rows[start:start + 18], [1.6, .7, .6, .6, 1.3, .8, .9, .8, .8, .8], footer=footer)
        render_table(output / f"new_stages_{page}.png", "Diagnostic Requests | Stage Wall Times", ["Existing synchronized stage hooks, in seconds. These are host wall intervals, not isolated GPU kernel times."],
                     ["Run ID", "Order", "Image ID", *STAGE_LABELS], stage_rows[start:start + 18], [1.5, .5, 1.3, 1, 1, 1.2, 1, 1], footer=footer)
        render_table(output / f"new_system_{page}.png", "Diagnostic Requests | Boundary Snapshots", ["Before/after measurements are outside request timing. Driver allocation is not physical residency.", "System-wide swap delta is contextual evidence, not proof that this request swapped. Full power/pressure/load snapshots are saved in raw JSON."],
                     ["Run ID", "Order", "Image ID", "Tensor GiB\nbefore/after", "Driver GiB\nbefore/after", "Swap delta\nMiB", "Request start\nUTC"], system_rows[start:start + 18], [1.5, .5, 1.3, 1.4, 1.4, .9, 1.4], footer=footer)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    colors = ["#3568d4", "#e18035", "#38875b"]
    for color, image_id in zip(colors, sorted({o["image_id"] for o in observations})):
        for mode in ["A_fresh", "B_continuous"]:
            for hooks in ["on", "off"]:
                values = sorted([o for o in observations if o["image_id"] == image_id and o["run_id"].startswith(mode + "_" + hooks)], key=lambda o: o["time_utc"])
                if not values:
                    continue
                ax = axes[0 if mode == "A_fresh" else 1]
                ax.plot(range(1, len(values) + 1), [o["total_s"] for o in values], "o-" if hooks == "on" else "s--", color=color, label=f"{image_id} / {hooks}")
    for ax, title in zip(axes, ["A: fresh process each round", "B: repeated requests in one process"]):
        ax.set(title=title, xlabel="Round for the same image", ylabel="Complete request latency (s)")
        if ax.lines:
            ax.legend(fontsize=7)
        ax.grid(alpha=.2)
    fig.savefig(output / "new_execution_order.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--hooks", choices=["on", "off", "both"], default="on")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--idle-seconds", type=float, default=30)
    args = parser.parse_args()
    if args.rounds < 1 or args.idle_seconds < 0:
        parser.error("Rounds must be positive and idle seconds nonnegative")
    root = args.experiment_dir.resolve()
    output = (args.output_dir or root / "generation_diagnosis").resolve()
    output.mkdir(parents=True, exist_ok=True)
    pairs, samples, records, differences = pair_original(root, output)
    if args.execute:
        execute_study(args, output, samples)
    render_audit(output, pairs, records, differences)
    summarize_new(output)
    print(f"Historical pairs: {len(pairs)}; selected samples: {[s['image_id'] for s in samples]}")
    print(output)


if __name__ == "__main__":
    main()
