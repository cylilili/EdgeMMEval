"""Plan/run a serial ON-OFF-OFF-ON Smol 2.2B comparison, or analyze saved runs.

No model is loaded unless --execute is given and MPS is available. Existing raw
worker outputs are never overwritten. Reports are English PNGs; JSON is evidence.
"""

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

PROFILING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROFILING_ROOT))

from analysis.analyze_model_comparison import render_table
from diagnostic_capture import digest, utc_now
from pipeline_profile import SMOL_MODEL_ID, prompt_for_task


ORDER = ("on", "off", "off", "on")
IMAGE_IDS = ("000000000139", "000000000776", "000000000802")
FOOTER = "EdgeMMEval | Serial ON / OFF / OFF / ON | Boundary probes and CPU tensor hashes outside request timing"
CONTROL_KEYS = (
    "parameter_devices", "parameter_dtypes", "model_training", "model_config",
    "resolved_generation_config", "generate_overrides", "chat_template",
    "processor_config", "image_processor_config", "revision", "environment",
    "image_sha256", "pipeline_source_sha256", "capture_source_sha256", "system", "memory_sample_interval_ms",
    "input_digests_enabled",
)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n")


def build_plan(source, output, idle_seconds):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents:
        raise ValueError("Use a new output directory outside the source diagnostic directory")
    samples = json.loads((source / "samples.json").read_text())
    if tuple(s["image_id"] for s in samples) != IMAGE_IDS:
        raise ValueError("Expected the original three samples in order: 139, 776, 802")
    for sample in samples:
        path = Path(sample["path"])
        if not path.is_file() or path.stem != sample["image_id"]:
            raise ValueError(f"Invalid sample path: {path}")
    reference = json.loads((source / "runs" / "A_fresh_on_r1.json").read_text())
    expected = {"model": SMOL_MODEL_ID, "device": "mps", "dtype": "torch.float16",
                "attention_backend": "eager", "max_image_side": 384, "task": "caption",
                "max_new_tokens": 64, "warmup": True, "prompt": prompt_for_task("caption")}
    if any(reference.get(k) != v for k, v in expected.items()):
        raise ValueError("Source configuration does not match the fixed target workload")
    hashes = {s["image_id"]: digest(Path(s["path"]).read_bytes()) for s in samples}
    if hashes != reference["diagnostic"]["image_sha256"]:
        raise ValueError("An input file differs from the source diagnostic experiment")
    if tuple(Path(i["image"]).stem for i in reference["images"]) != IMAGE_IDS:
        raise ValueError("Source request order differs from samples.json")
    if any(i["memory"]["sampling_interval_ms"] != 10 for i in reference["images"]):
        raise ValueError("Source memory sampling interval is not the expected 10 ms")
    worker = (PROFILING_ROOT / "pipeline_profile.py").resolve()
    processes = []
    for index, hooks in enumerate(ORDER, 1):
        run_id = f"P{index}_{hooks}"
        destination = output / "runs" / f"{run_id}.json"
        command = [sys.executable, str(worker), "--model-id", SMOL_MODEL_ID,
                   "--device", "mps", "--dtype", "float16", "--task", "caption",
                   "--max-image-side", "384", "--max-new-tokens", "64", "--max-images", "3",
                   "--local-files-only", "--memory-sample-interval-ms", "10",
                   "--stage-profiling", hooks, "--diagnostic-recording", "--diagnostic-input-digests",
                   "--request-repeats", "1", "--run-id", run_id, "--output", str(destination)]
        for sample in samples:
            command += ["--image", sample["path"]]
        processes.append({"process_order": index, "run_id": run_id, "hooks": hooks,
                          "output": str(destination), "command": command})
    return {"source_dir": str(source), "output_dir": str(output), "workload": expected,
            "samples": samples, "image_sha256": hashes, "processes": processes,
            "warmup": "One unmeasured natural-EOS request on image 139 in every process",
            "idle_seconds_between_processes": idle_seconds, "formal_request_count": 12,
            "worker_sha256": digest(worker.read_bytes()),
            "capture_sha256": digest(worker.with_name("diagnostic_capture.py").read_bytes()),
            "scheduler_sha256": digest(Path(__file__).read_bytes()),
            "timing_note": "Total includes image/processor/device transfer, generate, CPU text decode and endpoint synchronization. OFF retains preprocessing boundary synchronization, the 10 ms memory sampler and identical outside-request diagnostics. No module timing hooks in OFF.",
            "digest_note": "CPU processor outputs are retained before device transfer and cast, then hashed after timing. No GPU pixel readback or per-token diagnostic copies."}


def execute(plan, output):
    if (output / "launches.json").exists() or any((output / "runs").glob("P*.json")):
        raise ValueError("Refusing to rerun into an existing execution directory; choose a new output directory")
    check = subprocess.run([sys.executable, "-c", "import json,torch; print(json.dumps({'mps_available':torch.backends.mps.is_available(),'torch':torch.__version__}))"],
                           capture_output=True, text=True)
    try:
        available = check.returncode == 0 and json.loads(check.stdout)["mps_available"]
    except (ValueError, KeyError):
        available = False
    if not available:
        save(output / "execution_status.json", {"executed": False, "complete": False,
             "time_utc": utc_now(), "preflight_stdout": check.stdout, "preflight_stderr": check.stderr,
             "reason": "MPS unavailable. No worker was started; plan and CPU validation are not MPS measurements."})
        print("MPS unavailable. No model experiment was executed.")
        return
    (output / "runs").mkdir(exist_ok=True)
    launches = []
    save(output / "execution_status.json", {"executed": False, "complete": False, "state": "running"})
    for position, entry in enumerate(plan["processes"]):
        destination = Path(entry["output"])
        record = {**entry, "start_utc": utc_now(), "monotonic_start_s": time.monotonic()}
        print(f"Starting {entry['run_id']} at {record['start_utc']}", flush=True)
        with destination.with_suffix(".log").open("x") as log:
            child = subprocess.Popen(entry["command"], stdout=log, stderr=subprocess.STDOUT,
                                     cwd=PROFILING_ROOT.parent)
            record["pid"] = child.pid
            launches.append(record)
            save(output / "launches.json", launches)
            record["returncode"] = child.wait()
        record.update(end_utc=utc_now(), monotonic_end_s=time.monotonic())
        save(output / "launches.json", launches)
        if record["returncode"] or not destination.exists():
            save(output / "execution_status.json", {"executed": True, "complete": False,
                 "failed_run": entry["run_id"], "time_utc": utc_now()})
            raise RuntimeError(f"Worker failed or produced no JSON; see {destination.with_suffix('.log')}")
        if position < len(plan["processes"]) - 1:
            record["idle_start_utc"] = utc_now()
            time.sleep(plan["idle_seconds_between_processes"])
            record["idle_end_utc"] = utc_now()
            save(output / "launches.json", launches)
    save(output / "execution_status.json", {"executed": True, "complete": True,
         "time_utc": utc_now(), "note": "Four serial processes. ABBA balances a linear time trend but does not eliminate nonlinear system-state changes."})


def gib(value):
    return "N/A" if value is None else f"{value / 2**30:.3f}"


def pressure(snapshot):
    text = snapshot.get("memory_pressure", {}).get("stdout", "")
    match = re.search(r"free percentage:\s*(\d+)%", text)
    return match[1] + "%" if match else "N/A"


def summarize(plan, output):
    """Keep chronological requests and same-image comparisons, including partial runs."""
    records, controls, requests = [], [], []
    for entry in plan["processes"]:
        path = Path(entry["output"])
        if path.exists():
            records.append((entry, json.loads(path.read_text())))
    if not records:
        return
    baseline = records[0][1]
    launch_path = output / "launches.json"
    launches = json.loads(launch_path.read_text()) if launch_path.exists() else []
    serial_checks = []
    for previous, current in zip(launches, launches[1:]):
        gap = current.get("monotonic_start_s", -1) - previous.get("monotonic_end_s", float("inf"))
        serial_checks.append({"previous": previous["run_id"], "next": current["run_id"],
                              "gap_seconds": gap,
                              "serial_wait_pass": gap >= plan["idle_seconds_between_processes"]})
    references = {Path(i["image"]).stem: i for i in baseline["images"]}
    lifecycle_rows, system_rows = [], []
    for entry, data in records:
        diag = data["diagnostic"]
        changes = [k for k in CONTROL_KEYS if diag.get(k) != baseline["diagnostic"].get(k)]
        missing = [k for k in CONTROL_KEYS if diag.get(k) is None]
        workload_pass = (all(data.get(k) == v for k, v in plan["workload"].items())
                         and data.get("stage_profiling") == entry["hooks"])
        audit = diag.get("all_module_hook_audit", {})
        expected_count = 10 if entry["hooks"] == "on" else 0
        hook_pass = (audit.get("stage_timer_hook_count") == expected_count
                     and audit.get("global_forward_pre_hooks") == 0 and audit.get("global_forward_hooks") == 0
                     and sum(m["pre"] + m["post"] for m in audit.get("modules_with_forward_hooks", [])) == expected_count
                     and audit.get("diagnostic_per_token_instrumentation") is False)
        ids = tuple(Path(i["image"]).stem for i in data["images"])
        controls.append({"run_id": entry["run_id"], "different_control_fields": changes,
                         "missing_control_fields": missing, "workload_pass": workload_pass,
                         "sample_order_pass": ids == IMAGE_IDS, "hook_audit_pass": hook_pass,
                         "hook_audit": audit, "software_matches": data["environment"] == baseline["environment"],
                         "lifecycle": diag.get("lifecycle"), "system": diag.get("system")})
        life = diag.get("lifecycle", {})
        phase_keys = ("model_loading_start_utc", "model_loading_end_utc", "warmup_start_utc",
                      "warmup_end_utc", "measurements_start_utc", "measurements_end_utc")
        phase_times = [life.get(k) for k in phase_keys]
        controls[-1]["phase_order_pass"] = (all(phase_times) and phase_times == sorted(phase_times))
        warmup = diag.get("warmup", {})
        controls[-1]["warmup_pass"] = (warmup.get("measured") is False
            and warmup.get("diagnostic", {}).get("image_id") == IMAGE_IDS[0])
        lifecycle_rows.append([entry["run_id"], diag["process_id"],
                               *[life.get(k, "N/A") for k in ("model_loading_start_utc", "model_loading_end_utc", "warmup_start_utc", "warmup_end_utc", "measurements_start_utc", "measurements_end_utc")]])
        for image_order, item in enumerate(data["images"], 1):
            x = item["diagnostic"]
            ref = references.get(x["image_id"])
            inputs = x["inputs"]
            same_inputs = (ref is not None and bool(inputs.get("processor_cpu_tensor_digests"))
                           and inputs == ref["diagnostic"]["inputs"])
            same_ids = ref is not None and x["generated_token_ids"] == ref["diagnostic"]["generated_token_ids"]
            stages_valid = (item["stages_seconds"] is None and item["stage_diagnostics"] is None
                            if entry["hooks"] == "off" else item["stages_seconds"] is not None and item["stage_diagnostics"] is not None)
            before, after = x["before_request"], x["after_request"]
            row = {"run_id": entry["run_id"], "hooks": entry["hooks"], "process_order": entry["process_order"],
                   "request_order": image_order, "pid": x["process_id"], "image_id": x["image_id"],
                   "start_utc": x["timed_start_utc"], "end_utc": x["timed_end_utc"],
                   "total_s": item["latency_seconds"], "output_tokens": item["generated_tokens_including_special_tokens"],
                   "same_output_ids": same_ids, "same_inputs_including_cpu_digests": same_inputs,
                   "processor_digests_available": bool(inputs.get("processor_cpu_tensor_digests")),
                   "stage_fields_valid": stages_valid, "stages_seconds": item["stages_seconds"],
                   "memory_sample_interval_ms": item["memory"].get("sampling_interval_ms"),
                   "system_swap_delta_bytes": x["system_swap_delta_bytes"],
                   "before_request": before, "after_request": after,
                   "inference_mode_enabled": x["inference_mode_enabled"], "output_requires_grad": x["output_requires_grad"]}
            row["measurement_checks_pass"] = (stages_valid and row["memory_sample_interval_ms"] == 10
                and x["inference_mode_enabled"] is True and x["output_requires_grad"] is False
                and len(x["generated_token_ids"]) == row["output_tokens"]
                and 0 < row["output_tokens"] <= 64 and math.isfinite(row["total_s"]) and row["total_s"] > 0)
            requests.append(row)
            def memory_pair(field):
                return "/".join(gib(s.get("mps", {}).get(field)) for s in (before, after))
            system_rows.append([entry["run_id"], image_order, x["image_id"], memory_pair("tensor_allocated_bytes"),
                                memory_pair("driver_allocated_bytes"),
                                "/".join(gib(s.get("swap_used_bytes")) for s in (before, after)),
                                gib(x["system_swap_delta_bytes"]), pressure(before) + "/" + pressure(after),
                                before.get("power", {}).get("stdout", "Unavailable")])
    requests.sort(key=lambda r: r["start_utc"])
    contrasts, comparison_rows = [], []
    for image_id in IMAGE_IDS:
        values = {r["run_id"]: r for r in requests if r["image_id"] == image_id}
        times = [values.get(e["run_id"], {}).get("total_s") for e in plan["processes"]]
        contrast = {"image_id": image_id, "chronological_total_s": times}
        if all(t is not None for t in times):
            on1, off1, off2, on2 = times
            contrast.update(on2_minus_on1_s=on2-on1, off2_minus_off1_s=off2-off1,
                            on1_minus_off1_s=on1-off1, on2_minus_off2_s=on2-off2,
                            on_mean_minus_off_mean_s=(on1+on2-off1-off2)/2)
        contrasts.append(contrast)
        comparison_rows.append([image_id, *["N/A" if t is None else f"{t:.3f}" for t in times],
                                *["N/A" if k not in contrast else f"{contrast[k]:+.3f}" for k in ("on2_minus_on1_s", "off2_minus_off1_s", "on1_minus_off1_s", "on2_minus_off2_s")]])
    save(output / "comparisons.json", {"complete": len(requests) == 12 and len(records) == 4,
         "requests": requests, "controls": controls, "serial_wait_checks": serial_checks,
         "same_image_contrasts": contrasts,
         "interpretation": "Inspect both ON replicates, both OFF replicates and adjacent opposite-condition contrasts by image. Two replicates per condition cannot establish a stable causal effect or explain the full historical anomaly. System-wide swap changes are context, not request-specific swap I/O. If contrasts disagree or follow time/state, append a separate reversed BAAB block (OFF-ON-ON-OFF) under matching conditions; do not auto-expand."})
    review_rows = []
    for contrast in contrasts:
        image_id = contrast["image_id"]
        matching = [r for r in requests if r["image_id"] == image_id]
        if not matching:
            continue
        fastest = min(matching, key=lambda r: r["total_s"])
        slowest = max(matching, key=lambda r: r["total_s"])
        if "on1_minus_off1_s" in contrast:
            left, right = contrast["on1_minus_off1_s"], contrast["on2_minus_off2_s"]
            directions = "agree" if left * right > 0 else "disagree or include zero"
            effect = f"Adjacent ON-OFF contrasts {left:+.3f} / {right:+.3f} s; directions {directions}. This does not establish a stable effect with two observations per condition."
        else:
            effect = "Incomplete block; no complete ON/OFF comparison is available."
        review_rows.append([image_id, "Profiling / time order", effect])
        review_rows.append([image_id, "Swap versus latency",
            f"Fastest: {fastest['run_id']} {fastest['total_s']:.3f} s, system swap delta {gib(fastest['system_swap_delta_bytes'])} GiB. Slowest: {slowest['run_id']} {slowest['total_s']:.3f} s, delta {gib(slowest['system_swap_delta_bytes'])} GiB. Compare all four boundary histories; totals/deltas do not measure request-specific swap I/O."])
    power_states = sorted({r[phase].get("power", {}).get("stdout", "Unavailable").splitlines()[0]
                           for r in requests for phase in ("before_request", "after_request")
                           if r[phase].get("power", {}).get("stdout", "Unavailable")})
    background = []
    for row in requests:
        for phase in ("before_request", "after_request"):
            for line in row[phase].get("top_cpu_processes", {}).get("stdout", "").splitlines():
                parts = line.split(maxsplit=3)
                if len(parts) == 4 and parts[0].isdigit() and int(parts[0]) != row["pid"]:
                    try:
                        background.append((float(parts[1]), parts[3]))
                    except ValueError:
                        pass
    busiest = max(background, default=None)
    review_rows.extend([
        ["All", "Power / other load", f"Boundary power sources: {', '.join(power_states) or 'unavailable'}. Highest recorded non-worker ps CPU sample: {busiest}. Boundary ps values do not describe continuous CPU/GPU load, temperature or throttling."],
        ["All", "Inputs / outputs", f"All recorded full output IDs match: {all(r['same_output_ids'] for r in requests)}. All input metadata plus CPU processor hashes match: {all(r['same_inputs_including_cpu_digests'] for r in requests)}. All request checks pass: {all(r['measurement_checks_pass'] for r in requests)}. Inspect control_checks.png before interpreting timings."],
        ["All", "Remaining uncertainty", "ABBA balances a linear time trend only. Swap state, background activity, allocator/driver state and nonlinear time trends are not randomized away. If results disagree, add a separate OFF-ON-ON-OFF block with the same warm-up and wait rules. Do not infer the full historical cause from this configuration."]])
    render_table(output / "context_review.png", "Balanced Study | Evidence and Remaining Uncertainty", [
        "Descriptive checks only; no automatic causal classification from a small block.",
        "System metadata, supply settings, pressure probes and complete process snapshots remain in raw JSON."],
        ["Image", "Check", "Observation / limitation"], review_rows, [1, 1.5, 6], footer=FOOTER)
    render_table(output / "hook_comparison.png", "Smol 2.2B | Same-Image ON / OFF Comparison", [
        "Total request seconds; columns follow actual process order. Positive ON minus OFF means ON was slower.",
        "Two observations per condition per image. Within-condition changes and adjacent contrasts must be read before any pooled mean.",
        "ABBA balances a linear trend only. Nonlinear history, memory state and other load remain possible confounds."],
        ["Image ID", "P1 ON", "P2 OFF", "P3 OFF", "P4 ON", "ON2-ON1", "OFF2-OFF1", "ON1-OFF1", "ON2-OFF2"], comparison_rows,
        [1.4, .9, .9, .9, .9, 1, 1, 1, 1], footer=FOOTER)
    render_table(output / "requests.png", "Balanced Study | Every Formal Request", [
        "Sorted by request start UTC. Input checks include CPU processor tensor hashes, device tensor metadata, token IDs and effective mask lengths.",
        "Raw run JSON contains full output IDs, all snapshots, warm-up records and null stage fields for OFF."],
        ["Run", "Order", "Image ID", "Start UTC", "Total s", "Tokens", "Same IDs", "Same inputs", "Stage fields valid"],
        [[r["run_id"], r["request_order"], r["image_id"], r["start_utc"], f"{r['total_s']:.3f}", r["output_tokens"], r["same_output_ids"], r["same_inputs_including_cpu_digests"], r["stage_fields_valid"]] for r in requests],
        [.8, .5, 1.3, 2.6, .8, .7, .8, .8, 1], footer=FOOTER)
    render_table(output / "system_context.png", "Balanced Study | Request Boundary Context", [
        "Before/after snapshots are outside timing. MPS driver allocation is not physical resident memory.",
        "Swap usage/deltas are system-wide, not per-request swap I/O. Pressure percentage is the raw memory_pressure utility's metric.",
        "Power/load/pressure probes are boundary snapshots, not continuous measurements; full results are retained in raw JSON."],
        ["Run", "Order", "Image ID", "Tensor GiB B/A", "Driver GiB B/A", "Swap GiB B/A", "Swap delta GiB", "Pressure free B/A", "Power before"],
        system_rows, [.8, .4, 1.3, 1.1, 1.1, 1.1, .9, 1, 2], footer=FOOTER)
    render_table(output / "control_checks.png", "Balanced Study | Configuration and Hook Checks", [
        "Reference: first collected process. All differences and unavailable fields must be reviewed, not silently excluded.",
        "OFF requires zero registered stage timer/module/global forward hooks. ON requires exactly ten timer hooks for this model."],
        ["Run", "Config differences", "Missing fields", "Workload/order", "Hook audit", "Software", "Warm-up/phases"],
        [[c["run_id"], ", ".join(c["different_control_fields"]) or "None", ", ".join(c["missing_control_fields"]) or "None", str(c["workload_pass"] and c["sample_order_pass"]), c["hook_audit_pass"], c["software_matches"], c["warmup_pass"] and c["phase_order_pass"]] for c in controls],
        [1, 3, 2, 1.3, 1, 1, 1.3], footer=FOOTER)
    render_table(output / "process_timeline.png", "Balanced Study | Process Phase Times", [
        "UTC phase timestamps include their outside-request diagnostics. Timed request intervals are reported separately.",
        "Process launch/exit and equal between-process waits are recorded in launches.json."],
        ["Run", "PID", "Load start", "Load end", "Warm-up start", "Warm-up end", "Formal start", "Formal end"],
        lifecycle_rows, [.9, .6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], footer=FOOTER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--idle-seconds", type=float, default=30)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.idle_seconds) or args.idle_seconds < 0:
        parser.error("--idle-seconds must be finite and nonnegative")
    try:
        plan = build_plan(args.source_dir, args.output_dir, args.idle_seconds)
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        plan_path = output / "plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError("Existing plan differs; choose a new output directory")
        save(plan_path, plan)
        render_table(output / "schedule.png", "Smol 2.2B | Planned Balanced Hook Comparison", [
            "This is a schedule, not measured data. Fixed: MPS / FP16 / eager / 384 px / caption / max 64 tokens / natural EOS.",
            f"Every process: one warm-up on 139, then 139 / 776 / 802 once. Wait {args.idle_seconds:g} s after exit before the next process.",
            "Both conditions retain the 10 ms memory sampler, request boundary synchronization and identical outside-request diagnostics."],
            ["Process order", "Run", "Stage hooks", "Formal requests"],
            [[e["process_order"], e["run_id"], e["hooks"].upper(), 3] for e in plan["processes"]], footer=FOOTER)
        if args.execute:
            execute(plan, output)
        summarize(plan, output)
        print(output)
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
