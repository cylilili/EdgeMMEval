"""Shared single-image workload for the latency and energy experiments."""

import gc
import glob
import hashlib
import time
import traceback
from pathlib import Path

from diagnostic_capture import utc_now
from pipeline_profile import build_parser, fixed_generation_settings, save_json


CAPTION_PROMPT = "Briefly describe the provided images."
IMAGES = ("000000000139.jpg", "000000000285.jpg", "000000000632.jpg")
MODELS = (
    ("smol500_fp32", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "7b375e1b73b11138ff12fe22c8f2822d8fe03467", "none"),
    ("smol500_int4", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "7b375e1b73b11138ff12fe22c8f2822d8fe03467", "quanto-int4"),
    ("qwen3_int4", "Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203", "quanto-int4"),
    ("smol22_int4", "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "482adb537c021c86670beed01cd58990d01e72e4", "quanto-int4"),
)


def read_memory_mib(pid):
    """Return available RAM, estimated used RAM, used swap and process RSS."""
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        fields[key] = int(value.split()[0]) / 1024
    rss = None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    available = fields["MemAvailable"]
    return available, fields["MemTotal"] - available, fields["SwapTotal"] - fields["SwapFree"], rss


def system_context():
    """Read available Linux temperatures and CPU governor settings."""
    result = {}
    for pattern in (
        "/sys/class/thermal/thermal_zone*/temp",
        "/sys/devices/system/cpu/cpufreq/policy*/scaling_governor",
    ):
        for filename in glob.glob(pattern):
            try:
                result[filename] = Path(filename).read_text().strip()
            except OSError:
                pass
    return result


def workload_parser(description):
    parser = build_parser()
    parser.description = description
    parser.add_argument("--state-file", type=Path)
    return parser


def caption_generation_settings(tokens):
    settings = fixed_generation_settings(tokens)
    settings.pop("min_length", None)
    return settings


def run_workload(args, image_paths, profiler, generation, *, schema, schedule,
                 record_fields=None, augment_request=None, finalize_record=None):
    """Warm up each image, run balanced rounds, and save progress and failures."""
    cap, tokens = args.max_image_side, args.max_new_tokens
    record = {
        "schema": schema, **profiler.metadata,
        "batch_size": 1, "images_per_request": 1,
        "workload": {"cap_px": cap, "target_tokens": tokens},
        "process_isolation": "Fresh process/model load for this device/model/workload; three single-image conditions share only this fixed workload.",
        "created_utc": utc_now(), "system_at_load": system_context(),
        "image_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in image_paths},
        "workloads": [{"image": str(p), "cap_px": cap, "target_tokens": tokens} for p in image_paths],
        "planned_measured_requests": len(image_paths) * args.request_repeats,
        "warmups": [], "images": [], "failures": [], "complete": False,
        "schedule": schedule,
        "cache_policy": "Each request builds fresh inputs; no past_key_values or conversation is shared across requests.",
        "memory_scope": "CUDA allocator peaks reset per request; external memory.csv includes loading and labeled request phases.",
        **(record_fields or {}),
    }
    save_json(args.output, record)
    failed_images = set()
    execution = 0

    def execute(path, measured, round_id):
        nonlocal execution
        phase = {
            "phase": "measured" if measured else "warmup",
            "image": path.name, "cap_px": cap, "target_tokens": tokens, "round": round_id,
            "phase_started_utc": utc_now(), "phase_started_monotonic": time.monotonic(),
            "system_before": system_context(),
        }
        save_json(args.state_file, phase)
        print(f"{phase['phase']} image={path.name} cap={cap} tokens={tokens} round={round_id}", flush=True)
        execution += 1
        try:
            item = profiler.measure(path, measured=measured, execution_index=execution, repeat_index=round_id)
            if augment_request is not None:
                augment_request(item)
            if item["generated_tokens_including_special_tokens"] != tokens:
                raise RuntimeError(f"Expected exactly {tokens} generated tokens")
            stages = item.get("stages_seconds")
            if not stages or any(value < 0 for value in stages.values()):
                raise RuntimeError("Missing or negative stage measurements")
            latency = item["latency_seconds"]
            closure = abs(sum(stages.values()) - latency)
            if closure > max(1e-6, latency * 1e-6):
                raise RuntimeError(f"Stage closure failed: {closure}")
            item.update(
                cap_px=cap, target_tokens=tokens, generation=dict(generation),
                round=round_id, execution_index=execution,
                request_start_utc=phase["phase_started_utc"], request_end_utc=utc_now(),
                system_before=phase["system_before"], system_after=system_context(),
            )
            record["images" if measured else "warmups"].append(item)
            print(f"Saved latency={latency:.3f}s measured={len(record['images'])}/{record['planned_measured_requests']}", flush=True)
        except Exception as error:
            record["failures"].append({
                **phase, "error_type": type(error).__name__, "error": str(error),
                "traceback": traceback.format_exc(),
            })
            failed_images.add(path)
            traceback.print_exc()
            gc.collect()
            if profiler.metadata["device"] == "cuda":
                import torch
                torch.cuda.empty_cache()
        finally:
            save_json(args.output, record)
            save_json(args.state_file, {"phase": "between_requests", "phase_started_monotonic": time.monotonic()})

    for path in image_paths:
        execute(path, False, 0)
    for round_id in range(1, args.request_repeats + 1):
        offset = (round_id - 1) % len(image_paths)
        ordered = image_paths[offset:] + image_paths[:offset]
        if round_id % 2 == 0:
            ordered = ordered[::-1]
        for path in ordered:
            if path not in failed_images:
                execute(path, True, round_id)

    record["complete"] = len(record["images"]) == record["planned_measured_requests"] and not record["failures"]
    if finalize_record is not None:
        finalize_record(record)
    record["ended_utc"] = utc_now()
    save_json(args.output, record)
    save_json(args.state_file, {"phase": "finished", "phase_started_monotonic": time.monotonic()})
    print(f"Finished: complete={record['complete']} requests={len(record['images'])} failures={len(record['failures'])}", flush=True)
    return record
