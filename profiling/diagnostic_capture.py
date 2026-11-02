"""Low-frequency diagnostics; all tensor copies and OS probes run outside timing."""

import hashlib
import os
import platform
import re
import subprocess
from datetime import datetime, timezone


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def probe(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3)
        return {"returncode": result.returncode, "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"unavailable": str(error)}


def snapshot(torch, device, label):
    """No explicit GPU synchronization. Call only outside the request interval."""
    record = {"label": label, "timestamp_utc": utc_now(), "pid": os.getpid(),
              "inside_request_timing": False}
    if device == "mps":
        record["mps"] = {
            "tensor_allocated_bytes": torch.mps.current_allocated_memory(),
            "driver_allocated_bytes": torch.mps.driver_allocated_memory(),
            "recommended_working_set_bytes": torch.mps.recommended_max_memory(),
        }
    record["swap"] = probe(["/usr/sbin/sysctl", "vm.swapusage"])
    match = re.search(r"used\s*=\s*([\d.]+)([MG])", record["swap"].get("stdout", ""))
    record["swap_used_bytes"] = float(match[1]) * (2**20 if match[2] == "M" else 2**30) if match else None
    record["memory_pressure"] = probe(["/usr/bin/memory_pressure", "-Q"])
    record["power"] = probe(["/usr/bin/pmset", "-g", "batt"])
    record["power_settings"] = probe(["/usr/bin/pmset", "-g", "custom"])
    processes = probe(["/bin/ps", "-axo", "pid=,pcpu=,pmem=,comm="])
    if processes.get("returncode") == 0:
        lines = processes["stdout"].splitlines()
        lines.sort(key=lambda line: float(line.split()[1]), reverse=True)
        processes["stdout"] = "\n".join(lines[:8])
    record["top_cpu_processes"] = processes
    return record


def system_metadata():
    """Collect immutable host context once, outside request timing."""
    memory = probe(["/usr/sbin/sysctl", "-n", "hw.memsize"])
    raw = memory.get("stdout", "")
    return {"physical_memory_bytes": int(raw) if raw.isdigit() else None,
            "physical_memory_probe": memory, "platform": platform.platform(),
            "macos_version": platform.mac_ver()[0], "kernel_release": platform.release(),
            "machine": platform.machine()}


def input_metadata(inputs, processor_cpu_inputs=None):
    """Copy token arrays after timing; optionally hash retained CPU processor outputs.

    CPU references must be captured before device transfer. Hashing never copies
    pixel tensors back from the GPU and never runs within request timing.
    """
    shapes = {k: {"shape": list(v.shape), "dtype": str(v.dtype), "device": str(v.device)}
              for k, v in inputs.items() if hasattr(v, "shape")}
    ids = inputs["input_ids"].detach().cpu()
    mask = inputs.get("attention_mask")
    mask = mask.detach().cpu() if mask is not None else None
    result = {
        "tensor_metadata": shapes,
        "input_ids": ids.tolist(),
        "input_ids_sha256": digest(ids.contiguous().numpy().tobytes()),
        "effective_input_lengths": mask.sum(-1).tolist() if mask is not None else [ids.shape[-1]],
        "attention_mask": mask.tolist() if mask is not None else None,
        "caller_passed_kv_cache": "past_key_values" in inputs,
    }
    if processor_cpu_inputs is not None:
        import torch
        summaries = {}
        for key, value in processor_cpu_inputs.items():
            if not torch.is_tensor(value):
                continue
            if value.device.type != "cpu":
                raise ValueError("Processor digest requires retained CPU tensors")
            raw = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            summaries[key] = {"shape": list(value.shape), "dtype": str(value.dtype),
                              "sha256": digest(memoryview(raw)), "bytes": raw.nbytes}
        result["processor_cpu_tensor_digests"] = summaries
        result["digest_scope"] = "Processor outputs before device transfer and FP16 cast; retained CPU tensors, hashed after request timing. Not a GPU content readback."
    return result


def model_metadata(model, processor, max_new_tokens=64):
    template = getattr(processor, "chat_template", None)
    result = {
        "model_training": model.training,
        "parameter_devices": sorted({str(p.device) for p in model.parameters()}),
        "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "model_config": model.config.to_dict(),
        "generation_config": model.generation_config.to_dict(),
        "generate_overrides": {"max_new_tokens": max_new_tokens, "do_sample": False},
        "chat_template": template,
        "processor_config": processor.to_dict(),
        "image_processor_config": processor.image_processor.to_dict(),
        "revision": getattr(model.config, "_commit_hash", None),
        "environment": {k: os.environ.get(k) for k in (
            "PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
            "PYTORCH_MPS_LOW_WATERMARK_RATIO", "PYTORCH_MPS_FAST_MATH",
            "PYTORCH_MPS_PREFER_METAL", "OMP_NUM_THREADS", "TOKENIZERS_PARALLELISM")},
        "fallback_evidence": "Environment is recorded; no per-operator fallback trace was collected.",
        "note": "Driver allocations are not physical residency. OS snapshots are outside request timing.",
    }
    try:
        effective, _ = model._prepare_generation_config(None, max_new_tokens=max_new_tokens, do_sample=False)
        result["resolved_generation_config"] = effective.to_dict()
        result["config_resolution_note"] = "Resolved outside timing with the same override arguments; request-dependent max_length is not resolved here."
    except (AttributeError, TypeError, ValueError) as error:
        result["resolved_generation_config_unavailable"] = str(error)
    return result
