"""Read the formal Edge_Results archive and export publication figures."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parents[2] / "results" / "Edge_Results"
OUTPUT = DATA / "paper_figures"
JETSON_CPU, JETSON_CUDA, PI = HARDWARE = ("Jetson CPU", "Jetson CUDA", "Pi 5 CPU")
QWEN, SMOL, SMOL_22 = MODELS = ("Qwen3-VL-2B", "SmolVLM2-500M", "SmolVLM2-2.2B")
MODEL_COLORS = dict(zip(MODELS, ("#3274A1", "#BC6052", "#665689")))
CAPS = (384, 768)
LENGTHS = (16, 32, 48, 64)
WORKLOADS = ((384, 16), (768, 64))
IMAGES = ("000000000139.jpg", "000000000285.jpg", "000000000632.jpg")
STAGES = {
    "image_preprocessing": ("Preprocessing", "#87B6BF"),
    "vision_encoder": ("Vision encoding", "#3274A1"),
    "multimodal_projection": ("Projection / preparation", "#A28BBF"),
    "llm_prefill": ("LLM prefill", "#D9A54A"),
    "token_generation": ("Generation", "#BC6052"),
}
STAGE_COLUMNS = [stage + "_s" for stage in STAGES]
TIMES = ["latency_s", *STAGE_COLUMNS]
WORKLOAD = ["cap_px", "target_tokens"]
CONFIG = ["hardware", "model", "precision", *WORKLOAD]
CONDITION = [*CONFIG, "image_id"]
PHASES = ("image_and_prefill", "decode_and_postprocess")


def read_json(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(experiment):
    root = DATA / experiment
    policy = read_json(root / "analysis_policy.json")
    require("selection" in policy, f"{experiment}: missing archive selection policy")
    files = pd.DataFrame(read_json(root / "source_manifest.json")["files"])
    csv_files = pd.read_csv(root / "source_manifest.csv")
    columns = ["run_id", "archived_file", "sha256", "bytes"]
    require(files[columns].equals(csv_files[columns]), f"{experiment}: manifests disagree")
    return files.set_index("archived_file", verify_integrity=True)


def archived_json(experiment, files, source, run_id):
    require(source in files.index, f"{experiment}: unlisted source {source}")
    entry = files.loc[source]
    # E4 reuses the E3 profiles. Validate them against the E4 manifest.
    source_experiment = "E3" if experiment == "E4" else experiment
    payload = (DATA / source_experiment / source).read_bytes()
    require(entry.run_id == run_id and entry.bytes == len(payload)
            and entry.sha256 == hashlib.sha256(payload).hexdigest(),
            f"{experiment}: manifest mismatch for {source}")
    return json.loads(payload)


def load_feasibility():
    experiment = "E1_2"
    root = DATA / experiment
    files = manifest(experiment)
    selected = pd.read_csv(root / "feasibility_matrix.csv").fillna({"reason": ""})
    runs = pd.read_csv(root / "all_runs.csv").set_index("run_id", verify_integrity=True)
    records = []
    for cell in selected.itertuples(index=False):
        run = runs.loc[cell.selected_run_id]
        require((cell.hardware, cell.model, cell.precision) == (run.hardware, run.model, run.precision),
                f"{experiment}: selected run does not match the matrix")
        source = f"{run.organized_directory}/source/e1.json"
        status = archived_json(experiment, files, source, cell.selected_run_id)
        require(status["mode"] == "formal" and status["stage_profiling"] == "off"
                and status["planned"] == 5 and status["cap_px"] == 384
                and status["output_tokens"] == 16 and status["image_ids"] == [IMAGES[0]]
                and status["quantization"] == {"INT4": "quanto-int4", "FP32": "none"}[cell.precision],
                f"{experiment}: unexpected protocol in {source}")
        profile_path = f"{run.organized_directory}/source/profile.json"
        valid = 0
        if status["status"] == "Pass":
            profile = archived_json(experiment, files, profile_path, cell.selected_run_id)
            measured = [row for row in profile["images"] if row["measured"] is True][:5]
            valid = sum(
                np.isfinite(row["latency_seconds"]) and row["latency_seconds"] > 0
                and row["generated_tokens_including_special_tokens"] == status["output_tokens"]
                for row in measured
            )
            require(profile["complete"] and valid == 5 and cell.state == "5/5 formal",
                    f"{experiment}: invalid successful run {source}")
            outcome = "Completed"
        elif status["status"] == "Guard stop":
            outcome = "Memory guard"
        else:
            require(status["status"] == "Error" and "allocator" in cell.reason.lower(),
                    f"{experiment}: unexpected failure category in {source}: {cell.reason}")
            outcome = "Allocator error"
        require(valid == (0 if pd.isna(cell.selected_valid) else cell.selected_valid), f"{experiment}: matrix count differs from raw status")
        records.append({
            "hardware": cell.hardware, "model": cell.model, "precision": cell.precision,
            "cap_px": status["cap_px"], "target_tokens": status["output_tokens"],
            "image_id": IMAGES[0], "status": outcome, "reason": cell.reason,
            "valid_requests": valid, "planned_requests": status["planned"],
            "run_id": cell.selected_run_id, "source_status": source,
            "source_profile": profile_path if profile_path in files.index else "",
        })
        if cell.reason:
            print(f"{experiment}: {cell.selected_run_id}: {cell.reason}")
    data = pd.DataFrame(records)
    expected = set(product(HARDWARE, MODELS, ("FP32", "INT4")))
    require(set(data[["hardware", "model", "precision"]].itertuples(index=False, name=None))
            == expected and len(data) == len(expected), f"{experiment}: incomplete or duplicate matrix")
    return data


def request_record(raw, source):
    require(raw["measured"] is True, f"{source}: warm-up in measured records")
    stages = raw["stages_seconds"]
    record = {
        "image_id": Path(raw["image"]).name, "round": raw["round"],
        "execution_index": raw["execution_index"], "cap_px": raw["cap_px"],
        "target_tokens": raw["target_tokens"], "latency_s": raw["latency_seconds"],
        "generated_tokens": raw["generated_tokens_including_special_tokens"],
        "visual_placeholder_tokens": raw.get("visual_placeholder_tokens"),
        "source_profile": source,
        **{stage + "_s": stages[stage] for stage in STAGES},
    }
    values = np.array([record[col] for col in TIMES], dtype=float)
    require(np.isfinite(values).all() and values[0] > 0 and (values[1:] >= 0).all()
            and np.isclose(values[1:].sum(), values[0], rtol=0, atol=1e-6)
            and record["generated_tokens"] == record["target_tokens"],
            f"{source}: invalid stage/timing/token measurement at execution {record['execution_index']}")
    return record


def energy_record(raw, power_monitor, source):
    power = raw["power"]
    require(type(power["valid"]) is bool, f"{source}: invalid energy validity flag")
    valid = power["valid"]
    duration = raw["request_end_perf_counter_s"] - raw["request_start_perf_counter_s"]
    max_gap = power_monitor["invalid_gap_threshold_s"]
    record = {
        "boundary": power_monitor["boundary"], "energy_valid": valid,
        "energy_j": power.get("energy_j"), "average_power_w": power.get("average_power_w"),
        "energy_reason": power.get("reason"),
    }
    if valid:
        require(power["sample_count"] >= 2 and power["max_sample_gap_s"] <= max_gap
                and np.isfinite(record["energy_j"]) and record["energy_j"] > 0
                and np.isclose(record["energy_j"] / duration, record["average_power_w"]),
                f"{source}: inconsistent valid energy measurement")
    else:
        require(bool(record["energy_reason"]), f"{source}: invalid energy without recorded reason")

    unsupported = []
    interval_s = power_monitor["requested_interval_ms"] / 1000
    for phase in PHASES:
        group = power["contiguous_groups"][phase]
        supported = group["sampling_coverage_supported"] and group["integration_valid"]
        record[phase + "_energy_j"] = group["energy_j"] if valid and supported else None
        if not supported:
            unsupported.extend(f"{phase}: {reason}" for reason in group["unsupported_reasons"])
        if valid and supported:
            require(len(group["windows_perf_counter_s"]) == 1
                    and min(group["window_sample_counts"]) >= 3
                    and max(group["window_max_gaps_s"]) <= max_gap
                    and group["duration_s"] >= 5 * interval_s
                    and np.isfinite(group["energy_j"]) and group["energy_j"] >= 0,
                    f"{source}: {phase} conflicts with the sampling coverage policy")
    energies = [record[phase + "_energy_j"] for phase in PHASES]
    record["phase_valid"] = all(energy is not None for energy in energies)
    record["phase_reason"] = " | ".join(unsupported)
    if record["phase_valid"]:
        require(np.isclose(sum(energies), record["energy_j"], rtol=1e-8, atol=1e-8),
                f"{source}: contiguous phases do not sum to request energy")
    return record


def load_archived_requests(experiment):
    """E3/E4/E5 select at image-condition level within the archived formal attempt."""
    root = DATA / experiment
    files = manifest(experiment)
    energy = experiment == "E5"
    status_column = "inference_status" if energy else "status"
    columns = ["run_id", *CONDITION, "organized_directory", "n", "planned", status_column, "reason"]
    conditions = pd.read_csv(root / "configuration_results.csv", usecols=columns)
    archived = pd.read_csv(root / "requests.csv", usecols=[
        "run_id", "image_id", "round", "execution_index", "kind", "precision", "source_profile", "latency_s",
    ])
    require(set(conditions["precision"]) <= {"INT4", "FP32"}
            and set(archived["precision"]) <= {"INT4", "FP32"}
            and set(archived["kind"]) <= {"warmup", "measured"},
            f"{experiment}: unexpected precision or request kind")
    scoped = conditions.loc[conditions["precision"].eq("INT4")].copy()
    scoped["model"] = scoped["model"].str.removesuffix(" INT4")
    workloads = list(product(CAPS, (16, 64))) if experiment == "E3" else WORKLOADS
    expected = {(h, m, "INT4", cap, length, image)
                for h, m, (cap, length), image in product(HARDWARE, MODELS, workloads, IMAGES)}
    require(len(scoped) == len(expected)
            and set(scoped[CONDITION].itertuples(index=False, name=None)) == expected,
            f"{experiment}: missing, duplicate or unexpected archive conditions")
    print(f"{experiment}: excluded {archived['precision'].eq('FP32').sum()} FP32 request rows (INT4 scope)")
    records = []
    complete_conditions = warmups = excluded_measured = 0
    for run_id, group in scoped.groupby("run_id", sort=False):
        info = group.iloc[0]
        require(len(group[CONFIG + ["organized_directory"]].drop_duplicates()) == 1,
                f"{experiment}: inconsistent configuration for {run_id}")
        source = f"{info.organized_directory}/source/profile.json"
        profile = archived_json(experiment, files, source, run_id)
        require(profile["quantization"] == "quanto-int4" and profile["stage_profiling"] == "on"
                and profile["workload"] == {"cap_px": int(info.cap_px), "target_tokens": int(info.target_tokens)},
                f"{experiment}: unexpected protocol in {source}")
        monitor = profile.get("power_monitoring")
        if energy:
            require(monitor["requested_interval_ms"] == 100, f"{experiment}: non-100 ms source {source}")
        warmups += len(profile["warmups"])
        measured = profile["images"]
        require({Path(row["image"]).name for row in measured} <= set(group["image_id"])
                and len({row["execution_index"] for row in measured}) == len(measured),
                f"{experiment}: unexpected image or duplicate execution in {source}")
        for condition in group.to_dict("records"):
            image = condition["image_id"]
            rows = [row for row in measured if Path(row["image"]).name == image]
            require(len(rows) == condition["n"] and condition["planned"] == 10,
                    f"{experiment}: archive coverage disagrees for {run_id}/{image}")
            if condition[status_column] != "Complete" or len(rows) != condition["planned"]:
                excluded_measured += len(rows)
                print(f"{experiment}: excluded {run_id}/{image} ({len(rows)}/10): "
                      f"{condition[status_column]} — {condition['reason']}")
                continue
            require({row["round"] for row in rows} == set(range(1, 11)),
                    f"{experiment}: missing or duplicate measured round for {run_id}/{image}")
            complete_conditions += 1
            for raw in rows:
                record = request_record(raw, source)
                require(all(record[key] == condition[key] for key in WORKLOAD),
                        f"{experiment}: request workload differs from archive in {source}")
                record.update({field: condition[field] for field in ("run_id", "hardware", "model", "precision")})
                if energy:
                    record.update(energy_record(raw, monitor, source))
                records.append(record)
    data = pd.DataFrame(records)
    keys = ["run_id", "image_id", "round", "execution_index", "source_profile"]
    formal = archived.loc[archived["kind"].eq("measured") & archived["precision"].eq("INT4")]
    checked = data.merge(formal[keys + ["latency_s"]], on=keys, suffixes=("", "_csv"),
                         how="outer", validate="one_to_one", indicator=True)
    matched = checked["_merge"].eq("both")
    require(not checked["_merge"].eq("left_only").any()
            and checked["_merge"].eq("right_only").sum() == excluded_measured
            and np.allclose(checked.loc[matched, "latency_s"], checked.loc[matched, "latency_s_csv"]),
            f"{experiment}: formal requests.csv disagrees with the selected raw records")
    print(f"{experiment}: {complete_conditions}/{len(scoped)} completed INT4 image conditions, "
          f"{len(data)} measured requests, {warmups} warm-ups excluded")
    data["profile_sha256"] = data["source_profile"].map(files["sha256"])
    return data


def load_e6_requests():
    root = DATA / "E6"
    selected = pd.read_csv(root / "tables/configuration_summary.csv").set_index(
        "source_profile", verify_integrity=True)
    hardware = {("jetson", "cpu"): (JETSON_CPU, "Orin CPU"),
                ("jetson", "cuda"): (JETSON_CUDA, "Orin CUDA"),
                ("rpi5", "cpu"): (PI, "Pi 5 CPU")}
    models = {"qwen3_int4": QWEN, "smol500_int4": SMOL}
    records = []
    seen = set()
    warmups = 0
    for plan_path in sorted((root / "raw").glob("*/plan.json")):
        plan = read_json(plan_path)
        require(plan["power_monitoring"] == "off" and set(plan["images"]) == set(IMAGES),
                f"E6: unexpected campaign in {plan_path}")
        plan_models = {model["name"]: model for model in plan["models"]}
        for job in plan["configurations"]:
            device, model, cap, length = (job[key] for key in ("device", "model", *WORKLOAD))
            hw, archive_hw = hardware[plan["host"], device]
            workload = plan_path.parent / device / model / f"cap_{cap}_tokens_{length}"
            paths = [path for path in selected.index if Path(path).parent.parent == workload.relative_to(root)]
            require(len(paths) == 1, f"E6: expected one selected attempt in {workload}")
            source = paths[0]
            seen.add(source)
            for attempt in sorted(workload.glob("attempt_*")):
                if attempt != (root / source).parent:
                    raw_path = attempt / "profile.json"
                    extra = read_json(raw_path) if raw_path.is_file() else {}
                    reasons = sorted({entry["error"] for entry in extra.get("failures", [])})
                    reason = ", ".join(reasons) or "no completed formal profile"
                    print(f"E6: excluded {attempt.relative_to(root)} "
                          f"({len(extra.get('images', []))} measured records): {reason}")
            path = root / source
            status = read_json(path.with_name("status.json"))
            profile = read_json(path)
            require(status["complete"] and status["exit_code"] == 0 and profile["complete"]
                    and not profile["failures"] and profile["stage_profiling"] == "on"
                    and profile["device"] == device and profile["quantization"] == "quanto-int4"
                    and profile["model"] == plan_models[model]["checkpoint"]
                    and profile["revision"] == plan_models[model]["revision"]
                    and profile["image_sha256"] == plan["images"]
                    and profile["workload"] == {"cap_px": cap, "target_tokens": length},
                    f"E6: selected attempt is invalid: {source}")
            measured = profile["images"]
            initial = profile["warmups"]
            planned = set(product(plan["images"], range(1, plan["rounds"] + 1)))
            metadata = selected.loc[source]
            require((metadata.hardware, metadata.model, metadata.cap_px, metadata.target_tokens)
                    == (archive_hw, model, cap, length)
                    and status["saved_requests"] == metadata.measured_requests == len(measured) == len(planned)
                    and {(Path(row["image"]).name, row["round"]) for row in measured} == planned
                    and len(initial) == metadata.warmups == len(plan["images"])
                    and {Path(row["image"]).name for row in initial} == set(plan["images"])
                    and all(not row["measured"] and row["round"] == 0 for row in initial)
                    and len({row["execution_index"] for row in initial + measured}) == len(initial + measured),
                    f"E6: unexpected recorded rounds in {source}")
            warmups += len(initial)
            batch = [request_record(row, source) for row in measured]
            require(all((row["cap_px"], row["target_tokens"]) == (cap, length) for row in batch)
                    and np.isclose(np.mean([row["latency_s"] for row in batch]),
                                   metadata.mean_latency_s, rtol=1e-10, atol=1e-10),
                    f"E6: selected attempt disagrees with archived coverage/mean: {source}")
            records.extend(dict(row, hardware=hw, model=models[model], precision="INT4") for row in batch)
    data = pd.DataFrame(records)
    expected = set(product(HARDWARE, (QWEN, SMOL), ("INT4",), CAPS, LENGTHS))
    require(seen == set(selected.index) and len(seen) == len(expected)
            and set(data[CONFIG].itertuples(index=False, name=None)) == expected,
            "E6: missing or unexpected selected configurations")
    print(f"E6: {len(seen)} complete configurations, {len(data)} measured requests, "
          f"{warmups} warm-ups excluded")
    return data


def summarize(data, keys, method):
    grouped = data.groupby(keys, sort=True)
    result = grouped[TIMES].agg(method).join(grouped.size().rename("n_requests"))
    result["source_profile"] = grouped["source_profile"].first()
    return result.reset_index()


def stage_shares(data):
    shares = data[STAGE_COLUMNS].div(data["latency_s"], axis=0).mul(100)
    shares.columns = list(STAGES)
    data = data.assign(dominant_stage=shares.idxmax(axis=1), dominant_pct=shares.max(axis=1))
    return data.join(shares.add_suffix("_pct"))


def matched(left, right, keys, values, names, context):
    first, second = names
    a = left[keys + values].rename(columns={column: f"{column}_{first}" for column in values})
    b = right[keys + values].rename(columns={column: f"{column}_{second}" for column in values})
    pairs = a.merge(b, on=keys, how="outer", validate="one_to_one", indicator=True)
    missing = pairs["_merge"].ne("both")
    if missing.any():
        for label, rows in pairs.loc[missing].groupby("_merge", observed=True):
            present = first if label == "left_only" else second
            counts = rows.groupby([key for key in keys if key != "round"], dropna=False).size()
            for group, count in counts.items():
                print(f"{context}: excluded {count} unpaired row(s); only {present} for {group}")
    result = pairs.loc[~missing].drop(columns="_merge")
    require(not result.empty, f"{context}: no matched measurements")
    return result


def short_image(image_id):
    return str(int(Path(image_id).stem))


def workload_label(cap, tokens):
    return f"{cap} px / {tokens} tokens"


def output_directory(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    path = parser.parse_args().output_dir.resolve()
    if any(path.is_relative_to(folder.resolve()) for folder in DATA.glob("E*") if folder.is_dir()):
        parser.error("choose an output directory outside the experiment source directories")
    return path


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65, "lines.linewidth": 1.15,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def export(fig, data, output, name):
    require(not data.empty, f"{name}: no data to export")
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "csv"):
        path = output / f"{name}.{suffix}"
        require(not path.is_symlink() and (not path.exists() or path.stat().st_nlink == 1),
                f"Unsafe output path: {path}")
        if suffix == "csv":
            data.to_csv(path, index=False)
        else:
            fig.savefig(path)
    plt.close(fig)
    print(f"Generated {name} (PNG, CSV)")
