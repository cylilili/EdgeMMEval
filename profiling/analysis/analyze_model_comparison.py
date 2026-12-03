"""Build PNG table reports from a three-model pipeline profiling sweep.

Uses Pillow for rendering and never loads model weights.
Statistics are recalculated from measured per-image records, not copied from
the stored summary. Input JSON and logs are never modified.

Usage (from the repository root):
    python profiling/analysis/analyze_model_comparison.py --experiment-dir PATH

Outputs: analysis/*.png and analysis/answers/*.png. No text reports are saved.
"""

import argparse
import json
import math
import re
import statistics as stats
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


STAGES = (
    "image_preprocessing", "vision_encoder", "multimodal_projection",
    "llm_prefill", "token_generation",
)
STAGE_LABELS = ("Preprocessing", "Vision", "Projection / preparation", "Prefill", "Generation")
MODELS = {
    "Qwen/Qwen3-VL-2B-Instruct": "Qwen 2B",
    "HuggingFaceTB/SmolVLM2-2.2B-Instruct": "Smol 2.2B",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": "Smol 500M",
}
LABELS = {
    "tench", "english springer", "cassette player", "chain saw", "church",
    "french horn", "garbage truck", "gas pump", "golf ball", "parachute",
}
PATTERN = re.compile(r"(resolution_(cls|cap)_(224|384|512|original)|generation_cap_(16|32|64|128))")


def describe(values):
    return {
        "mean": stats.mean(values), "median": stats.median(values),
        "sd": stats.stdev(values) if len(values) > 1 else None,
        "p90": sorted(values)[math.ceil(0.9 * len(values)) - 1],
        "min": min(values), "max": max(values),
    }


def number(value, context):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{context}: expected a finite number, got {value!r}")
    return value


def load_run(path, root):
    match = PATTERN.fullmatch(path.stem)
    if not match:
        raise ValueError(f"Unexpected sweep filename: {path}")
    data = json.loads(path.read_text())
    model = data["model"]
    if model not in MODELS:
        raise ValueError(f"Unsupported model: {model}")
    group = "generation" if match[4] else "resolution"
    task = "caption" if group == "generation" or match[2] == "cap" else "classification"
    resolution = 384 if group == "generation" else (0 if match[3] == "original" else int(match[3]))
    cap = int(match[4]) if group == "generation" else (64 if task == "caption" else 16)
    if (data["task"], data["max_image_side"], data["max_new_tokens"]) != (task, resolution, cap):
        raise ValueError(f"{path}: filename does not match configuration")
    images = data["images"]
    if not images or data["summary"]["count"] != len(images):
        raise ValueError(f"{path}: invalid image count")
    if data.get("stage_profiling") != "on":
        raise ValueError(f"{path}: this report requires stage profiling on")
    for item in images:
        latency = number(item["latency_seconds"], str(path))
        if latency <= 0 or item.get("measured") is not True:
            raise ValueError(f"{path}: expected a positive measured latency")
        stage_values = [number(item["stages_seconds"][k], f"{path}: {k}") for k in STAGES]
        if min(stage_values) < 0 or not math.isclose(sum(stage_values), latency, abs_tol=1e-6):
            raise ValueError(f"{path}: invalid stage decomposition")
        for key in ("input_tokens_including_visual_placeholders", "generated_tokens_including_special_tokens"):
            value = number(item[key], f"{path}: {key}")
            if value <= 0 or int(value) != value:
                raise ValueError(f"{path}: invalid token count")
        if item["generated_tokens_including_special_tokens"] > cap:
            raise ValueError(f"{path}: output exceeds token cap")
    latencies = [i["latency_seconds"] for i in images]
    stages = {
        k: {
            "mean_seconds": stats.mean(i["stages_seconds"][k] for i in images),
            "fraction_percent": 100 * sum(i["stages_seconds"][k] for i in images) / sum(latencies),
        }
        for k in STAGES
    }
    memory = {}
    for field in ("peak_allocated_mb", "peak_driver_allocated_mb", "recommended_max_memory_mb"):
        values = [number(i["memory"][field], f"{path}: {field}") for i in images if field in i["memory"]]
        memory[field] = max(values) / 1024 if values else None
    return {
        "source": str(path.relative_to(root)), "model_id": model, "model": MODELS[model],
        "group": group, "task": task, "resolution": resolution, "token_cap": cap,
        "count": len(images), "latency_seconds": describe(latencies), "stages": stages,
        "mean_input_tokens": stats.mean(i["input_tokens_including_visual_placeholders"] for i in images),
        "mean_output_tokens": stats.mean(i["generated_tokens_including_special_tokens"] for i in images),
        "at_cap_count": sum(i["generated_tokens_including_special_tokens"] == cap for i in images),
        "empty_answers": sum(not i["answer"].strip() for i in images),
        "exact_label_matches": sum(i["answer"].strip().lower() in LABELS for i in images) if task == "classification" else None,
        "memory_gib": memory, "data": data,
    }


def fmt(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def resolution_label(run):
    return "Original" if run["resolution"] == 0 else str(run["resolution"])


def validate_comparison(runs):
    seen = set()
    image_order = None
    settings = None
    prompts = {}
    for run in runs:
        key = (run["model_id"], run["group"], run["task"], run["resolution"], run["token_cap"])
        if key in seen:
            raise ValueError(f"Duplicate configuration: {key}")
        seen.add(key)
        d = run["data"]
        order = tuple(Path(i["image"]).name for i in d["images"])
        if len(set(order)) != len(order):
            raise ValueError(f"Duplicate images: {run['source']}")
        current = tuple(d.get(k) for k in (
            "device", "dtype", "attention_backend", "warmup", "load_on_cpu_first",
        )) + (
            tuple(sorted(d.get("environment", {}).items())),
            tuple(i.get("memory", {}).get("sampling_interval_ms") for i in d["images"]),
        )
        if image_order is not None and order != image_order:
            raise ValueError(f"Image list/order differs: {run['source']}")
        if settings is not None and settings != current:
            raise ValueError(f"Environment or runtime settings differ: {run['source']}")
        if run["task"] in prompts and prompts[run["task"]] != d["prompt"]:
            raise ValueError(f"Task prompt differs: {run['source']}")
        image_order, settings = order, current
        prompts[run["task"]] = d["prompt"]
    expected_per_model = 12
    warnings = []
    for model, label in MODELS.items():
        n = sum(r["model_id"] == model for r in runs)
        if n != expected_per_model:
            warnings.append(f"{label}: expected 12 configurations, found {n}.")
    return warnings


def font(size):
    for name in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    raise RuntimeError("A supported font is required to render the report")


def wrap_text(text, face, width):
    """Wrap by measured glyph width while preserving ordinary word boundaries."""
    lines = []
    for paragraph in str(text).split("\n"):
        line = ""
        for token in re.findall(r"[A-Za-z0-9_.:/%-]+|\s+|.", paragraph):
            if line and face.getlength(line + token) > width:
                lines.append(line.rstrip())
                line = ""
            if not line:
                token = token.lstrip()
            for char in token if face.getlength(token) > width else [token]:
                if line and face.getlength(line + char) > width:
                    lines.append(line.rstrip())
                    line = ""
                line += char
        lines.append(line)
    return lines


def render_table(path, title, notes, headers=(), rows=(), weights=None,
                 footer="EdgeMMEval | MPS · FP16 · eager | Stage profiling ON"):
    """Size each row from its wrapped text so nothing is clipped."""
    width, margin, padding = 2400, 64, 16
    body, heading, title_font = font(28), font(27), font(48)
    line_height = 42
    usable = width - margin * 2
    note_lines = [line for note in notes for line in wrap_text(note, body, usable)]
    top = 145 + len(note_lines) * line_height + 35
    prepared = []
    widths = []
    if headers:
        weights = weights or [1] * len(headers)
        widths = [int(usable * w / sum(weights)) for w in weights]
        widths[-1] += usable - sum(widths)
        for values, face in [(headers, heading), *[(row, body) for row in rows]]:
            if len(values) != len(headers):
                raise ValueError(f"Table column mismatch: {title}")
            wrapped = [wrap_text(v, face, w - 2 * padding) for v, w in zip(values, widths)]
            height = max(map(len, wrapped)) * line_height + 2 * padding
            prepared.append((wrapped, height, face))
    height = top + sum(h for _, h, _ in prepared) + 90
    canvas = Image.new("RGB", (width, height), "#f5f7fb")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, width, 12), fill="#3568d4")
    draw.text((margin, 47), title, font=title_font, fill="#15253e")
    y = 132
    for line in note_lines:
        draw.text((margin, y), line, font=body, fill="#53617a")
        y += line_height
    y = top
    for index, (wrapped, row_height, face) in enumerate(prepared):
        x = margin
        for lines, col_width in zip(wrapped, widths):
            fill = "#1d3558" if index == 0 else ("#ffffff" if index % 2 else "#eaf0f9")
            draw.rectangle((x, y, x + col_width, y + row_height), fill=fill, outline="#d4deed", width=1)
            for j, line in enumerate(lines):
                draw.text((x + padding, y + padding + j * line_height), line, font=face,
                          fill="#ffffff" if index == 0 else "#21334c")
            x += col_width
        y += row_height
    draw.text((margin, height - 60), footer, font=font(23), fill="#6b7990")
    canvas.save(path)


def configuration(run):
    if run["group"] == "generation":
        return f"Budget {run['token_cap']}"
    task = "Classification" if run["task"] == "classification" else "Caption"
    return f"{task} / {resolution_label(run)}"


def render_reports(runs, output, root, warnings):
    groups = [
        ("resolution", "classification", "02_resolution_classification", "Classification | Resolution Sweep", "Output limit: 16 tokens. Original means no external image downscaling."),
        ("resolution", "caption", "03_resolution_caption", "Image Captioning | Resolution Sweep", "Output limit: 64 tokens. Each configuration contains 10 measured images."),
        ("generation", "caption", "04_generation", "Image Captioning | Output Budget Sweep", "External longest-side limit: 384 pixels. Interpret latency alongside actual output length."),
    ]
    for group, task, filename, title, note in groups:
        selected = [r for r in runs if r["group"] == group and r["task"] == task]
        rows = []
        for r in selected:
            v = r["latency_seconds"]
            axis = resolution_label(r) if group == "resolution" else r["token_cap"]
            rows.append([axis, r["model"], r["count"], fmt(v["mean"]), fmt(v["median"]), fmt(v["sd"]), fmt(v["p90"]), f"{fmt(v['min'])}–{fmt(v['max'])}", fmt(r["mean_input_tokens"], 1), fmt(r["mean_output_tokens"], 1), f"{r['at_cap_count']}/{r['count']}"])
        render_table(output / f"{filename}.png", title, [note, "Latency is in seconds. SD and P90 describe variation across images, not independent repeated runs. Cap reached flags outputs for review."],
                     ["Size /\nbudget", "Model", "N", "Mean s", "Median s", "SD s", "P90 s", "Range s", "Mean input\ntokens", "Mean output\ntokens", "Cap\nreached"], rows,
                     [0.9, 1.35, 0.4, 0.85, 0.85, 0.8, 0.85, 1.45, 1, 1, 0.85])
        stages, memory = [], []
        for r in selected:
            dominant = max(range(len(STAGES)), key=lambda j: r["stages"][STAGES[j]]["mean_seconds"])
            stages.append([configuration(r), r["model"], *[f"{r['stages'][k]['mean_seconds']:.3f} / {r['stages'][k]['fraction_percent']:.1f}%" for k in STAGES], STAGE_LABELS[dominant]])
            m = r["memory_gib"]
            memory.append([configuration(r), r["model"], fmt(m["peak_allocated_mb"]), fmt(m["peak_driver_allocated_mb"]), fmt(m["recommended_max_memory_mb"]), r["empty_answers"], "N/A" if r["exact_label_matches"] is None else f"{r['exact_label_matches']}/{r['count']}"])
        suffix = filename.split("_", 1)[1]
        render_table(output / f"05_stages_{suffix}.png", title + " | Stage Costs", ["Each cell: mean seconds / share of total latency. Projection/preparation includes residual overhead derived by subtraction."],
                     ["Configuration", "Model", *STAGE_LABELS, "Dominant stage"], stages, [1.25, 1.25, 1.3, 1.3, 1.3, 1.3, 1.3, 1])
        render_table(output / f"06_memory_{suffix}.png", title + " | Memory and Output Checks", ["Memory is in GiB: the maximum sampled peak across images. Driver allocations include caches; the recommended working set is not a hard limit.", "Exact label match checks whether the answer is one of the ten allowed labels. It is not classification accuracy."],
                     ["Configuration", "Model", "Tensor peak\nGiB", "Driver peak\nGiB", "Recommended\nworking set GiB", "Empty\nanswers", "Exact label\nmatch"], memory, [1.3, 1.3, 1, 1, 1.1, 0.8, 1.2])
    rows = []
    for model, label in MODELS.items():
        a = next((r for r in runs if r["model_id"] == model and r["group"] == "resolution" and r["task"] == "caption" and r["resolution"] == 384), None)
        b = next((r for r in runs if r["model_id"] == model and r["group"] == "generation" and r["token_cap"] == 64), None)
        if a and b:
            same = sum(i["answer"] == j["answer"] for i, j in zip(a["data"]["images"], b["data"]["images"]))
            rows.append([label, fmt(a["latency_seconds"]["mean"]), fmt(b["latency_seconds"]["mean"]), f"{100 * (b['latency_seconds']['mean'] / a['latency_seconds']['mean'] - 1):+.1f}%", f"{same}/{a['count']}"])
    render_table(output / "07_same_configuration.png", "Same Configuration | Consistency Check", ["384 px / caption / 64-token limit: one run in the resolution sweep and one in the output-budget sweep.", "This check does not replace repeated experiments. Differences cannot be attributed directly to model architecture."],
                 ["Model", "Resolution sweep\nmean s", "Output-budget sweep\nmean s", "Relative change", "Identical answers"], rows)
    answer_dir = output / "answers"
    answer_dir.mkdir(exist_ok=True)
    for r in runs:
        model_folder = Path(r["source"]).parts[0]
        name = Path(r["source"]).stem
        rows = [[Path(i["image"]).name, fmt(i["latency_seconds"]), i["generated_tokens_including_special_tokens"], "Yes" if i["generated_tokens_including_special_tokens"] == r["token_cap"] else "No", i["answer"]] for i in r["data"]["images"]]
        render_table(answer_dir / f"{model_folder}_{name}.png", f"{r['model']} | {configuration(r)} | Per-image Answers", [f"Source: {r['source']}", f"Output limit: {r['token_cap']} tokens. Reaching the cap does not necessarily prove truncation. No automated quality score is assigned."],
                     ["Image", "Latency s", "Output\ntokens", "Cap\nreached", "Answer"], rows, [1.65, 0.75, 0.75, 0.8, 7])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.experiment_dir.resolve()
    output = (args.output_dir or root / "analysis").resolve()
    paths = sorted(p for p in root.glob("*/sweep/*.json") if not p.name.startswith("._"))
    if not paths:
        parser.error(f"No MODEL/sweep/*.json files in {root}")
    try:
        runs = [load_run(p, root) for p in paths]
        warnings = validate_comparison(runs)
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    runs.sort(key=lambda r: (r["group"], r["task"], r["resolution"] == 0, r["resolution"], r["token_cap"], list(MODELS).index(r["model_id"])))
    output.mkdir(parents=True, exist_ok=True)
    render_reports(runs, output, root, warnings)
    print(f"Validated {len(runs)} runs / {sum(r['count'] for r in runs)} image measurements.")
    report_count = sum(not p.name.startswith("._") for p in output.glob("*.png"))
    answer_count = sum(not p.name.startswith("._") for p in (output / "answers").glob("*.png"))
    print(f"Generated {report_count} report PNGs and {answer_count} answer PNGs in {output}")
    for warning in warnings:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
