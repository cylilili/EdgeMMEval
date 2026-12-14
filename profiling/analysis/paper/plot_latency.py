"""Generate deployment and latency figures from E1_2, E3, E4 and E6."""
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from common import (
    CAPS, CONDITION, CONFIG, DATA, HARDWARE, IMAGES, JETSON_CPU, JETSON_CUDA, LENGTHS, MODELS,
    MODEL_COLORS, PI, QWEN, SMOL, STAGE_COLUMNS, STAGES, WORKLOAD, WORKLOADS, export,
    load_archived_requests, load_e6_requests, load_feasibility, matched, output_directory, plt,
    require, set_style, short_image, stage_shares, summarize, workload_label,
)


def deployment_feasibility(data, output):
    palette = {"Completed": "#D4E6DD", "Memory guard": "#F3E2B9", "Allocator error": "#EBCFCC"}
    fig, axes = plt.subplots(1, 2, figsize=(3.55, 1.65), sharey=True, layout="constrained")
    for ax, precision in zip(axes, ("FP32", "INT4")):
        selected = data[data["precision"].eq(precision)]
        matrix = selected.set_index(["model", "hardware"])
        for row, model in enumerate(MODELS):
            for col, hardware in enumerate(HARDWARE):
                status = matrix.loc[(model, hardware), "status"]
                ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fc=palette[status], ec="white"))
                label = {"Completed": "Pass", "Memory guard": "Memory\nguard",
                         "Allocator error": "Allocator\nerror"}[status]
                ax.text(col, row, label, ha="center", va="center", fontsize=5.8)
        ax.set_title(precision)
        ax.set(xlim=(-0.5, 2.5), ylim=(2.5, -0.5))
        ax.set_xticks(range(len(HARDWARE)), [hw.rsplit(" ", 1)[0] + "\n" + hw.rsplit(" ", 1)[1] for hw in HARDWARE], fontsize=6)
        ax.set_yticks(range(len(MODELS)), MODELS)
        ax.tick_params(length=0)
        ax.spines[["left", "bottom"]].set_visible(False)
        print(f"E1_2: {precision} {selected['status'].eq('Completed').sum()}/{len(selected)} completed")
    export(fig, data, output, "deployment_feasibility")


def stage_contributions(e3, output):
    """Plot the three INT4 models for the matched E3 baseline on image 139."""
    selected = e3[e3["precision"].eq("INT4") & e3["image_id"].eq(IMAGES[0])
                  & e3["cap_px"].eq(384) & e3["target_tokens"].eq(16)]
    data = stage_shares(summarize(selected, CONDITION, "mean"))
    expected = pd.MultiIndex.from_product([HARDWARE, MODELS], names=["hardware", "model"])
    counts = data.set_index(["hardware", "model"])["n_requests"].reindex(expected)
    invalid = counts[counts.ne(10)]
    require(len(data) == len(expected) and invalid.empty,
            f"E3 stage contributions require exactly 10 requests for each of the nine "
            f"hardware/model pairs; invalid or missing counts: {invalid.to_dict()}")
    data.insert(0, "experiment", "E3")

    fig, axes = plt.subplots(3, 1, figsize=(3.5, 3.65), sharex=True, layout="constrained")
    for ax, hardware in zip(axes, HARDWARE):
        rows = data[data["hardware"].eq(hardware)].set_index("model").loc[list(MODELS)]
        left = np.zeros(len(rows))
        for stage, (label, color) in STAGES.items():
            share = rows[stage + "_pct"].to_numpy()
            ax.barh(rows.index, share, left=left, color=color, height=0.65, label=label)
            left += share
        ax.set_title(hardware, loc="left")
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
    axes[-1].set_xlabel("Share of mean request latency (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, columnspacing=1.1)
    output.mkdir(parents=True, exist_ok=True)
    pdf = output / "stage_contributions.pdf"
    require(not pdf.is_symlink() and (not pdf.exists() or pdf.stat().st_nlink == 1),
            f"Unsafe output path: {pdf}")
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(pdf, metadata={"CreationDate": None})
    export(fig, data, output, "stage_contributions")


def effective_visual_workload(e3, output):
    image = IMAGES[0]
    rows = e3[e3["image_id"].eq(image)]
    counts = rows.groupby(["model", "precision", "cap_px", "image_id"])["visual_placeholder_tokens"]
    require(counts.nunique(dropna=False).eq(1).all() and rows["visual_placeholder_tokens"].notna().all(),
            "E3: inconsistent visual placeholder count for image 139")
    visual = counts.agg(visual_placeholder_tokens="first", n_requests="size").reset_index()
    visual["series"] = "Visual placeholders"
    qwen = summarize(rows[rows["model"].eq(QWEN)], CONDITION, "median")
    keys = [key for key in CONDITION if key != "cap_px"]
    measures = ["vision_encoder_s", "llm_prefill_s", "source_profile", "n_requests"]
    pairs = matched(qwen[qwen["cap_px"].eq(768)], qwen[qwen["cap_px"].eq(384)],
                    keys, measures, ("768", "384"), "E3 visual workload")
    pairs["cap_px_numerator"], pairs["cap_px_denominator"] = 768, 384
    pairs["series"] = "Matched latency scaling"

    fig, (ax, scale) = plt.subplots(2, 1, figsize=(3.5, 3.55), layout="constrained")
    y = np.arange(len(MODELS))
    for cap, offset, color in zip(CAPS, (-0.17, 0.17), ("#A8BBCA", "#3274A1")):
        subset = visual[visual["cap_px"].eq(cap)].set_index("model").loc[list(MODELS)]
        bars = ax.barh(y + offset, subset["visual_placeholder_tokens"], height=0.27,
                       color=color, label=f"{cap} px")
        ax.bar_label(bars, padding=2, fontsize=6.5)
    ax.set_yticks(y, MODELS)
    ax.invert_yaxis()
    ax.set_xlim(0, visual["visual_placeholder_tokens"].max() * 1.2)
    ax.set_xlabel("Visual placeholders (image 139)")
    ax.legend(loc="lower right", frameon=False, ncols=2, bbox_to_anchor=(1, 1), borderaxespad=0)

    scale.axhline(1, color="#888888", lw=0.8, ls="--")
    for stage, offset in (("vision_encoder", -0.15), ("llm_prefill", 0.15)):
        label, color = STAGES[stage]
        column = stage + "_s"
        ratio = stage + "_768_over_384"
        pairs[ratio] = pairs[column + "_768"] / pairs[column + "_384"]
        for length, marker, shift in ((16, "o", -0.04), (64, "s", 0.04)):
            points = pairs[pairs["target_tokens"].eq(length)].set_index("hardware").loc[list(HARDWARE)]
            scale.scatter(y + offset + shift, points[ratio], c=color, marker=marker, s=22, zorder=3)
        print(f"E3 Qwen image {short_image(image)} {label}: "
              f"{pairs[ratio].min():.2f}–{pairs[ratio].max():.2f}× (768/384 px)")
    scale.set_xticks(y, HARDWARE)
    scale.set_ylabel("Qwen3-VL-2B\nlatency ratio (768 / 384)")
    stage_legend = [Patch(color=STAGES[stage][1], label=STAGES[stage][0])
                    for stage in ("vision_encoder", "llm_prefill")]
    length_legend = [Line2D([], [], marker=marker, linestyle="none", color="#343434",
                            markersize=4, label=f"{length} tokens")
                     for length, marker in ((16, "o"), (64, "s"))]
    scale.legend(handles=stage_legend + length_legend, loc="lower center",
                 bbox_to_anchor=(0.5, 1), ncols=2, frameon=False, borderaxespad=0)
    export(fig, pd.concat([visual, pairs], ignore_index=True), output, "effective_visual_workload")


def report_stage_changes(data, experiment, keys, dimension, comparisons):
    data = data.set_index(keys)
    for lower, upper in comparisons:
        first = data.xs(lower, level=dimension)["dominant_stage"]
        second = data.xs(upper, level=dimension)["dominant_stage"]
        paired = first.to_frame("from").join(second.rename("to"), how="inner", validate="one_to_one")
        changes = paired[paired["from"].ne(paired["to"])]
        transitions = ", ".join(f"{STAGES[a][0]} to {STAGES[b][0]} ({count})"
                                for (a, b), count in changes.value_counts().items())
        missing = len(first.index.symmetric_difference(second.index))
        print(f"{experiment} {dimension} {lower}→{upper}: "
              f"{len(changes)}/{len(paired)} dominant-stage changes; "
              f"{missing} unmatched conditions" + (f"; {transitions}" if transitions else ""))


def dominant_stages(e3, output):
    """Compare the dominant stage within matched E3 image conditions."""
    lengths = (16, 64)
    selected = e3[e3["precision"].eq("INT4") & e3["target_tokens"].isin(lengths)]
    means = summarize(selected, CONDITION, "mean")
    require(means["n_requests"].eq(10).all(),
            "E3 dominant stages require ten measured requests per available image condition")
    planned = pd.MultiIndex.from_product(
        [HARDWARE, MODELS, ("INT4",), CAPS, lengths, IMAGES], names=CONDITION,
    )
    data = stage_shares(means).set_index(CONDITION).reindex(planned).reset_index()
    data["n_requests"] = data["n_requests"].fillna(0).astype(int)

    pair_keys = [key for key in CONDITION if key != "target_tokens"]
    pairs = data.pivot(index=pair_keys, columns="target_tokens", values="dominant_stage")
    pairs["pair_complete"] = pairs[list(lengths)].notna().all(axis=1)
    pairs["dominant_stage_changed"] = (
        pairs[16].ne(pairs[64]).astype("boolean").where(pairs["pair_complete"])
    )
    pair_columns = ["pair_complete", "dominant_stage_changed"]
    data = data.join(pairs[pair_columns], on=pair_keys, validate="many_to_one")
    data["measurement_status"] = np.select(
        [data["pair_complete"], data["n_requests"].eq(0)],
        ["matched", "missing"], default="unpaired",
    )
    data.insert(0, "experiment", "E3")

    for model in MODELS:
        model_pairs = pairs.xs(model, level="model")
        complete = model_pairs[model_pairs["pair_complete"]]
        print(f"E3 {model}: {complete['dominant_stage_changed'].sum()}/{len(complete)} "
              f"dominant-stage transitions; {len(complete)}/{len(model_pairs)} complete image pairs")
    print(f"E3 dominant stages: {data['pair_complete'].sum()}/{len(data)} matched image conditions, "
          f"{data['n_requests'].sum()} measured requests")

    fig, axes = plt.subplots(3, 1, figsize=(3.55, 3.75), sharex=True, layout="constrained")
    workloads = [(cap, image, length) for cap in CAPS for image in IMAGES for length in lengths]
    # Separate the cap blocks while keeping the two token counts adjacent for each image.
    positions = [index + 0.6 * (cap == CAPS[1]) for index, (cap, _, _) in enumerate(workloads)]
    lookup = data.set_index(["hardware", "model", "cap_px", "image_id", "target_tokens"])
    missing_color = "#E8E8E8"
    for ax, hardware in zip(axes, HARDWARE):
        for y, model in enumerate(MODELS):
            for x, (cap, image, length) in zip(positions, workloads):
                cell = lookup.loc[(hardware, model, cap, image, length)]
                stage = cell["dominant_stage"]
                status = cell["measurement_status"]
                color = STAGES[stage][1] if status == "matched" else missing_color
                label = f"{cell['dominant_pct']:.0f}%" if status == "matched" else (
                    "—" if status == "missing" else "×"
                )
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc=color, ec="white", lw=0.65))
                ax.text(x, y, label, ha="center", va="center", fontsize=5.8,
                        color="white" if stage == "vision_encoder" and status == "matched" else "#151515")
        ax.set(xlim=(positions[0] - 0.5, positions[-1] + 0.5), ylim=(len(MODELS) - 0.5, -0.5))
        ax.set_yticks(range(len(MODELS)), MODELS)
        ax.tick_params(length=0, pad=2)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_title(hardware, loc="left")
    bottom = axes[-1]
    bottom.set_xticks(positions, [length for _, _, length in workloads], fontsize=6)
    labels = bottom.get_xaxis_transform()
    for index in range(0, len(workloads), len(lengths)):
        center = (positions[index] + positions[index + 1]) / 2
        bottom.text(center, -0.26, short_image(workloads[index][1]), transform=labels,
                    ha="center", va="top", fontsize=6.5)
    for index, cap in enumerate(CAPS):
        start = index * len(IMAGES) * len(lengths)
        center = (positions[start] + positions[start + len(IMAGES) * len(lengths) - 1]) / 2
        bottom.text(center, -0.44, f"{cap} px cap", transform=labels,
                    ha="center", va="top", fontsize=7)
    for label, y in (("Output tokens", -0.08), ("COCO image", -0.26)):
        bottom.text(positions[0] - 0.65, y, label, transform=labels,
                    ha="right", va="top", fontsize=6.5)

    matched_stages = data.loc[data["pair_complete"], "dominant_stage"]
    handles = [Patch(color=color, label=label) for key, (label, color) in STAGES.items()
               if matched_stages.eq(key).any()]
    if data["measurement_status"].eq("missing").any():
        handles.append(Patch(color=missing_color, label="— Missing"))
    if data["measurement_status"].eq("unpaired").any():
        handles.append(Patch(color=missing_color, label="× Unpaired"))
    fig.legend(handles=handles, loc="outside upper center", frameon=False,
               ncols=min(len(handles), 3), columnspacing=0.9)
    export(fig, data, output, "dominant_stages")


def hardware_speedup(output):
    """Plot E4's ratios of matched per-image stage medians."""
    source = DATA / "E4" / "stage_speedup.csv"
    ratios = pd.read_csv(source, dtype={"paired_complete": "boolean"}, float_precision="round_trip")
    jetson_comparison = f"{JETSON_CPU} / {JETSON_CUDA}"
    pi_comparison = f"{PI} / {JETSON_CPU}"
    selected = ratios[ratios["comparison"].isin([jetson_comparison, pi_comparison])
                      & ratios["model_key"].str.endswith("_int4", na=False)].copy()
    selected["model"] = selected["model"].str.removesuffix(" INT4")
    pair_keys = ["comparison", "model", "image_id", *WORKLOAD]
    planned = {(comparison, model, image, cap, length)
               for comparison in (jetson_comparison, pi_comparison) for model in MODELS
               for image in IMAGES for cap, length in WORKLOADS}
    require(len(selected) == len(planned)
            and set(selected[pair_keys].itertuples(index=False, name=None)) == planned,
            "E4 stage_speedup.csv has missing, duplicate or unexpected planned comparisons")
    complete = (selected["paired_complete"].fillna(False) & selected["baseline_n"].eq(10)
                & selected["target_n"].eq(10))
    for row in selected[~complete].itertuples(index=False):
        print(f"E4 excluded {row.comparison}, {row.model}, image {short_image(row.image_id)}, "
              f"{workload_label(row.cap_px, row.target_tokens)}: "
              f"{row.baseline_n}/10 baseline and {row.target_n}/10 target requests")

    metadata = ["comparison", "model", *WORKLOAD]
    jetson = selected[complete & selected["comparison"].eq(jetson_comparison)]
    pi = selected[complete & selected["comparison"].eq(pi_comparison)]
    data = pd.concat([
        jetson.melt(id_vars=metadata, value_vars=[stage + "_speedup" for stage in STAGES],
                    var_name="stage", value_name="ratio").assign(panel="a"),
        pi.melt(id_vars=metadata, value_vars=["token_generation_speedup"],
                var_name="stage", value_name="ratio").assign(panel="b"),
    ], ignore_index=True)
    data["stage"] = data["stage"].str.removesuffix("_speedup")
    data["workload"] = [workload_label(cap, length) for cap, length in data[WORKLOAD].itertuples(index=False)]
    require(np.isfinite(data["ratio"]).all() and data["ratio"].gt(0).all(),
            "E4 has missing or nonpositive speedup ratios for a complete comparison")
    summary = data.groupby(["comparison", "panel", "model", "workload", "stage"], sort=False).agg(
        median_ratio=("ratio", "median"), min_ratio=("ratio", "min"),
        max_ratio=("ratio", "max"), matched_image_count=("ratio", "size"),
    ).reset_index()
    lookup = summary.set_index(["comparison", "stage", "model", "workload"], verify_integrity=True)

    fig, (ax, lower) = plt.subplots(2, 1, figsize=(3.55, 3.95), sharex=True,
                                    gridspec_kw={"height_ratios": [2.4, 1]}, layout="constrained")
    markers = dict(zip(WORKLOADS, ("o", "s")))

    def plot_medians(axis, position, comparison, model, stage, workload_offset=0.075):
        color = MODEL_COLORS[model]
        for ((cap, length), marker), offset in zip(markers.items(), (-workload_offset, workload_offset)):
            workload = workload_label(cap, length)
            key = (comparison, stage, model, workload)
            require(key in lookup.index, f"E4 has no valid matched image ratios for {key}")
            row = lookup.loc[key]
            y = position + offset
            axis.hlines(y, row["min_ratio"], row["max_ratio"], color=color, alpha=0.75, lw=0.9)
            axis.plot(row["median_ratio"], y, marker=marker, markersize=2.65,
                      color=color, linestyle="none", zorder=3)

    for position, stage in enumerate(STAGES):
        for model, offset in zip(MODELS, (-0.28, 0, 0.28)):
            plot_medians(ax, position + offset, jetson_comparison, model, stage)
    for position, model in enumerate(MODELS):
        plot_medians(lower, position, pi_comparison, model, "token_generation", workload_offset=0.105)
    ax.set_title(f"(a) {jetson_comparison}", loc="left")
    ax.set_yticks(range(len(STAGES)), [label for label, _ in STAGES.values()])
    ax.set_ylim(len(STAGES) - 0.5, -0.5)
    lower.set_title(f"(b) {pi_comparison} generation", loc="left")
    lower.set_yticks(range(len(MODELS)), MODELS)
    lower.set_ylim(len(MODELS) - 0.5, -0.5)
    for axis in (ax, lower):
        axis.set_xscale("log")
        axis.axvline(1, color="#888888", ls="--", lw=0.8)
        axis.grid(axis="x", which="major", color="#EBEBEB", lw=0.6)
        axis.set_axisbelow(True)
    lower.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    lower.set_xlabel("Stage-latency ratio (×, log scale)\nMedians with observed min–max")
    model_handles = [Patch(color=MODEL_COLORS[model], label=model) for model in MODELS]
    fig.legend(handles=model_handles, loc="outside upper center", ncols=3, frameon=False,
               handlelength=1, handletextpad=0.4, columnspacing=0.85)
    workload_handles = [
        Line2D([], [], color="#444444", marker=marker, linestyle="none", markersize=4,
               label=workload_label(cap, length))
        for (cap, length), marker in markers.items()
    ]
    fig.legend(handles=workload_handles, loc="outside lower center", ncols=2, frameon=False)
    export(fig, summary, output, "hardware_speedup")


def compare_models(requests):
    """Match the selected E6 profiles and verify the archived model comparisons."""
    keys = [key for key in CONFIG if key != "model"]
    aggregate = summarize(requests, CONFIG, "mean")
    values = ["latency_s", *STAGE_COLUMNS, "source_profile", "n_requests"]
    data = matched(aggregate[aggregate["model"].eq(QWEN)], aggregate[aggregate["model"].eq(SMOL)],
                   keys, values, ("qwen", "smol"), "E6 model comparison")

    by_image = summarize(requests, CONDITION, "mean")
    require(by_image["n_requests"].eq(5).all(), "E6 model analysis needs five requests per image")
    images = matched(by_image[by_image["model"].eq(QWEN)], by_image[by_image["model"].eq(SMOL)],
                     [*keys, "image_id"], ["latency_s"], ("qwen", "smol"), "E6 image-level ranking")
    images["qwen_over_smol"] = images["latency_s_qwen"] / images["latency_s_smol"]
    images["faster_model"] = np.select(
        [images["qwen_over_smol"].lt(1), images["qwen_over_smol"].gt(1)], [QWEN, SMOL], default="Tie",
    )
    images["qwen_faster"] = images["qwen_over_smol"].lt(1)
    image_counts = images.groupby(keys).agg(matched_images=("image_id", "size"),
                                             qwen_faster_images=("qwen_faster", "sum"))
    require(images["image_id"].isin(IMAGES).all() and image_counts["matched_images"].eq(len(IMAGES)).all(),
            "E6 model analysis needs the same three matched images for each comparison")
    by_image_fields = ["latency_s_qwen", "latency_s_smol", "qwen_over_smol", "faster_model"]
    data = data.join(image_counts, on=keys, validate="one_to_one")
    require(data["matched_images"].eq(len(IMAGES)).all()
            and data["n_requests_qwen"].eq(5 * len(IMAGES)).all()
            and data["n_requests_smol"].eq(5 * len(IMAGES)).all(),
            "E6 model comparison has incomplete request coverage")
    for image in IMAGES:
        prefix = f"image_{short_image(image)}_"
        columns = images[images["image_id"].eq(image)].set_index(keys)[by_image_fields]
        data = data.join(columns.add_prefix(prefix), on=keys, validate="one_to_one")
    data = data.assign(numerator_model=QWEN, denominator_model=SMOL, n_requests_per_image=5,
                       qwen_over_smol=data["latency_s_qwen"] / data["latency_s_smol"],
                       qwen_minus_smol_s=data["latency_s_qwen"] - data["latency_s_smol"])
    stage_deltas = []
    for stage in STAGES:
        delta = stage + "_qwen_minus_smol_s"
        data[delta] = data[stage + "_s_qwen"] - data[stage + "_s_smol"]
        stage_deltas.append(delta)
    data["stage_closure_error_s"] = data["qwen_minus_smol_s"] - data[stage_deltas].sum(axis=1)
    require(np.allclose(data["stage_closure_error_s"], 0, atol=1e-6, rtol=0),
            "E6 total latency difference does not close to the sum of stage differences")

    source = DATA / "E6" / "tables" / "matched_model_comparisons.csv"
    archived = pd.read_csv(source)
    archived["hardware"] = archived["hardware"].replace({"Orin CPU": JETSON_CPU, "Orin CUDA": JETSON_CUDA})
    archive_keys = ["hardware", *WORKLOAD]
    archive = archived.set_index(archive_keys, verify_integrity=True).sort_index()
    calculated = data.set_index(archive_keys, verify_integrity=True).sort_index()
    require(calculated.index.equals(archive.index), "E6 archived and recomputed comparison coverage differ")
    archived_fields = {
        "latency_s_qwen": "qwen_mean_latency_s", "latency_s_smol": "smol_mean_latency_s",
        **{field: field for field in ("qwen_over_smol", "qwen_minus_smol_s", *stage_deltas)},
        **{f"image_{short_image(image)}_qwen_over_smol": f"image_{short_image(image)}_qwen_over_smol"
           for image in IMAGES},
    }
    for column, archive_column in archived_fields.items():
        require(np.allclose(calculated[column], archive[archive_column], rtol=1e-10, atol=1e-9),
                f"E6 request calculations disagree with matched_model_comparisons.csv: {archive_column}")
    for column in ("matched_images", "qwen_faster_images"):
        require(calculated[column].eq(archive[column]).all(),
                f"E6 image ranking counts disagree with matched_model_comparisons.csv: {column}")
    print(f"E6: verified {len(data)} comparisons and their per-image rankings against {source.name}")
    print(f"E6: maximum absolute stage-closure error {data['stage_closure_error_s'].abs().max():.3g} s")
    return data


def ranking_export_data(data):
    columns = ["hardware", "precision", *WORKLOAD, "numerator_model", "denominator_model",
               "source_profile_qwen", "source_profile_smol", "n_requests_qwen", "n_requests_smol",
               "latency_s_qwen", "latency_s_smol", "qwen_over_smol",
               "n_requests_per_image", "matched_images", "qwen_faster_images"]
    columns.extend(f"image_{short_image(image)}_{field}" for image in IMAGES
                   for field in ("latency_s_qwen", "latency_s_smol", "qwen_over_smol", "faster_model"))
    return data[columns]


def jetson_cpu_crossover(comparisons):
    rows = comparisons[comparisons["hardware"].eq(JETSON_CPU) & comparisons["cap_px"].eq(768)]
    rows = rows.sort_values("target_tokens")
    tokens = rows["target_tokens"].to_numpy()
    ratios = rows["qwen_over_smol"].to_numpy()
    intervals = [(start, end) for start, end, left, right in zip(tokens, tokens[1:], ratios, ratios[1:])
                 if left < 1 < right]
    require(len(intervals) == 1, "E6 needs one measured Jetson CPU crossover interval for the 768 px cap")
    return intervals[0]


def model_ranking(comparisons, output):
    data = comparisons[comparisons["hardware"].eq(JETSON_CPU)]
    start, end = jetson_cpu_crossover(data)
    fig, ax = plt.subplots(figsize=(3.5, 2.45), layout="constrained")
    ax.axvspan(start, end, color="#665689", alpha=0.10, zorder=0)
    ax.axhline(1, color="#777777", lw=0.8, ls="--")
    for cap, line, marker, color in zip(CAPS, ("-", "--"), ("o", "s"), ("#3274A1", "#665689")):
        rows = data[data["cap_px"].eq(cap)].sort_values("target_tokens")
        ax.plot(rows["target_tokens"], rows["qwen_over_smol"], linestyle=line, marker=marker,
                color=color, markersize=3.5, label=f"{cap} px")
    ax.text((start + end) / 2, 0.53, "Crossover interval\n(768 px)", ha="center",
            va="bottom", color="#514771", fontsize=7)
    ax.set_xticks(LENGTHS)
    ax.set_yticks([0.5, 0.6, 0.8, 1.0, 1.2])
    ax.set_ylim(0.5, 1.2)
    ax.set_title(JETSON_CPU, loc="left")
    ax.set_xlabel("Output tokens")
    ax.set_ylabel("Mean latency ratio (Qwen / Smol)")
    ax.legend(loc="upper left", ncols=2, frameon=False, handlelength=1.8, columnspacing=1.1)
    export(fig, ranking_export_data(data), output, "model_ranking")


def model_ranking_all_modes(data, output):
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 3.5), sharex=True, sharey=True, layout="constrained")
    for ax, hardware in zip(axes, HARDWARE):
        ax.axhline(1, color="#777777", lw=0.8, ls="--")
        ax.set_title(hardware, loc="left")
        for cap, line, marker, color in zip(CAPS, ("-", ":"), ("o", "s"), ("#3274A1", "#665689")):
            rows = data[data["hardware"].eq(hardware) & data["cap_px"].eq(cap)].sort_values("target_tokens")
            ax.plot(rows["target_tokens"], rows["qwen_over_smol"], linestyle=line, marker=marker,
                    color=color, markersize=3.5, label=f"{cap} px")
            lengths = rows["target_tokens"].to_numpy()
            ratios = rows["qwen_over_smol"].to_numpy()
            intervals = [f"{a}–{b}" for a, b, x, y in zip(lengths, lengths[1:], ratios, ratios[1:])
                         if (x - 1) * (y - 1) < 0]
            print(f"E6 ranking {hardware}, {cap} px: "
                  f"{'crossing between ' + ', '.join(intervals) + ' tokens' if intervals else 'no strict reversal'}; "
                  f"ratios {', '.join(f'{length}={ratio:.3f}' for length, ratio in zip(lengths, ratios))}")
    cap_pairs = data.pivot(index=["hardware", "target_tokens"], columns="cap_px", values="qwen_over_smol")
    reversed_caps = cap_pairs[(cap_pairs[384] - 1) * (cap_pairs[768] - 1) < 0]
    for (hardware, length), row in reversed_caps.iterrows():
        print(f"E6 ranking {hardware}, {length} tokens: reversal across 384–768 px "
              f"({row[384]:.3f}→{row[768]:.3f})")
    axes[-1].set_xticks(LENGTHS)
    axes[-1].set_xlabel("Output tokens")
    fig.supylabel("Mean latency ratio (Qwen / Smol)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    export(fig, ranking_export_data(data), output, "model_ranking_all_modes")



def latency_components(comparisons, output):
    data = comparisons[comparisons["hardware"].eq(JETSON_CPU)].copy()
    start, end = jetson_cpu_crossover(data)
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.25), sharex=True, sharey=True, layout="constrained")
    for ax, cap in zip(axes, CAPS):
        if cap == 768:
            ax.axvspan(start, end, color="#665689", alpha=0.10, zorder=0)
        ax.axhline(0, color="#777777", lw=0.7)
        ax.set_title(f"{cap} px cap", loc="left")
        rows = data[data["cap_px"].eq(cap)].sort_values("target_tokens")
        for stage, (label, color) in STAGES.items():
            ax.plot(rows["target_tokens"], rows[stage + "_qwen_minus_smol_s"], marker="o",
                    markersize=3, color=color, label=label)
        ax.plot(rows["target_tokens"], rows["qwen_minus_smol_s"], color="black", ls="--",
                marker="D", markersize=3.8, lw=1.4, label="Total latency", zorder=4)
    axes[-1].set_xticks(LENGTHS)
    axes[-1].set_xlabel("Output tokens")
    fig.supylabel("Qwen − Smol latency (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, columnspacing=1.1)
    export(fig, data, output, "latency_components")


def latency_variability(e6_requests, output):
    selected_lengths = (32, 48, 64)
    data = e6_requests[e6_requests["hardware"].eq(PI) & e6_requests["model"].eq(SMOL)
                       & e6_requests["cap_px"].eq(384) & e6_requests["target_tokens"].isin(selected_lengths)]
    data = data.sort_values(["target_tokens", "execution_index"]).copy()
    data["generation_s_per_token"] = data["token_generation_s"] / data["generated_tokens"]
    image_colors = dict(zip(IMAGES, ("#3274A1", "#BC6052", "#665689")))
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 3.7), sharex=True, sharey=True, layout="constrained")
    for ax, length in zip(axes, selected_lengths):
        rows = data[data["target_tokens"].eq(length)]
        ax.plot(rows["execution_index"], rows["generation_s_per_token"], color="#B5B5B5", zorder=1)
        for image, color in image_colors.items():
            points = rows[rows["image_id"].eq(image)]
            ax.scatter(points["execution_index"], points["generation_s_per_token"], s=14,
                       color=color, label=short_image(image), zorder=2)
        ax.set_title(f"{length} tokens", loc="left")
        print(f"E6 Pi 5 CPU SmolVLM2-500M, 384 px, {length} tokens: {len(rows)} requests, "
              f"{rows['generation_s_per_token'].min():.3f}–{rows['generation_s_per_token'].max():.3f} s/token")
    axes[-1].set_xticks(range(int(data["execution_index"].min()), int(data["execution_index"].max()) + 1, 2))
    axes[-1].set_xlabel("Recorded execution index (after warm-up)")
    fig.supylabel("Generation latency (s/token)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", title="COCO image", title_fontsize=7,
               ncols=3, frameon=False)
    columns = [*CONDITION, "source_profile", "round", "execution_index", "generated_tokens",
               "token_generation_s", "generation_s_per_token"]
    export(fig, data[columns], output, "latency_variability")


def main():
    output = output_directory(__doc__)
    set_style()
    feasibility = load_feasibility()
    e3 = load_archived_requests("E3")
    e4 = load_archived_requests("E4")
    e6_requests = load_e6_requests()
    reused = [*CONDITION, "profile_sha256", "round", "execution_index", "latency_s"]
    require(len(e4.merge(e3[reused], on=reused, validate="one_to_one")) == len(e4),
            "E4 is expected to reuse the archived E3 measurements")
    print(f"E4: all {len(e4)} requests reuse E3 archive records; E3 coverage counts them once")
    main_stages = stage_shares(summarize(e3, CONDITION, "mean"))
    report_stage_changes(main_stages, "E3", CONDITION, "target_tokens", [(16, 64)])
    report_stage_changes(main_stages, "E3", CONDITION, "cap_px", [(384, 768)])
    comparisons = compare_models(e6_requests)
    deployment_feasibility(feasibility, output)
    stage_contributions(e3, output)
    effective_visual_workload(e3, output)
    dominant_stages(e3, output)
    hardware_speedup(output)
    model_ranking(comparisons, output)
    model_ranking_all_modes(comparisons, output)
    latency_components(comparisons, output)
    latency_variability(e6_requests, output)


if __name__ == "__main__":
    main()
