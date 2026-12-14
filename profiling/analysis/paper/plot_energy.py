"""Generate the four energy figures from the formal 100 ms E5 campaign."""
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from common import (
    CONDITION, CONFIG, DATA, HARDWARE, IMAGES, JETSON_CPU, JETSON_CUDA, MODELS, MODEL_COLORS, PHASES,
    QWEN, SMOL, WORKLOAD, WORKLOADS, export, load_archived_requests, matched, output_directory, plt,
    require, set_style, short_image, workload_label,
)


IMAGE_MARKERS = dict(zip(IMAGES, ("o", "s", "^")))


def cuda_energy_reduction(output):
    """Plot normalized E5 CUDA metrics from matched INT4 request pairs."""
    root = DATA / "E5"
    image_keys = ["model_key", "image_id", *WORKLOAD]
    archive = pd.read_csv(root / "jetson_paired_efficiency.csv",
                          dtype={"paired_valid": "boolean"}, float_precision="round_trip")
    scope = archive[archive["model_key"].str.endswith("_int4", na=False)]
    require(not scope.duplicated([*image_keys, "round"]).any(),
            "E5: duplicate INT4 CPU/CUDA request pair")
    pairs = scope[scope["paired_valid"].fillna(False)].copy()
    pairs["model"] = pairs["model"].str.removesuffix(" INT4")

    configs = pd.read_csv(root / "configuration_results.csv")
    configs = configs[configs["precision"].eq("INT4")]
    cpu = configs[configs["hardware"].eq(JETSON_CPU)].set_index(image_keys, verify_integrity=True)
    cuda = configs[configs["hardware"].eq(JETSON_CUDA)].set_index(image_keys, verify_integrity=True).reindex(cpu.index)
    counts = pairs.groupby(image_keys).size()
    require(counts.index.isin(cpu.index).all() and cpu["planned"].eq(cuda["planned"]).all(),
            "E5: paired requests do not match the CPU/CUDA configuration records")
    justified = counts.reindex(cpu.index, fill_value=0)
    minimum = (cpu["energy_n"] + cuda["energy_n"] - cpu["planned"]).clip(lower=0)
    maximum = np.minimum(cpu["energy_n"], cuda["energy_n"])
    require(justified.ge(minimum).all() and justified.le(maximum).all(),
            "E5: valid pair counts conflict with the per-image energy coverage")
    for hardware in (cpu, cuda):
        measured = hardware.loc[counts.index]
        require(measured["n"].eq(10).all() and measured["inference_status"].eq("Complete").all(),
                "E5: valid pairs must come from complete inference conditions")
    for row in cuda.loc[justified.eq(0)].reset_index().itertuples(index=False):
        print(f"E5 CUDA: no valid pair for {row.model}, image {short_image(row.image_id)}, "
              f"{workload_label(row.cap_px, row.target_tokens)} ({row.n}/{row.planned} measured): {row.reason}")

    fields = ["cpu_latency_s", "cuda_latency_s", "cpu_energy_j", "cuda_energy_j", "power_ratio"]
    require(np.isfinite(pairs[fields]).all().all() and pairs[fields].gt(0).all().all(),
            "E5: valid pairs must contain positive finite latency, energy and power measurements")
    pairs["latency_ratio"] = pairs["cuda_latency_s"] / pairs["cpu_latency_s"]
    pairs["energy_ratio"] = pairs["cuda_energy_j"] / pairs["cpu_energy_j"]
    # The paired archive already records CUDA/CPU average power from the measured power windows.
    closure = pairs["latency_ratio"] * pairs["power_ratio"] - pairs["energy_ratio"]
    require(np.allclose(closure, 0, atol=1e-10, rtol=0),
            "E5: per-pair CUDA/CPU energy ratio disagrees with latency ratio times power ratio")

    metrics = {
        "latency_ratio": ("Latency", "#3274A1"),
        "power_ratio": ("Average power", "#D9A54A"),
        "energy_ratio": ("Request energy", "#BC6052"),
    }
    group_keys = ["model", *WORKLOAD]
    grouped = pairs.groupby([*group_keys, "image_id"], sort=True)
    by_image = (grouped[list(metrics)].median()
                .join(grouped.size().rename("valid_request_pair_count")).reset_index())
    coverage = by_image.groupby(group_keys).agg(
        matched_image_count=("image_id", "size"), valid_request_pair_count=("valid_request_pair_count", "sum"),
    )
    require(set(coverage.index) == {(model, cap, length) for model in MODELS for cap, length in WORKLOADS},
            "E5: missing model/workload summary for CUDA ratios")
    data = by_image.melt(id_vars=group_keys, value_vars=list(metrics), var_name="metric", value_name="ratio")
    data = (data.groupby([*group_keys, "metric"])
            .agg(median_ratio=("ratio", "median"), min_ratio=("ratio", "min"), max_ratio=("ratio", "max"))
            .join(coverage, on=group_keys).reset_index())
    data["workload"] = [workload_label(cap, length) for cap, length in data[WORKLOAD].itertuples(index=False)]

    print(f"E5 CUDA: {len(by_image)} matched image conditions, {len(pairs)} valid request pairs, "
          f"maximum pair closure error {closure.abs().max():.3g}")
    for metric, (label, _) in metrics.items():
        print(f"E5 {label} CUDA/CPU: {by_image[metric].min():.6f}–{by_image[metric].max():.6f} "
              "across per-image medians")
    savings = 100 * (1 - by_image["energy_ratio"])
    print(f"E5 energy savings: {savings.min():.3f}–{savings.max():.3f}% across per-image medians")

    fig, axes = plt.subplots(2, 1, figsize=(3.55, 3.65), sharex=True, sharey=True, layout="constrained")
    x = np.arange(len(MODELS))
    total_height = data["max_ratio"].max() * 1.16
    for ax, panel, (cap, length) in zip(axes, ("a", "b"), WORKLOADS):
        workload = workload_label(cap, length)
        rows = data[data["workload"].eq(workload)].set_index(["metric", "model"])
        ax.set_title(f"({panel}) {workload}", loc="left")
        ax.axhline(1, color="#666666", lw=0.8, ls="--", zorder=4, label="CPU baseline")
        for (metric, (label, color)), offset in zip(metrics.items(), (-0.22, 0, 0.22)):
            group = rows.loc[metric].loc[list(MODELS)]
            height = group["median_ratio"].to_numpy()
            low = group["min_ratio"].to_numpy()
            high = group["max_ratio"].to_numpy()
            centers = x + offset
            ax.bar(centers, height, width=0.20, color=color, label=label,
                   yerr=np.array([height - low, high - height]),
                   error_kw={"ecolor": "#303030", "elinewidth": 0.65,
                             "capthick": 0.65, "capsize": 2})
            for center, value, upper in zip(centers, height, high):
                ax.text(center, upper + 0.045, f"{value:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_ylim(0, total_height)
        ax.set_yticks([0, 0.5, 1, 1.5, 2])
        ax.grid(axis="y", color="#EBEBEB", lw=0.6)
        ax.set_axisbelow(True)
    axes[-1].set_xticks(x, [*MODELS[:-1], f"{MODELS[-1]}*"], fontsize=6.8)
    fig.supylabel("Normalized value (CPU = 1)")
    fig.supxlabel(f"* {MODELS[-1]} CUDA measurements cover image 139 only.", fontsize=6.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="outside upper center",
               ncols=4, frameon=False, handlelength=1.25, handletextpad=0.45, columnspacing=0.8)
    columns = ["model", "workload", "metric", "median_ratio", "min_ratio", "max_ratio",
               "matched_image_count", "valid_request_pair_count"]
    export(fig, data[columns], output, "cuda_energy_reduction")


def phase_energy_distribution(valid, output):
    columns = [phase + "_energy_j" for phase in PHASES]
    eligible = valid[valid["phase_valid"]]
    image_group = eligible.groupby(CONDITION, sort=True)
    totals = image_group[["energy_j", *columns]].sum()
    share_columns = [phase + "_pct" for phase in PHASES]
    shares = totals[columns].div(totals["energy_j"], axis=0).mul(100)
    shares.columns = share_columns
    per_image = shares.join(image_group.size().rename("n_requests")).reset_index()
    group = per_image.groupby(CONFIG, sort=True)
    data = (group[share_columns].mean()
            .join(group["n_requests"].sum())
            .join(group["image_id"].agg(n_images="size", image_ids="|".join))
            .reset_index())
    sources = (eligible.groupby(CONFIG, sort=True)
               .agg(boundary=("boundary", "first"), source_profile=("source_profile", "first"))
               .reset_index())
    data = data.merge(sources, on=CONFIG, validate="one_to_one")

    phase_style = (("Image + prefill", "#3274A1"), ("Decode + postprocess", "#BC6052"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.18, 1, 0.82))
    for ax, hardware in zip(axes, HARDWARE):
        rows = data[data["hardware"].eq(hardware)].set_index(["model", *WORKLOAD])
        for model_index, model in enumerate(MODELS):
            for (cap, tokens), offset in zip(WORKLOADS, (-0.19, 0.19)):
                row = rows.loc[model, cap, tokens]
                y = model_index + offset
                left = 0
                for column, (label, color) in zip(share_columns, phase_style):
                    share = row[column]
                    ax.barh(y, share, left=left, height=0.28, color=color,
                            label=label if model_index == 0 and (cap, tokens) == WORKLOADS[0] else None)
                    left += share
                print(f"E5 phases {hardware}, {model}, {workload_label(cap, tokens)}: "
                      f"{row[share_columns[0]]:.1f}% image + prefill, "
                      f"{row[share_columns[1]]:.1f}% decode + postprocess "
                      f"({row['n_requests']} requests, {row['n_images']} images)")
        ax.axvline(50, color="#555555", alpha=0.55, linestyle="--", linewidth=0.85, zorder=3)
        ax.set_title(hardware, fontsize=15)
        ax.set_xticks([0, 50, 100])
        ax.tick_params(axis="x", labelsize=13)
        ax.tick_params(axis="y", left=ax is axes[0], labelleft=ax is axes[0])
    axes[0].set_yticks(range(len(MODELS)), MODELS, fontsize=14)
    axes[0].set_ylim(len(MODELS) - 0.55, -0.55)
    axes[0].set_xlim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=14)
    fig.supxlabel("Request energy share (%)", y=0.105, fontsize=15)
    fig.text(0.5, 0.035, "Upper bar 384 px / 16 tokens, lower bar 768 px / 64 tokens",
             ha="center", va="bottom", fontsize=12)
    export(fig, data, output, "phase_energy_distribution")


def energy_scaling(valid, output):
    subset = valid[valid["model"].isin((QWEN, SMOL))]
    keys = ["hardware", "model", "precision", "image_id", "round"]
    short, long = WORKLOADS
    pairs = matched(subset[subset["cap_px"].eq(long[0]) & subset["target_tokens"].eq(long[1])],
                    subset[subset["cap_px"].eq(short[0]) & subset["target_tokens"].eq(short[1])],
                    keys, ["energy_j", "boundary", "source_profile"], ("large", "small"),
                    "E5 workload scaling")
    pairs["energy_ratio"] = pairs["energy_j_large"] / pairs["energy_j_small"]
    pairs["cap_px_large"], pairs["target_tokens_large"] = long
    pairs["cap_px_small"], pairs["target_tokens_small"] = short
    image_keys = keys[:-1]
    pairs["image_median_ratio"] = pairs.groupby(image_keys)["energy_ratio"].transform("median")

    fig, ax = plt.subplots(figsize=(3.5, 2.85), layout="constrained")
    ax.axvline(1, color="#888888", lw=0.8, ls="--")
    positions = [(hardware, model) for hardware in HARDWARE for model in (QWEN, SMOL)]
    for y, (hardware, model) in enumerate(positions):
        rows = pairs[pairs["hardware"].eq(hardware) & pairs["model"].eq(model)]
        raw = rows["energy_ratio"]
        color = MODEL_COLORS[model]
        ax.hlines(y, raw.min(), raw.max(), color=color, lw=1.6, alpha=0.6)
        medians = rows.groupby("image_id")["image_median_ratio"].first()
        for image, ratio in medians.items():
            ax.scatter(ratio, y + (IMAGES.index(image) - 1) * 0.17, color=color,
                       marker=IMAGE_MARKERS[image], s=22, zorder=3)
        print(f"E5 scaling {hardware}, {model}: {medians.min():.2f}–{medians.max():.2f}× "
              f"(image medians); {raw.min():.2f}–{raw.max():.2f}× ({len(rows)} matched requests)")
    labels = [f"{hardware}\n{model}" if model == QWEN else model for hardware, model in positions]
    ax.set_yticks(range(len(positions)), labels)
    ax.set_ylim(len(positions) - 0.55, -0.55)
    ax.set_xlabel("Request energy ratio\n(768 px / 64 tokens vs. 384 px / 16 tokens)")
    handles = [Line2D([], [], color="#444444", marker=marker, linestyle="none", markersize=4,
                      label=f"Image {short_image(image)}")
               for image, marker in IMAGE_MARKERS.items()]
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    export(fig, pairs, output, "energy_scaling")


def latency_energy_ranking(valid, output):
    cpu = valid[valid["hardware"].eq(JETSON_CPU)]
    keys = [key for key in CONDITION if key != "model"]
    pairs = matched(cpu[cpu["model"].eq(QWEN)], cpu[cpu["model"].eq(SMOL)],
                    keys + ["round"], ["latency_s", "energy_j", "source_profile", "boundary"],
                    ("qwen", "smol"), "E5 latency and energy ranking")
    metrics = ["latency_s_qwen", "latency_s_smol", "energy_j_qwen", "energy_j_smol"]
    metadata = ["source_profile_qwen", "source_profile_smol", "boundary_qwen", "boundary_smol"]
    grouped = pairs.groupby(keys, sort=True)
    data = (grouped[metrics].median().join(grouped[metadata].first())
            .join(grouped.size().rename("n_pairs")).reset_index())
    data["qwen_over_smol_latency"] = data["latency_s_qwen"] / data["latency_s_smol"]
    data["qwen_over_smol_energy"] = data["energy_j_qwen"] / data["energy_j_smol"]
    data["numerator_model"], data["denominator_model"] = QWEN, SMOL

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.85), sharex=True, sharey=True, layout="constrained")
    x = np.arange(len(IMAGES))
    for ax, (cap, tokens) in zip(axes, WORKLOADS):
        rows = data[data["cap_px"].eq(cap) & data["target_tokens"].eq(tokens)].set_index("image_id")
        rows = rows.loc[list(IMAGES)]
        for column, color, marker, offset, label in (
            ("qwen_over_smol_latency", "#3274A1", "o", -0.10, "Latency"),
            ("qwen_over_smol_energy", "#BC6052", "s", 0.10, "Energy"),
        ):
            ax.scatter(x + offset, rows[column], color=color, marker=marker, s=22, label=label)
        ax.axhline(1, color="#888888", lw=0.8, ls="--")
        ax.set_title(workload_label(cap, tokens), loc="left")
        for image, row in rows.iterrows():
            print(f"E5 ranking Jetson CPU {workload_label(cap, tokens)}, image {short_image(image)}: "
                  f"Qwen/Smol latency {row['qwen_over_smol_latency']:.3f}, "
                  f"energy {row['qwen_over_smol_energy']:.3f}")
    axes[-1].set_xticks(x, [short_image(image) for image in IMAGES])
    axes[-1].set_xlim(-0.45, len(IMAGES) - 0.55)
    axes[-1].set_xlabel("COCO image")
    fig.supylabel("Qwen / Smol median ratio")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    export(fig, data, output, "latency_energy_ranking")


def main():
    output = output_directory(__doc__)
    set_style()
    e5 = load_archived_requests("E5")
    valid = e5[e5["energy_valid"]].copy()
    print(f"E5 INT4: {len(valid)}/{len(e5)} valid request energies; "
          f"{valid['phase_valid'].sum()}/{len(valid)} valid requests support both phases")
    for row in e5[~e5["energy_valid"]].itertuples(index=False):
        print(f"E5: excluded energy {row.run_id}/{row.image_id}, round {row.round}: {row.energy_reason}")
    for row in valid[~valid["phase_valid"]].itertuples(index=False):
        print(f"E5: excluded phase breakdown {row.run_id}/{row.image_id}, round {row.round}: {row.phase_reason}")
    cuda_energy_reduction(output)
    phase_energy_distribution(valid, output)
    energy_scaling(valid, output)
    latency_energy_ranking(valid, output)


if __name__ == "__main__":
    main()
