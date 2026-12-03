"""Inspect local processors on the original ten caption images, without weights.

Original / 768 cap / 384 cap use the benchmark's PIL thumbnail and chat prompt.
All inspection is CPU-only; no generation or model forward is performed.
"""

import argparse
import copy
import gc
import inspect
import json
import os
from pathlib import Path
import sys

PROFILING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROFILING_ROOT))

# Never resolve a missing optional processor file over the network.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import transformers
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoConfig, AutoProcessor

from analysis.analyze_model_comparison import render_table
from diagnostic_capture import digest, utc_now
from pipeline_profile import prompt_for_task


ROOT = PROFILING_ROOT.parent
DEFAULT_EXPERIMENT = ROOT / "profiling/results/15_three_model_sweeps_20261031_153748"
FOLDERS = ("qwen_2b", "smol_2_2b", "smol_500m")
CAPS = (("Original", 0), ("768 cap", 768), ("384 cap", 384))
FOOTER = "EdgeMMEval | Installed Transformers 5.2.0 | CPU processor inspection only | No weights, forward or generation"


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n")


def tensor_digest(value):
    data = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return digest(memoryview(data))


def source_ref(target):
    # Decorators live in generic.py; line numbers must refer to the unwrapped implementation.
    target = inspect.unwrap(target)
    lines, start = inspect.getsourcelines(target)
    path = Path(inspect.getsourcefile(target)).resolve()
    return {"file": str(path), "function": target.__qualname__, "line": start,
            "end_line": start + len(lines) - 1, "file_sha256": digest(path.read_bytes())}


def collect_sources():
    from transformers.models.smolvlm import image_processing_smolvlm as si, modeling_smolvlm as sm, processing_smolvlm as sp
    from transformers.models.qwen2_vl import image_processing_qwen2_vl as qi, image_processing_qwen2_vl_fast as qf
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qm, processing_qwen3_vl as qp
    functions = [Image.Image.thumbnail, si._resize_output_size_rescale_to_max_len,
                 si.SmolVLMImageProcessor.__init__, si.SmolVLMImageProcessor.resize_for_vision_encoder,
                 si.SmolVLMImageProcessor.split_image, si.SmolVLMImageProcessor.pad,
                 si.SmolVLMImageProcessor.preprocess, sp.SmolVLMProcessor.__init__,
                 sp.SmolVLMProcessor.__call__, sm.SmolVLMModel.get_image_features,
                 sm.SmolVLMVisionEmbeddings.forward, sm.eager_attention_forward,
                 sm.SmolVLMConnector.pixel_shuffle, sm.SmolVLMModel.inputs_merger,
                 qi.smart_resize, qf.Qwen2VLImageProcessorFast.__init__, qf.Qwen2VLImageProcessorFast._preprocess,
                 qp.Qwen3VLProcessor.__call__, qm.Qwen3VLVisionPatchEmbed.forward,
                 qm.Qwen3VLVisionModel.forward, qm.Qwen3VLVisionAttention.forward,
                 qm.Qwen3VLVisionPatchMerger.forward, qm.Qwen3VLModel.get_image_features,
                 qm.Qwen3VLTextModel._deepstack_process, qm.Qwen3VLModel.forward]
    result = [source_ref(f) for f in functions]
    pipeline = PROFILING_ROOT / "pipeline_profile.py"
    for n, line in enumerate(pipeline.read_text().splitlines(), 1):
        if "picture.thumbnail(" in line or "inputs = processor.apply_chat_template(" in line:
            result.append({"file": str(pipeline), "function": "PipelineProfiler._initialize.run_one", "line": n,
                           "file_sha256": digest(pipeline.read_bytes())})
    return result


class ProcessorTrace:
    """Wrap only inspection-instance resize/split methods; preserve all arguments."""
    def __init__(self, processor):
        self.events = []
        for name in ("resize", "resize_for_vision_encoder", "split_image"):
            if not hasattr(processor, name):
                continue
            original = getattr(processor, name)
            def wrapper(*args, _name=name, _original=original, **kwargs):
                image = args[0] if args else kwargs["image"]
                event = {"method": _name, "input_shape": list(image.shape)}
                size = kwargs.get("size", args[1] if len(args) > 1 and _name == "resize" else None)
                if size is not None:
                    event["requested_size"] = {k: getattr(size, k, None) for k in ("height", "width", "shortest_edge", "longest_edge")} if not isinstance(size, dict) else size
                self.events.append(event)
                result = _original(*args, **kwargs)
                if _name == "split_image":
                    frames, rows, cols = result
                    event.update(rows=rows, cols=cols, views=len(frames), output_shapes=[list(f.shape) for f in frames])
                else:
                    event["output_shape"] = list(result.shape)
                return result
            setattr(processor, name, wrapper)


def constructor_defaults(processor):
    image_defaults = type(processor.image_processor)().to_dict()
    actual = processor.image_processor.to_dict()
    defaults = {"image_processor": image_defaults,
                "checkpoint_image_parameter_differences": {k: {"constructor": v, "actual": actual.get(k)}
                    for k, v in image_defaults.items() if actual.get(k) != v}}
    signature = inspect.signature(type(processor).__init__)
    if "image_seq_len" in signature.parameters:
        defaults["image_seq_len"] = {"constructor": signature.parameters["image_seq_len"].default,
                                     "actual": processor.image_seq_len}
    return defaults


def processor_identity(processor):
    tokenizer = processor.tokenizer
    if type(processor).__name__ == "SmolVLMProcessor":
        from transformers.models.smolvlm.processing_smolvlm import SmolVLMProcessorKwargs
        defaults = SmolVLMProcessorKwargs._defaults
    else:
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessorKwargs
        defaults = Qwen3VLProcessorKwargs._defaults
    template = processor.chat_template
    return {"tokenizer_class": type(tokenizer).__module__ + "." + type(tokenizer).__name__,
            "tokenizer_is_fast": tokenizer.is_fast, "padding_side": tokenizer.padding_side,
            "truncation_side": tokenizer.truncation_side, "model_max_length": tokenizer.model_max_length,
            "chat_template": template, "processing_kwargs_defaults": copy.deepcopy(defaults)}


def smol_metrics(inputs, config):
    """Reproduce only the installed image-selection and patch-mask arithmetic."""
    values = inputs["pixel_values"]
    mask = inputs["pixel_attention_mask"]
    batch, views, channels, height, width = values.shape
    assert batch == 1
    # The project casts pixels to FP16; the model removes exactly all-zero views.
    fp16 = values.to(dtype=torch.float16).reshape(batch * views, channels, height, width)
    keep = (fp16 == 0).sum((-1, -2, -3)) != channels * height * width
    all_zero_before_fallback = not bool(keep.any())
    keep[0] |= ~torch.any(keep)
    del fp16
    patch = config.vision_config.patch_size
    subgrid = mask.reshape(batch * views, height, width).unfold(1, patch, patch).unfold(2, patch, patch)
    patch_mask = subgrid.sum((-1, -2)) > 0
    per_view = []
    for n in range(views):
        m = mask[0, n]
        valid_rows = torch.where(m.any(-1))[0]
        valid_cols = torch.where(m.any(-2))[0]
        bbox = ([int(valid_cols[0]), int(valid_rows[0]), int(valid_cols[-1])+1, int(valid_rows[-1])+1]
                if valid_rows.numel() and valid_cols.numel() else None)
        per_view.append({"view_index": n, "retained_by_model_selection_rule": bool(keep[n]),
                         "size_hw": [height, width], "valid_pixel_count": int(m.sum()),
                         "padding_pixel_count": m.numel()-int(m.sum()), "valid_pixel_bbox_xyxy": bbox,
                         "patch_grid_hw": list(patch_mask[n].shape),
                         "effective_patch_count": int(patch_mask[n].sum()),
                         "masked_patch_count": patch_mask[n].numel()-int(patch_mask[n].sum())})
    retained = int(keep.sum())
    dense_per_view = (height // patch) * (width // patch)
    scale = config.scale_factor
    expected = retained * dense_per_view // scale**2
    # Exercise the actual pure reshape implementation, using one dummy feature channel.
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector
    shuffled = SmolVLMConnector.pixel_shuffle(None, torch.empty(1, dense_per_view, 1), scale)
    assert shuffled.shape[1] == dense_per_view // scale**2
    return {"stored_view_slots": views, "effective_views_by_exact_selection_rule": retained,
            "view_selection_verified_on_cpu_fp16": True, "all_zero_fallback_used": all_zero_before_fallback,
            "per_view": per_view, "patch_size": patch,
            "vision_dense_patch_count": retained*dense_per_view,
            "vision_effective_patch_count": int(patch_mask[keep].sum()),
            "vision_patch_sequence_per_view": dense_per_view,
            "connector_scale_factor": scale, "connector_tokens_per_view": int(shuffled.shape[1]),
            "expected_llm_visual_feature_tokens": expected,
            "formula": f"{retained} retained views * ({height}//{patch}) * ({width}//{patch}) / {scale}^2",
            "structural_attention_pairs_per_layer_without_heads": retained*dense_per_view**2,
            "actual_encoder_forward_shape": None, "actual_connector_forward_shape": None,
            "actual_llm_forward_visual_token_count": None,
            "verification_scope": "Processor tensors and exact selection/patch-mask arithmetic measured on CPU; actual pixel_shuffle reshape exercised with one dummy feature channel. Encoder, projection and LLM forwards were not run."}


def qwen_metrics(inputs, config):
    grid = inputs["image_grid_thw"]
    pixels = inputs["pixel_values"]
    counts = grid.prod(-1)
    n = int(counts.sum())
    assert pixels.shape[0] == n
    scale = config.vision_config.spatial_merge_size
    expected = int((counts // scale**2).sum())
    return {"image_grid_thw": grid.tolist(), "effective_image_views": len(grid),
            "patch_size": config.vision_config.patch_size,
            "temporal_patch_size": config.vision_config.temporal_patch_size,
            "resized_image_hw": [[int(h)*config.vision_config.patch_size, int(w)*config.vision_config.patch_size] for _, h, w in grid],
            "vision_dense_patch_count": n, "vision_effective_patch_count": n,
            "pixel_padding_mask": None, "padding_note": "Installed fast processor resizes to a valid grid and concatenates patch rows; no spatial padding mask or extra patch slots in this single-image request. Still-image temporal replication is folded into each patch's feature width, not extra sequence positions.",
            "expected_llm_visual_feature_tokens": expected,
            "formula": f"sum(prod(image_grid_thw) // {scale}^2)",
            "structural_attention_pairs_per_layer_without_heads": sum(int(t)*(int(h)*int(w))**2 for t, h, w in grid),
            "deepstack_feature_groups": len(config.vision_config.deepstack_visual_indexes),
            "deepstack_note": "Additional projected features are added at existing visual positions in early language layers; they do not multiply sequence length.",
            "actual_encoder_forward_shape": None, "actual_connector_forward_shape": None,
            "actual_llm_forward_visual_token_count": None,
            "verification_scope": "Grid/flattened processor rows measured on CPU; encoder/merger/LLM output lengths follow installed source and config. No model forward."}


def inspect_request(processor, config, image, prompt, trace):
    trace.events.clear()
    inputs = processor.apply_chat_template([{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt}]}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    visual = qwen_metrics(inputs, config) if config.model_type == "qwen3_vl" else smol_metrics(inputs, config)
    ids, mask = inputs["input_ids"], inputs["attention_mask"]
    placeholders = int(((ids == processor.image_token_id) & mask.bool()).sum())
    assert placeholders == visual["expected_llm_visual_feature_tokens"], "Processor placeholders disagree with source-derived connector length"
    tensors = {k: {"shape": list(v.shape), "dtype": str(v.dtype), "device": str(v.device), "sha256": tensor_digest(v)}
               for k, v in inputs.items() if torch.is_tensor(v)}
    effective = int(mask.sum())
    return {"processor_tensors": tensors, "processor_trace": copy.deepcopy(trace.events), "vision": visual,
            "llm_input": {"visual_placeholder_token_id": processor.image_token_id,
                          "visual_placeholder_tokens_observed": placeholders,
                          "effective_total_tokens_including_visual_placeholders": effective,
                          "padded_input_length": ids.shape[-1],
                          "effective_non_visual_tokens_including_template_and_tile_markers": effective-placeholders,
                          "plain_prompt_tokens_without_special_tokens": len(processor.tokenizer(prompt, add_special_tokens=False)["input_ids"]),
                          "input_ids": ids.tolist(), "attention_mask": mask.tolist(),
                          "connector_formula_matches_placeholders": True},
            "benchmark_pixel_dtype": "torch.float16 (explicit project cast; inferred from source, no MPS transfer in this inspection)"}


def inspect_model(folder, experiment, output):
    base = experiment / folder / "sweep"
    original_path = base / "resolution_cap_original.json"
    old = json.loads(original_path.read_text())
    small = json.loads((base / "resolution_cap_384.json").read_text())
    model_id = old["model"]
    assert old["environment"]["transformers"] == transformers.__version__, "Use the original installed Transformers version"
    assert old["task"] == small["task"] == "caption" and old["prompt"] == small["prompt"] == prompt_for_task("caption")
    assert [i["image"] for i in old["images"]] == [i["image"] for i in small["images"]]
    assert len(old["images"]) == 10
    snapshot = Path(snapshot_download(model_id, local_files_only=True)).resolve()
    config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
    actual_processor = processor.to_dict()
    defaults = constructor_defaults(processor)
    identity = processor_identity(processor)
    trace = ProcessorTrace(processor.image_processor)
    files = {name: {"file": str(snapshot/name), "sha256": digest((snapshot/name).read_bytes()),
                    "contents": json.loads((snapshot/name).read_text())}
             for name in ("config.json", "preprocessor_config.json", "processor_config.json") if (snapshot/name).exists()}
    recorded_revision = None
    if folder == "smol_2_2b":
        history = ROOT / "profiling/results/16_smol_generation_diagnostic_20261102_115536/runs/A_fresh_on_r1.json"
        if history.exists():
            recorded_revision = {"source": str(history), "revision": json.loads(history.read_text())["diagnostic"]["revision"]}
    metadata = {"model_id": model_id, "snapshot": str(snapshot), "resolved_revision": snapshot.name,
                "historically_recorded_revision": recorded_revision,
                "revision_limit": "Original sweep did not pin or save revision. This is the currently resolved local snapshot; only later Smol 2.2B diagnostics recorded a revision.",
                "installed_transformers_version": transformers.__version__, "historical_environment": old["environment"],
                "processor_class": type(processor).__module__ + "." + type(processor).__name__,
                "image_processor_class": type(processor.image_processor).__module__ + "." + type(processor.image_processor).__name__,
                "checkpoint_files": files, "actual_processor": actual_processor,
                "constructor_defaults": defaults,
                "processor_identity": identity,
                "resolved_model_config": config.to_dict(),
                "project_overrides": {"external_thumbnail_caps": [0,768,384], "task": "caption", "prompt": old["prompt"],
                                      "processor_call": {"tokenize": True, "add_generation_prompt": True, "return_dict": True, "return_tensors": "pt"},
                                      "image_processor_kwargs_overrides": {}, "batch_size": 1,
                                      "model_only": {"dtype": "float16", "attn_implementation": "eager"}},
                "processor_inspection_device": "cpu", "weights_loaded": False, "model_forward_executed": False,
                "cpu_threads_for_inspection_only": torch.get_num_threads()}
    rows = []
    for index, original in enumerate(old["images"], 1):
        path = Path(original["image"])
        image_id = path.stem
        source_sha = digest(path.read_bytes())
        cached = {}
        for label, cap in CAPS:
            with Image.open(path) as source:
                image = source.convert("RGB")
            original_size = list(image.size)
            if cap:
                image.thumbnail((cap, cap), Image.Resampling.LANCZOS)
            external_size = list(image.size)
            image_sha = digest(image.tobytes())
            key = (tuple(external_size), image_sha)
            if key in cached:
                result = copy.deepcopy(cached[key])
                provenance = "Reused same-image processor result: external dimensions and exact RGB bytes are identical (768 is a no-op here)."
            else:
                result = inspect_request(processor, config, image, old["prompt"], trace)
                cached[key] = copy.deepcopy(result)
                provenance = "Executed cached local processor on CPU; no weights or model forward."
            historical = original if cap == 0 else (small["images"][index-1] if cap == 384 else None)
            historical_source = str(original_path if cap == 0 else base / "resolution_cap_384.json") if historical else None
            if cap == 768 and folder == "qwen_2b":
                earlier = ROOT / "profiling/results/04_qwen3vl_repeat_2026-10-17/sweep/resolution_cap_768.json"
                if earlier.exists():
                    earlier_data = json.loads(earlier.read_text())
                    if earlier_data["model"] == model_id and earlier_data["prompt"] == old["prompt"]:
                        historical = next((i for i in earlier_data["images"] if Path(i["image"]).stem == image_id), None)
                        historical_source = str(earlier) if historical else None
            if historical:
                assert historical["image_size"] == external_size
                assert historical["input_tokens_including_visual_placeholders"] == result["llm_input"]["padded_input_length"]
            rows.append({"model_id": model_id, "image_id": image_id, "image_order": index,
                         "condition": label, "external_cap": cap, "original_size_wh": original_size,
                         "external_size_wh": external_size, "source_file_sha256": source_sha,
                         "external_rgb_sha256": image_sha, "provenance": provenance,
                         "historical_comparison_source": historical_source,
                         "historical_input_length_matches": True if historical else None,
                         **result})
        print(f"{folder}: inspected image {index}/10 ({image_id})", flush=True)
    data = {"metadata": metadata, "records": rows}
    save(output / f"{folder}_records.json", data)
    del processor, trace, config
    gc.collect()
    return data


def render_reports(models, sources, output):
    summary, configs = [], []
    for folder, data in models.items():
        meta, records = data["metadata"], data["records"]
        image_config = meta["actual_processor"]["image_processor"]
        selected = {k: image_config[k] for k in ("size", "max_image_size", "patch_size", "temporal_patch_size", "merge_size", "do_image_splitting", "do_pad", "resample") if k in image_config}
        if "image_seq_len" in meta["actual_processor"]:
            selected["image_seq_len"] = meta["actual_processor"]["image_seq_len"]
        configs.append([meta["model_id"], meta["resolved_revision"], meta["image_processor_class"].split(".")[-1],
                        json.dumps(selected), json.dumps({k: v for k, v in meta.get("constructor_defaults", {}).items() if k != "image_processor"})])
        sizes = {}
        for label, _ in CAPS:
            group = [r for r in records if r["condition"] == label]
            sizes[label] = (sorted({r["vision"]["vision_dense_patch_count"] for r in group}),
                            sorted({r["llm_input"]["visual_placeholder_tokens_observed"] for r in group}))
        summary.append([meta["model_id"], str(sizes["Original"][0]), str(sizes["384 cap"][0]),
                        str(sizes["Original"][1]), str(sizes["384 cap"][1]),
                        "Smart resize keeps image-dependent grids; 2 x 2 merger reduces tokens fourfold." if folder=="qwen_2b" else
                        "Fixed long-edge upscale, tile-grid alignment, local crops + global view; pixel shuffle reduces each view's sequence."])
        rows = []
        for r in records:
            vision, llm = r["vision"], r["llm_input"]
            view = vision.get("effective_views_by_exact_selection_rule", vision.get("effective_image_views"))
            layout = str(vision.get("image_grid_thw")) if "image_grid_thw" in vision else f"{view} x {vision['per_view'][0]['size_hw']}"
            rows.append([r["image_id"], r["condition"], str(r["external_size_wh"]), layout,
                         vision["vision_dense_patch_count"], vision["vision_effective_patch_count"],
                         llm["visual_placeholder_tokens_observed"], llm["effective_total_tokens_including_visual_placeholders"],
                         llm["effective_non_visual_tokens_including_template_and_tile_markers"]])
        render_table(output / f"{folder}_inputs.png", meta["model_id"] + " | Input Scale", [
            "Same ten caption images and prompt as the original sweep. Dimensions are [width, height]; Qwen grid is [time, height, width].",
            "Dense/effective columns count vision patches across retained views. Visual tokens count image placeholders verified against source-derived connector length.",
            "Nonvisual tokens include prompt, role/template tokens and tile markers. These are not plain-text token counts. Raw shapes, dtypes, masks and traces are in JSON.",
            "No model forward was executed; actual encoder/connector/LLM output shapes are unverified. 768 equals Original for these images."],
            ["Image ID", "Cap", "External W/H", "Views x H/W or grid", "Dense patches", "Effective patches", "Visual tokens", "Total valid tokens", "Nonvisual tokens"], rows,
            [1.4, .9, 1.1, 1.6, .9, .9, .8, .9, .9], footer=FOOTER)
    render_table(output / "model_comparison.png", "External Resize vs Internal Input Scale", [
        "All 10 original caption images inspected for every model. Original and 768 cap have identical RGB inputs in this cohort.",
        "Columns list all observed counts, not latency. Visual positions match installed-source connector formulas; real model forwards were not run.",
        "Equal input scale does not imply equal pixel content, answers or end-to-end latency. Different models have different widths/depths and cannot be ranked by patch count alone."],
        ["Exact checkpoint", "Original vision patches", "384 vision patches", "Original visual tokens", "384 visual tokens", "Processing rule"], summary,
        [2, 1.4, 1.3, 1.2, 1.1, 2.5], footer=FOOTER)
    render_table(output / "configuration.png", "Local Checkpoints and Actual Processor Parameters", [
        "Installed Transformers 5.2.0, matching the original sweep. Runtime processor/config data are saved in each model's JSON.",
        "Original sweep did not pin revisions. Snapshot IDs below resolve the current local cache; later Smol 2.2B diagnostics saved the same revision.",
        "No image-processor parameter is overridden by the benchmark. Checkpoint parameters override constructor defaults; model vision_config.size is not automatically the processor size."],
        ["Checkpoint", "Local snapshot revision", "Image processor", "Actual key parameters", "Constructor defaults vs checkpoint"], configs,
        [1.7, 1.8, 1.5, 2.5, 3], footer=FOOTER)
    render_table(output / "code_evidence.png", "Installed Source Evidence", [
        "All paths are local; full absolute paths, line spans and source file hashes are in source_evidence.json.",
        "Processor outputs/masks are observed; main compute sizes follow these implementations. No device timing or kernel FLOP measurement was performed."],
        ["File", "Function", "Line"], [[str(Path(s["file"]).relative_to(ROOT)) if Path(s["file"]).is_relative_to(ROOT) else s["file"], s["function"], s["line"]] for s in sources],
        [4, 3, .5], footer=FOOTER)


def validate_saved_records(models, output):
    """Audit saved tensors and historical lengths; do not recompute processors."""
    audit = []
    for folder, data in models.items():
        records = data["records"]
        assert len(records) == 30
        for start in range(0, len(records), 3):
            original, capped768, capped384 = records[start:start+3]
            equal768 = (original["external_size_wh"] == capped768["external_size_wh"]
                        and original["external_rgb_sha256"] == capped768["external_rgb_sha256"]
                        and original["processor_tensors"] == capped768["processor_tensors"])
            assert equal768
            historical768 = None
            earlier = ROOT / "profiling/results/04_qwen3vl_repeat_2026-10-17/sweep/resolution_cap_768.json"
            if folder == "qwen_2b" and earlier.exists():
                source = json.loads(earlier.read_text())
                match = next(i for i in source["images"] if Path(i["image"]).stem == original["image_id"])
                historical768 = {"source": str(earlier), "size_matches": match["image_size"] == capped768["external_size_wh"],
                                 "input_length_matches": match["input_tokens_including_visual_placeholders"] == capped768["llm_input"]["padded_input_length"]}
                assert historical768["size_matches"] and historical768["input_length_matches"]
            dense0 = original["vision"]["vision_dense_patch_count"]
            dense384 = capped384["vision"]["vision_dense_patch_count"]
            audit.append({"model_id": data["metadata"]["model_id"], "image_id": original["image_id"],
                          "original_768_exact_processor_input_equality": equal768,
                          "original_384_dense_vision_scale_equal": dense0 == dense384,
                          "original_384_effective_patches_equal": original["vision"]["vision_effective_patch_count"] == capped384["vision"]["vision_effective_patch_count"],
                          "original_384_visual_positions_equal": original["llm_input"]["visual_placeholder_tokens_observed"] == capped384["llm_input"]["visual_placeholder_tokens_observed"],
                          "original_384_pixel_values_hash_equal": original["processor_tensors"]["pixel_values"]["sha256"] == capped384["processor_tensors"]["pixel_values"]["sha256"],
                          "within_model_dense_patch_ratio_384_original": dense384/dense0,
                          "historical_768_comparison": historical768})
    save(output / "validation.json", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reports-only", action="store_true",
                        help="Render saved records and refresh source/default metadata without processing images")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.reports_only:
        sources = collect_sources()
        save(output / "source_evidence.json", sources)
        models = {}
        for folder in FOLDERS:
            path = output / f"{folder}_records.json"
            data = json.loads(path.read_text())
            if "constructor_defaults" not in data["metadata"] or "processor_identity" not in data["metadata"]:
                processor = AutoProcessor.from_pretrained(data["metadata"]["snapshot"], local_files_only=True)
                data["metadata"]["constructor_defaults"] = constructor_defaults(processor)
                data["metadata"]["processor_identity"] = processor_identity(processor)
                del processor
                save(path, data)
            models[folder] = data
        validate_saved_records(models, output)
        render_reports(models, sources, output)
        print(f"Rendered saved records without processor image calls: {output}")
        return
    if output.exists():
        parser.error("Choose a new output directory; previous evidence is never overwritten")
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    sources = collect_sources()
    save(output / "source_evidence.json", sources)
    models = {}
    for folder in FOLDERS:
        models[folder] = inspect_model(folder, args.experiment_dir.resolve(), output)
    validate_saved_records(models, output)
    render_reports(models, sources, output)
    save(output / "execution_status.json", {"complete": True, "time_utc": utc_now(), "models": 3,
        "images_per_model": 10, "conditions": [label for label, _ in CAPS], "records": 90,
        "processor_executions": sum(r["provenance"].startswith("Executed") for d in models.values() for r in d["records"]),
        "identical_768_inputs_reused": sum(r["condition"] == "768 cap" and r["provenance"].startswith("Reused") for d in models.values() for r in d["records"]),
        "model_weights_loaded": False, "model_forward_executed": False, "generation_executed": False,
        "latency_benchmark_executed": False})
    print(output)


if __name__ == "__main__":
    main()
