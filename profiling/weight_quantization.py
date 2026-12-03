"""Load and verify INT4 language-model weights while retaining module hooks."""

LANGUAGE_MODULES = {
    "Qwen/Qwen3-VL-2B-Instruct": (
        "model.language_model", ["model.visual", "lm_head"]
    ),
    "HuggingFaceTB/SmolVLM2-2.2B-Instruct": (
        "model.text_model", ["model.vision_model", "model.connector", "lm_head"]
    ),
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct": (
        "model.text_model", ["model.vision_model", "model.connector", "lm_head"]
    ),
}


def int4_config(model_id):
    """Request conversion during loading, before registering timing hooks."""
    from transformers import QuantoConfig

    if model_id not in LANGUAGE_MODULES:
        raise ValueError(f"INT4 language-model quantization is unsupported for {model_id}")
    _, excluded = LANGUAGE_MODULES[model_id]
    return QuantoConfig(weights="int4", modules_to_not_convert=excluded)


def audit_int4(model, model_id):
    """Fail if conversion missed language layers or converted other modules."""
    import importlib.metadata
    import torch
    from optimum.quanto import QLinear, qint4

    prefix, excluded = LANGUAGE_MODULES[model_id]
    converted = []
    for name, module in model.named_modules():
        in_language_model = name.startswith(prefix + ".")
        if isinstance(module, QLinear):
            if not in_language_model:
                raise RuntimeError(f"INT4 conversion changed an excluded module: {name}")
            if module.weight_qtype != qint4 or not module.frozen:
                raise RuntimeError(f"INT4 weights were not frozen correctly: {name}")
            converted.append(name)
        elif in_language_model and isinstance(module, torch.nn.Linear):
            raise RuntimeError(f"Language-model linear layer was not quantized: {name}")
    if not converted:
        raise RuntimeError("INT4 conversion did not produce any quantized language layers")
    return {
        "backend": "optimum-quanto",
        "version": importlib.metadata.version("optimum-quanto"),
        "weights": "int4",
        "scope": "language_model_linear",
        "language_module": prefix,
        "excluded_modules": excluded,
        "quantized_linear_count": len(converted),
        "quantized_modules": converted,
    }
