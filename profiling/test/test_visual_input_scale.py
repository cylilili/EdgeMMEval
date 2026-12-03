"""CPU checks for distinguishing effective, dense and language token scales."""

import unittest
from pathlib import Path
import sys

PROFILING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROFILING_ROOT))
from types import SimpleNamespace

import torch
from PIL import Image

from mac_ex import inspect_visual_input_scale as scale


class VisualInputScaleTests(unittest.TestCase):
    def test_smol_padding_views_are_removed_but_patch_mask_is_not_sequence_pruning(self):
        config = SimpleNamespace(vision_config=SimpleNamespace(patch_size=2), scale_factor=2)
        values = torch.zeros(1, 2, 3, 4, 4)
        values[:, 0] = 1
        mask = torch.zeros(1, 2, 4, 4, dtype=torch.int64)
        mask[:, 0, :2] = 1
        result = scale.smol_metrics({"pixel_values": values, "pixel_attention_mask": mask}, config)
        self.assertEqual(result["stored_view_slots"], 2)
        self.assertEqual(result["effective_views_by_exact_selection_rule"], 1)
        self.assertEqual(result["vision_dense_patch_count"], 4)
        self.assertEqual(result["vision_effective_patch_count"], 2)
        self.assertEqual(result["expected_llm_visual_feature_tokens"], 1)
        self.assertIsNone(result["actual_llm_forward_visual_token_count"])

    def test_qwen_merge_uses_grid_not_input_text_length(self):
        config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2, patch_size=16,
                                      temporal_patch_size=2, deepstack_visual_indexes=[5, 11, 17]))
        result = scale.qwen_metrics({"image_grid_thw": torch.tensor([[1, 4, 6]]),
                                    "pixel_values": torch.zeros(24, 1536)}, config)
        self.assertEqual(result["vision_dense_patch_count"], 24)
        self.assertEqual(result["expected_llm_visual_feature_tokens"], 6)
        self.assertEqual(result["resized_image_hw"], [[64, 96]])

    def test_smol_fixed_long_edge_and_tile_boundary(self):
        from transformers.models.smolvlm.image_processing_smolvlm import _resize_output_size_rescale_to_max_len
        import math
        short0, long0 = _resize_output_size_rescale_to_max_len(480, 640, max_len=1536)
        short1, long1 = _resize_output_size_rescale_to_max_len(481, 640, max_len=1536)
        self.assertEqual((short0, long0), (1152, 1536))
        self.assertEqual(math.ceil(short0/384)*math.ceil(long0/384)+1, 13)
        self.assertEqual(math.ceil(short1/384)*math.ceil(long1/384)+1, 17)
        self.assertEqual(_resize_output_size_rescale_to_max_len(240, 320, max_len=1536), (1152, 1536))

    def test_thumbnail_does_not_upscale_and_decorated_source_has_correct_file(self):
        image = Image.new("RGB", (640, 480))
        original = image.tobytes()
        image.thumbnail((768, 768), Image.Resampling.LANCZOS)
        self.assertEqual(image.size, (640, 480))
        self.assertEqual(image.tobytes(), original)
        image.thumbnail((384, 384), Image.Resampling.LANCZOS)
        self.assertEqual(image.size, (384, 288))
        from transformers.models.smolvlm.modeling_smolvlm import SmolVLMModel
        reference = scale.source_ref(SmolVLMModel.get_image_features)
        self.assertEqual(Path(reference["file"]).name, "modeling_smolvlm.py")
        line = Path(reference["file"]).read_text().splitlines()[reference["line"]-1]
        self.assertTrue(line.lstrip().startswith(("@", "def ")))


if __name__ == "__main__":
    unittest.main()
