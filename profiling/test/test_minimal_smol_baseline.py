"""CPU-only checks of minimal-path boundaries; not MPS performance evidence."""

import gc
import json
import tempfile
import unittest
import weakref
from pathlib import Path
import sys

PROFILING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROFILING_ROOT))
from unittest.mock import patch

import torch
from PIL import Image

from mac_ex import minimal_smol_baseline as baseline


class MinimalBaselineTests(unittest.TestCase):
    def test_same_full_workload_and_no_probes_between_requests(self):
        events, calls, tensor_refs = [], [], []

        class Batch(dict):
            def to(self, device):
                events.append("transfer")
                self.device_requested = device
                return self

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                events.append("processor")
                calls.append((messages[0]["content"][1]["text"], kwargs))
                values = Batch(input_ids=torch.tensor([[10, 11]]), attention_mask=torch.tensor([[1, 1]]),
                               pixel_values=torch.zeros(1, 3, 2, 2))
                tensor_refs.append(weakref.ref(values["input_ids"]))
                return values

            def decode(self, tokens, **kwargs):
                events.append("decode")
                return "A fixed CPU test fixture."

        class Model:
            def generate(self, **kwargs):
                events.append("generate")
                self_checks.append((torch.is_inference_mode_enabled(), kwargs["max_new_tokens"],
                                    kwargs["do_sample"], kwargs["pixel_values"].dtype))
                result = torch.tensor([[10, 11, 42, 43, 44]])
                tensor_refs.append(weakref.ref(result))
                return result

        self_checks = []
        processor, model = Processor(), Model()
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "000000000802.jpg"
            Image.new("RGB", (600, 400)).save(image)
            plan = {"image": str(image), "workload": {"prompt": "Fixed prompt"},
                    "generation_overrides": {"max_new_tokens": 64, "do_sample": False},
                    "reference_inputs": {}, "reference_output_ids": [42, 43, 44]}
            real_metadata = baseline.input_metadata
            def metadata(inputs):
                events.append("metadata")
                return real_metadata(inputs)
            def clock():
                events.append("clock")
                return float(len(events))
            with patch.object(baseline, "input_metadata", side_effect=metadata), patch.object(baseline.time, "perf_counter", side_effect=clock), patch.object(baseline, "snapshot", side_effect=AssertionError("Unexpected OS probe")), patch("threading.Thread", side_effect=AssertionError("Unexpected thread")):
                record = {}
                baseline.collect_requests(lambda n: baseline.run_request(model, processor, plan, n, lambda: events.append("sync")), record)
            all_rows = [record["warmup"], *record["requests"]]
            self.assertEqual(len(all_rows), 4)
            self.assertEqual([r["measured"] for r in all_rows], [False, True, True, True])
            self.assertTrue(all(r["image_size"] == [384, 256] and r["output_tokens"] == 3 for r in all_rows))
            self.assertTrue(all(r["processor_instance_id"] == id(processor) for r in all_rows))
            self.assertTrue(all(call == calls[0] for call in calls))
            self.assertEqual(self_checks, [(True, 64, False, torch.float16)] * 4)
            self.assertEqual(events, ["sync", "clock", "processor", "transfer", "sync", "generate", "decode", "sync", "clock", "metadata"] * 4)
            json.dumps(record)
            gc.collect()
            self.assertTrue(all(ref() is None for ref in tensor_refs))

    def test_formal_id_agreement_is_separate_from_warmup_agreement(self):
        with tempfile.TemporaryDirectory() as folder:
            def item(index):
                return {"phase": "warmup" if index == 0 else f"formal_{index}", "total_s": 5+index,
                        "generated_token_ids": [9] if index == 0 else [10], "inputs": {}, "output_tokens": 1,
                        "same_output_ids_as_reference_off": True, "image_id": "802", "image_size": [384, 256],
                        "processor_instance_id": 1, "model_instance_id": 2, "prompt_sha256": "fixture",
                        "generation_overrides": {"max_new_tokens": 64, "do_sample": False}}
            record = {"warmup": item(0), "requests": [item(n) for n in range(1, 4)]}
            with patch("analysis.analyze_model_comparison.render_table"):
                baseline.render_results(record, Path(folder))
            summary = json.loads((Path(folder) / "results.json").read_text())["summary"]
            self.assertTrue(summary["all_formal_ids_equal"])
            self.assertFalse(summary["all_formal_ids_match_warmup"])

    def test_no_mps_produces_no_measurement_or_weight_load(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "preflight"
            with patch("sys.argv", ["minimal_smol_baseline.py", "--output-dir", str(output), "--execute"]), patch.object(baseline, "make_plan", return_value={"fixture": True}), patch.object(torch.backends.mps, "is_available", return_value=False), patch.object(baseline, "run_request") as request:
                baseline.main()
            request.assert_not_called()
            self.assertFalse((output / "results.json").exists())
            self.assertFalse(json.loads((output / "execution_status.json").read_text())["executed"])

    def test_rejects_any_forward_timing_hook(self):
        model = torch.nn.Linear(2, 2)
        handle = model.register_forward_hook(lambda *args: None)
        with self.assertRaises(RuntimeError):
            baseline.require_no_hooks(model)
        handle.remove()
        self.assertEqual(baseline.require_no_hooks(model)["stage_timer_hook_count"], 0)


if __name__ == "__main__":
    unittest.main()
