"""CPU-only checks for scheduling, hook removal and diagnostic equivalence."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
import sys

PROFILING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROFILING_ROOT))
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mac_ex import compare_smol_hooks as study
from diagnostic_capture import digest, input_metadata
from pipeline_profile import ModuleTimer, audit_stage_hooks, build_parser, collect_image_paths, summarize_measurements


class HookComparisonTests(unittest.TestCase):
    def source(self, root):
        source = root / "source"
        (source / "runs").mkdir(parents=True)
        samples = []
        for image_id in study.IMAGE_IDS:
            path = root / f"{image_id}.jpg"
            path.write_bytes(image_id.encode())
            samples.append({"image_id": image_id, "path": str(path)})
        (source / "samples.json").write_text(json.dumps(samples))
        record = {"model": study.SMOL_MODEL_ID, "device": "mps", "dtype": "torch.float16",
                  "attention_backend": "eager", "max_image_side": 384, "task": "caption",
                  "max_new_tokens": 64, "warmup": True, "prompt": study.prompt_for_task("caption"),
                  "images": [{"image": s["path"], "memory": {"sampling_interval_ms": 10}} for s in samples],
                  "diagnostic": {"image_sha256": {s["image_id"]: digest(Path(s["path"]).read_bytes()) for s in samples}}}
        (source / "runs" / "A_fresh_on_r1.json").write_text(json.dumps(record))
        return source

    def test_fixed_abba_plan_and_reject_changed_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.source(root)
            plan = study.build_plan(source, root / "output", 30)
            self.assertEqual([p["hooks"] for p in plan["processes"]], ["on", "off", "off", "on"])
            self.assertEqual(plan["formal_request_count"], 12)
            for p in plan["processes"]:
                command = p["command"]
                self.assertEqual(command.count("--image"), 3)
                self.assertIn("--diagnostic-input-digests", command)
                self.assertEqual(command[command.index("--request-repeats") + 1], "1")
                self.assertNotIn("--no-warmup", command)
                self.assertNotIn("--min-new-tokens", command)
            Path(plan["samples"][0]["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "input file differs"):
                study.build_plan(source, root / "output", 30)

    def test_serial_waits_between_exactly_four_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = study.build_plan(self.source(root), root / "output", 30)
            output = root / "output"
            output.mkdir()
            events = []
            def launch(command, **kwargs):
                run_id = command[command.index("--run-id") + 1]
                events.append("start " + run_id)
                def wait():
                    events.append("exit " + run_id)
                    Path(command[command.index("--output") + 1]).write_text("{}")
                    return 0
                return SimpleNamespace(pid=len(events), wait=wait)
            with patch.object(study.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout='{"mps_available": true}', stderr="")), patch.object(study.subprocess, "Popen", side_effect=launch), patch.object(study.time, "sleep", side_effect=lambda n: events.append(f"wait {n}")):
                study.execute(plan, output)
            self.assertEqual(events, ["start P1_on", "exit P1_on", "wait 30", "start P2_off", "exit P2_off", "wait 30", "start P3_off", "exit P3_off", "wait 30", "start P4_on", "exit P4_on"])
            with self.assertRaisesRegex(ValueError, "Refusing to rerun"):
                study.execute(plan, output)

    def test_mps_unavailable_starts_no_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            with patch.object(study.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout='{"mps_available": false}', stderr="")), patch.object(study.subprocess, "Popen") as child:
                study.execute({}, output)
            child.assert_not_called()
            self.assertFalse(json.loads((output / "execution_status.json").read_text())["executed"])

    def test_actual_hooks_detected_and_removed_without_module_sync(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        syncs = []
        timer = ModuleTimer(lambda: syncs.append(True))
        handles = [model[0].register_forward_pre_hook(timer.before_forward), model[0].register_forward_hook(timer.after_forward)]
        self.assertEqual(audit_stage_hooks(model, True)["stage_timer_hook_count"], 2)
        with self.assertRaises(RuntimeError):
            audit_stage_hooks(model, False)
        model(torch.ones(1, 2))
        self.assertEqual(len(syncs), 2)
        for h in handles:
            h.remove()
        syncs.clear()
        model(torch.ones(1, 2))
        self.assertEqual(syncs, [])
        audit = audit_stage_hooks(model, False)
        self.assertEqual(audit["stage_timer_hook_count"], 0)
        self.assertEqual(audit["modules_with_forward_hooks"], [])

    def test_digests_detect_same_shape_changed_pixels_and_bfloat16(self):
        cpu = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.int64),
               "pixel_values": torch.zeros(1, 3, 2, 2, dtype=torch.bfloat16)}
        first = input_metadata(cpu, cpu)
        other = copy.deepcopy(cpu)
        other["pixel_values"][0, 0, 0, 0] = 1
        second = input_metadata(other, other)
        self.assertEqual(first["tensor_metadata"], second["tensor_metadata"])
        self.assertNotEqual(first["processor_cpu_tensor_digests"], second["processor_cpu_tensor_digests"])
        self.assertEqual(first, input_metadata(cpu, cpu))

    def test_input_digests_require_recording_and_off_stages_stay_null(self):
        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jpg") as image:
            args = parser.parse_args(["--image", image.name, "--diagnostic-input-digests"])
            with self.assertRaises(SystemExit):
                collect_image_paths(args, parser)
        summary = summarize_measurements([{"latency_seconds": 5, "stages_seconds": None, "memory": {}}])
        self.assertNotIn("stages", summary)

    def test_report_pairs_images_retains_off_null_and_detects_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "output"
            plan = study.build_plan(self.source(root), output, 30)
            (output / "runs").mkdir(parents=True)
            for entry in plan["processes"]:
                n = entry["process_order"]
                on = entry["hooks"] == "on"
                audit = {"stage_timer_hook_count": 10 if on else 0,
                         "global_forward_pre_hooks": 0, "global_forward_hooks": 0,
                         "modules_with_forward_hooks": [{"pre": 5, "post": 5}] if on else [],
                         "diagnostic_per_token_instrumentation": False}
                life = {k: f"2026-01-01T12:{n:02d}:{second:02d}+00:00" for second, k in enumerate(
                    ["model_loading_start_utc", "model_loading_end_utc", "warmup_start_utc", "warmup_end_utc", "measurements_start_utc", "measurements_end_utc"])}
                diag = {k: "fixture" for k in study.CONTROL_KEYS}
                diag.update(run_id=entry["run_id"], process_id=n, all_module_hook_audit=audit,
                            lifecycle=life, warmup={"measured": False, "diagnostic": {"image_id": study.IMAGE_IDS[0]}})
                images = []
                for j, image_id in enumerate(study.IMAGE_IDS):
                    x = {"image_id": image_id, "process_id": n,
                         "timed_start_utc": f"2026-01-01T12:{n:02d}:{10+j:02d}+00:00",
                         "timed_end_utc": f"2026-01-01T12:{n:02d}:{20+j:02d}+00:00",
                         "inputs": {"processor_cpu_tensor_digests": {"pixel_values": {"sha256": "fixture"}}},
                         "generated_token_ids": [1, 2] if n != 4 or j != 0 else [1, 3],
                         "before_request": {}, "after_request": {}, "system_swap_delta_bytes": None,
                         "inference_mode_enabled": True, "output_requires_grad": False}
                    images.append({"image": image_id + ".jpg", "diagnostic": x,
                                   "latency_seconds": 10+n+j, "generated_tokens_including_special_tokens": 2,
                                   "stages_seconds": {} if on else None, "stage_diagnostics": {} if on else None,
                                   "memory": {"sampling_interval_ms": 10}})
                Path(entry["output"]).write_text(json.dumps({**plan["workload"], "stage_profiling": entry["hooks"], "diagnostic": diag,
                                                           "images": images, "environment": {}}))
            with patch.object(study, "render_table"):
                study.summarize(plan, output)
            report = json.loads((output / "comparisons.json").read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(len(report["requests"]), 12)
            self.assertEqual(report["same_image_contrasts"][0]["chronological_total_s"], [11, 12, 13, 14])
            self.assertEqual(report["same_image_contrasts"][0]["on1_minus_off1_s"], -1)
            self.assertEqual(report["same_image_contrasts"][0]["on2_minus_off2_s"], 1)
            self.assertFalse(report["requests"][9]["same_output_ids"])
            self.assertTrue(all(r["stages_seconds"] is None for r in report["requests"] if r["hooks"] == "off"))
            self.assertTrue(all(c["hook_audit_pass"] for c in report["controls"]))


if __name__ == "__main__":
    unittest.main()
