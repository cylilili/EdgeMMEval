"""CPU-only validation of diagnostic bookkeeping; does not validate MPS timings."""

import argparse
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

from mac_ex import diagnose_smol_generation as study
from diagnostic_capture import input_metadata, snapshot
from pipeline_profile import build_parser


class DiagnosticTests(unittest.TestCase):
    def test_default_benchmark_behavior_is_opt_in(self):
        args = build_parser().parse_args([])
        self.assertFalse(args.diagnostic_recording)
        self.assertEqual(args.request_repeats, 1)
        self.assertEqual(args.stage_profiling, "on")

    def test_input_metadata_and_padding_length(self):
        inputs = {"input_ids": torch.tensor([[1, 2, 0]]),
                  "attention_mask": torch.tensor([[1, 1, 0]]),
                  "pixel_values": torch.zeros(1, 2, 3, 4, 4)}
        record = input_metadata(inputs)
        self.assertEqual(record["effective_input_lengths"], [2])
        self.assertEqual(record["tensor_metadata"]["pixel_values"]["shape"], [1, 2, 3, 4, 4])
        self.assertFalse(record["caller_passed_kv_cache"])
        self.assertEqual(record, input_metadata(inputs))
        json.dumps(record)

    def test_failed_system_probes_are_explicit(self):
        with patch("diagnostic_capture.probe", return_value={"unavailable": "test denial"}):
            record = snapshot(torch, "cpu", "test")
        self.assertIsNone(record["swap_used_bytes"])
        self.assertFalse(record["inside_request_timing"])

    def test_no_mps_means_no_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(study.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout='{"mps_available": false}', stderr="")), patch.object(study.subprocess, "Popen") as launch:
                study.execute_study(argparse.Namespace(), Path(folder), [])
                launch.assert_not_called()
            self.assertFalse(json.loads((Path(folder) / "execution_status.json").read_text())["executed"])

    def test_launch_plan_preserves_natural_stopping(self):
        commands = []

        def child(command, **kwargs):
            commands.append(command)
            return SimpleNamespace(pid=1000 + len(commands), wait=lambda: 0)

        with tempfile.TemporaryDirectory() as folder:
            args = argparse.Namespace(rounds=3, hooks="on", idle_seconds=0)
            samples = [{"path": f"/test/image_{n}.jpg"} for n in range(3)]
            with patch.object(study.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout='{"mps_available": true}', stderr="")), patch.object(study.subprocess, "Popen", side_effect=child):
                study.execute_study(args, Path(folder), samples)
            self.assertEqual(len(commands), 4)
            self.assertEqual([c[c.index("--request-repeats") + 1] for c in commands], ["1", "1", "1", "3"])
            for command in commands:
                self.assertEqual(command.count("--image"), 3)
                self.assertEqual(command[command.index("--max-new-tokens") + 1], "64")
                self.assertNotIn("--min-new-tokens", command)
                self.assertNotIn("--no-warmup", command)

    def test_request_report_uses_timestamps_not_filename_order(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "runs").mkdir()
            for round_index, day in [(1, 3), (2, 2)]:
                run_id = f"A_fresh_on_r{round_index}"
                diagnostic = {"run_id": run_id, "process_id": 100 + round_index,
                              "execution_index": 1, "repeat_index": 1, "image_id": "fixture_image",
                              "generated_token_ids": [round_index], "inputs": {"fixture": True},
                              "timed_start_utc": f"2026-01-0{day}T12:00:00+00:00",
                              "before_request": {}, "after_request": {}, "system_swap_delta_bytes": None}
                item = {"diagnostic": diagnostic, "latency_seconds": 5,
                        "stages_seconds": {key: 1 for key in study.STAGES},
                        "generated_tokens_including_special_tokens": 1}
                (output / "runs" / f"{run_id}.json").write_text(json.dumps({"images": [item], "diagnostic": {"run_id": run_id}, "environment": {}}))
            with patch.object(study, "render_table"), patch("matplotlib.figure.Figure.savefig"):
                study.summarize_new(output)
            observations = json.loads((output / "new_observations.json").read_text())
            self.assertEqual(observations[0]["run_id"], "A_fresh_on_r2")
            self.assertTrue(observations[0]["same_output_ids"])
            self.assertFalse(observations[1]["same_output_ids"])


if __name__ == "__main__":
    unittest.main()
