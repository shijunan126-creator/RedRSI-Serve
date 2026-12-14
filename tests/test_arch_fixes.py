import json
import os
import pathlib
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

from redrsi_serve.board import (
    PatchRequest,
    SharedOptimizationBoard,
    is_infra_or_mechanism_reject,
    is_repairable_startup_or_compile_failure,
)
from redrsi_serve.engine import ResidentSGLangEngine
from redrsi_serve.investigator import TaskNotesManager
from redrsi_serve.orchestration.scheduler import _normalize_ascend_coupled_configs
from redrsi_serve.runtime.lifecycle import _has_active_compile_descendant, _has_heavy_compile_config
from redrsi_serve.orchestration.workflow_helpers import (
    compute_workload_vs_launch_diagnostics,
    summarize_board_breakers_and_ortho,
)


class ArchFixesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_infra_reject_does_not_poison_board_or_falsifications(self):
        run_dir = self.root / "run"
        run_dir.mkdir()
        board = SharedOptimizationBoard(
            run_dir=run_dir,
            model_name="Qwen4-35B-A3B",
            gpu_name="Ascend910",
            tp_size=2,
        )
        req = PatchRequest(
            req_id="r1",
            agent_id="agent_spec_graph",
            role="spec_graph",
            target_scope="launch::compilation_config",
            hypothesis="Add 10,12 to decode capture sizes",
            launch_updates={"compilation_config": {"decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 10, 16]}},
        )
        for reason in (
            "Hot code swap failed: NPUCachingAllocator use_count > 0",
            "Engine startup stalled (0 bytes log output for 240s)",
            "Engine startup cancelled",
        ):
            self.assertTrue(is_infra_or_mechanism_reject(reason))
            rec = board.record_attempt(req, accepted=False, apply_mode="structural_reload", reject_reason=reason)
            self.assertFalse(rec.accepted)
            self.assertEqual(board.consecutive_gpu_no_gain, 0)
            self.assertNotIn(rec.fingerprint, board._seen_fingerprints)

        notes = TaskNotesManager(run_dir)
        notes.record_round_outcome(
            round_num=44,
            outcome_class="INFRA_RETRYABLE",
            hypothesis="Add 10,12 to decode capture sizes",
            result_summary="[infra_retryable] Engine startup cancelled",
        )
        self.assertEqual(notes.to_dict()["falsified_hypotheses"], [])

        summary = summarize_board_breakers_and_ortho("spec_graph", board.snapshot_for_agent("spec_graph"), self.root)
        self.assertEqual(summary["failed_attempt_counts_by_key"], {})

    def test_normalize_ascend_coupled_configs_super_kernel(self):
        req_str = PatchRequest(
            req_id="r43_str",
            agent_id="agent_global",
            role="global_coordinator",
            target_scope="launch::additional_config",
            hypothesis="Enable super kernel",
            launch_updates={"additional_config": json.dumps({"ascend_compilation_config": {"enable_super_kernel": True}})},
        )
        _normalize_ascend_coupled_configs(req_str)
        parsed = json.loads(req_str.launch_updates["additional_config"])
        self.assertTrue(parsed["ascend_compilation_config"]["enable_static_kernel"])

        req_dict = PatchRequest(
            req_id="r43_dict",
            agent_id="agent_global",
            role="global_coordinator",
            target_scope="launch::additional_config",
            hypothesis="Enable super kernel",
            launch_updates={"additional_config": {"ascend_compilation_config": {"enable_super_kernel": True, "enable_static_kernel": False}}},
        )
        _normalize_ascend_coupled_configs(req_dict)
        self.assertTrue(req_dict.launch_updates["additional_config"]["ascend_compilation_config"]["enable_static_kernel"])

    def test_ascend_native_config_check_detects_padding_and_engram_offload(self):
        notes = compute_workload_vs_launch_diagnostics(
            concurrency=10,
            requests=10,
            input_tokens=131072,
            accepted_launch={
                "compilation_config": json.dumps({"decode_cudagraph_capture_request_sizes": [1, 2, 4, 8, 16, 32]}),
                "engram_config": json.dumps({"cpu_offload": True}),
                "additional_config": "{}",
            },
            gpu_count=2,
            vendor="ascend",
        )
        joined = "\n".join(notes)
        self.assertIn("concurrency=10 is MISSING from decode_cudagraph_capture_request_sizes", joined)
        self.assertIn("engram_config.cpu_offload=True", joined)

    def _make_mock_engine(self, speed_results):
        repo = self.root / "engine_repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
        (repo / "layer.py").write_text("x = 1\n")
        subprocess.run(["git", "add", "layer.py"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

        e = ResidentSGLangEngine.__new__(ResidentSGLangEngine)
        e.run_dir = self.root / "runtime"
        e.run_dir.mkdir(exist_ok=True)
        e.engine_dir = repo
        e.launch_cfg = {"chunked_prefill_size": 8192}
        e.env_overrides = {}
        e.prefill_overrides = {}
        e.decode_overrides = {}
        e.decode_host = ""
        e._hook_supported = True
        e._server_dirty = False
        e.best_probe_ms = 100.0
        e.slo_contract = {"max_error_rate": 0.0}
        e.proc = types.SimpleNamespace(poll=lambda: None)
        e.port = 30000
        e._run_golden_accuracy = lambda **kw: (True, "ok", [], b"")
        e._run_probe_once = lambda: {"latency_ms": 95.0, "output_tok_s": 100.0, "error_rate": 0.0}
        it = iter(speed_results)
        e._run_speed_once = lambda: dict(next(it))
        e.refresh_accepted_runtime_launch = lambda: None
        e.failure_diagnostics = lambda: {}
        e._send_hook_cmd = lambda cmd, **kw: (True, {})
        return e

    def test_confirm_runs_blocks_single_lucky_jitter_spike(self):
        e = self._make_mock_engine([
            {"latency_ms": 90.0, "output_tok_s": 111.0, "error_rate": 0.0},
            {"latency_ms": 112.0, "output_tok_s": 89.0, "error_rate": 0.0},
        ])
        req = PatchRequest(
            req_id="jitter",
            agent_id="a",
            role="schedule",
            target_scope="launch::chunked_prefill_size",
            hypothesis="test",
            launch_updates={"chunked_prefill_size": 16384},
        )
        with patch.dict(os.environ, {"REDRSI_CONFIRM_RUNS": "2"}), patch("redrsi_serve.engine._http_json", return_value={}):
            res = e.apply_verify_and_commit_or_revert(req, {}, 100.0, min_gain_pct=0.35)
        self.assertFalse(res["accepted"])
        self.assertEqual(res["eval_telemetry"]["confirm_latencies_ms"], [90.0, 112.0])

    def test_confirm_runs_accepts_consistent_median_gain(self):
        e = self._make_mock_engine([
            {"latency_ms": 90.0, "output_tok_s": 111.0, "error_rate": 0.0},
            {"latency_ms": 92.0, "output_tok_s": 108.0, "error_rate": 0.0},
        ])
        req = PatchRequest(
            req_id="consistent",
            agent_id="a",
            role="schedule",
            target_scope="launch::chunked_prefill_size",
            hypothesis="test",
            launch_updates={"chunked_prefill_size": 16384},
        )
        with patch.dict(os.environ, {"REDRSI_CONFIRM_RUNS": "2"}), patch("redrsi_serve.engine._http_json", return_value={}):
            res = e.apply_verify_and_commit_or_revert(req, {}, 100.0, min_gain_pct=0.35)
        self.assertTrue(res["accepted"])
        self.assertEqual(res["after_ms"], 91.0)
        self.assertEqual(res["eval_telemetry"]["confirm_latencies_ms"], [90.0, 92.0])



    def test_has_heavy_compile_config(self):
        self.assertFalse(_has_heavy_compile_config({"additional_config": {"ascend_compilation_config": {"enable_static_kernel": False}}}))
        self.assertTrue(_has_heavy_compile_config({"additional_config": json.dumps({"ascend_compilation_config": {"enable_static_kernel": True, "enable_super_kernel": True}})}))
        self.assertTrue(_has_heavy_compile_config({"compilation_config": {"cudagraph_mode": "FULL_AND_PIECEWISE"}}))


    def test_repairable_failure_and_compile_liveness(self):
        self.assertTrue(is_repairable_startup_or_compile_failure("Engine startup timed out after 540s"))
        self.assertTrue(is_repairable_startup_or_compile_failure("Engine exited during startup: ValidationError"))
        self.assertTrue(is_repairable_startup_or_compile_failure("any error", apply_mode="compile_reject"))
        self.assertFalse(is_repairable_startup_or_compile_failure("Insufficient full-bench speedup (-1.0%)"))
        self.assertFalse(_has_active_compile_descendant(999999999))

        run_dir = self.root / "repair_notes"
        run_dir.mkdir()
        notes = TaskNotesManager(run_dir)
        notes.record_round_outcome(
            round_num=11,
            outcome_class="REPAIR_NEEDED",
            hypothesis="enable_static_kernel + enable_super_kernel",
            result_summary="[repair_needed 1/2] op_compiler timed out",
        )
        self.assertEqual(notes.to_dict()["falsified_hypotheses"], [])

if __name__ == "__main__":
    unittest.main()
