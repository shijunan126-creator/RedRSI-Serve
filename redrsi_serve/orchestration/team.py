"""Dynamic Concurrent Infra-RSI Specialist Team, Prompt Builder, and Fleet Lifecycle Manager."""

from __future__ import annotations

import json
import pathlib
import threading
import time
from typing import Any, Dict, List, Optional

from redrsi_serve.board import (
    FROZEN_CORE_PATTERNS,
    HOT_RESIDENT_KEY_NAMES,
    ROLE_WRITE_ACLS,
    SharedOptimizationBoard,
    allowed_launch_keys_for_role,
)
from redrsi_serve.nested_workflow import ParallelNestedWorkflowRunner, ThreadSafeTaskNotes
from redrsi_serve.orchestration.llm_client import OpenAICompatibleLLMClient
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler
from redrsi_serve.skills_kb import RoleSkillsAndKnowledgeBase


# ---------------------------------------------------------------------------
# Full-Coverage Dynamic Infra-RSI Agent Team (8 Domain Specialists + 1 Global Meta-Coordinator)
# ---------------------------------------------------------------------------

AGENT_TEAM_SPECS: List[Dict[str, Any]] = [
    {
        "agent_id": "agent_schedule",
        "role": "schedule",
        "mission": (
            "Optimize continuous batching, prefill chunking/token budgets (`chunked_prefill_size`, `max_prefill_tokens`), "
            "`max_running_requests`, RadixCache/KV & Mamba/linear-attention state pool allocation, and stage-specific "
            "`prefill_launch_updates` / `decode_launch_updates` (in 1P1D mode) based strictly on `stage_waterfall`, "
            "`hotspots`, and `profiler_verified_python_hotpaths`."
        ),
    },
    {
        "agent_id": "agent_pd_transport",
        "role": "pd_kv_transport",
        "mission": (
            "Optimize disaggregated Prefill-Decode KV transfer (`disaggregation/*`, Mooncake/RDMA/IPC queues, transfer "
            "overlap) and host request/template/multi-tokenizer IO pipelining verified in `profiler_verified_python_hotpaths`."
        ),
    },
    {
        "agent_id": "agent_spec_graph",
        "role": "spec_graph",
        "mission": (
            "Optimize lossless speculative decoding (`speculative/*`, draft-verify execution supported in `valid_launch_flags_schema`) "
            "and static graph capture/padding/piecewise compilation (`cuda_graph_runner*`, `aclgraph*`, `model_runner_components/*`) "
            "verified in `hotspots` and `profiler_verified_python_hotpaths`."
        ),
    },
    {
        "agent_id": "agent_comm_compile",
        "role": "comm_compile",
        "mission": (
            "Minimize cross-GPU/cross-node collective latency (`hotspots` AllReduce/AllGather/AllToAll share) across "
            "`distributed/**` and `layers/communication/**` (including symmetric multicast buffers, custom allreduce, "
            "fused residual-allreduce, EP/DP collective overlap, and C++/CUDA collective extensions)."
        ),
    },
    {
        "agent_id": "agent_model_layer",
        "role": "model_layer",
        "mission": (
            "Optimize Profiler-verified active model forward execution (`models/*`), `forward_batch_info`, `model_runner`, "
            "cross-layer metadata/residual reuse, operator backend selection, and `logits_processor` / `sampler` paths."
        ),
    },
    {
        "agent_id": "agent_kernel_attn",
        "role": "kernel_attn",
        "mission": (
            "Optimize ONLY Profiler-verified live Attention, MLA, Sparse DSA indexer, Linear/Recurrent KDA-Mamba (`fla/*`), "
            "cross-layer `attn_res`, and RoPE kernels visible in `hotspots` and `profiler_verified_python_hotpaths` "
            "(via Triton tuning or CPU-precompiled C++/CUDA extensions)."
        ),
    },
    {
        "agent_id": "agent_kernel_moe",
        "role": "kernel_moe",
        "mission": (
            "Optimize ONLY Profiler-verified live MoE router (`topk`), `route_quant_handoff`, expert permutation, "
            "grouped GEMM, and active quantized linear/MoE kernels (`layers/moe/**`, `kernels/ops/moe/**`, `kernels/ops/gemm/**`, "
            "`layers/linear*`) matching `model_arch_summary.quant_method` and `hotspots`."
        ),
    },
    {
        "agent_id": "agent_kernel_norm",
        "role": "kernel_norm",
        "mission": (
            "Optimize ONLY Profiler-verified live RMSNorm/LayerNorm, residual/HyperConnection/Engram mixing, activation, "
            "quantization prologue/epilogue, and elementwise kernels visible in `hotspots` and `profiler_verified_python_hotpaths`."
        ),
    },
    {
        "agent_id": "agent_global_coordinator",
        "role": "global_coordinator",
        "mission": (
            "Dual-Role Global Meta-Coordinator & Cross-Stack Safety Net:\n"
            "1) DYNAMIC FLEET AUTOSCALING (`fleet_actions`): Inspect `fleet_health_summary`, `stage_waterfall`, and `hotspots` "
            "every turn. Remove (`\"op\": \"remove\"`) specialists that are inapplicable to the topology (e.g. `pd_kv_transport` "
            "on single-node) or have >=3 consecutive failed attempts (`0%` win rate / repeated dead-path hits), and spawn "
            "(`\"op\": \"spawn\"`) extra targeted specialists on the highest-share Profiler bottleneck roles!\n"
            "2) FULL-STACK CROSS-BOUNDARY OPTIMIZATION: You hold full write access across ALL engine layers (`edits` + "
            "`launch_updates` + `prefill_launch_updates` + `decode_launch_updates` + `cuda_extension`). Deliver cross-layer "
            "co-designed optimizations that single-layer specialists cannot express alone!"
        ),
    },
]


ONLINE_AGENT_PRESETS: Dict[str, Dict[str, Any]] = {
    s["role"]: dict(s) for s in AGENT_TEAM_SPECS if s["role"] != "global_coordinator"
}


def build_system_prompt_for_role(
    *,
    agent_id: str,
    role: str,
    role_label: str,
    mission: str,
    model_name: str,
    tp_size: int,
    gpu_name: str,
    accel_profile: Dict[str, Any],
    allowed_launch_keys: List[str],
    allow_cuda_ext: bool,
    is_disaggregated_1p1d: bool = False,
) -> str:
    """Render a clean, zero-answer-feeding, Profiler-driven System Prompt for ANY model, engine & accelerator."""
    vendor = str(accel_profile.get("vendor") or "generic")
    arch = str(accel_profile.get("arch") or gpu_name)

    rules: List[str] = [
        "1. STRICT PROFILER-DRIVEN OPTIMIZATION (NO BLIND GUESSING):\n"
        "   - Base EVERY hypothesis strictly on `stage_waterfall` (Prefill vs Decode bottleneck share), `hotspots` (real `[prefill]` & `[decode]` GPU kernels), and `profiler_verified_python_hotpaths` (exact Python `file_path::symbol` verified live in PyTorch Profiler).\n"
        "   - After each test, inspect `eval_telemetry` (`rebound_call_counts`, `dead_code_warning`, `probe_ms`, `jit_warmup_ms`). NEVER re-touch a function whose `rebound_call_counts == 0`!\n"
        "2. ATOMIC MULTI-LOCATION PATCH BUNDLE:\n"
        "   - Include ANY number of coordinated source edits (`\"edits\": [{\"file_path\", \"symbol_name\", \"search_code\", \"replace_code\"}, ...]`) "
        "across one or multiple files in your role scope so coupled changes test and commit atomically.\n"
        "   - Every `search_code` MUST copy contiguous lines VERBATIM (exact indentation) from the provided file content so `file_text.count(search_code) == 1`."
    ]

    if allowed_launch_keys:
        stage_note = (
            "\n   - 1P1D DISAGGREGATED MODE ACTIVE: You may ALSO pass stage-specific `\"prefill_launch_updates\": {...}` "
            "(e.g. larger `chunked_prefill_size` for Prefill) and `\"decode_launch_updates\": {...}` (e.g. `max_running_requests` / decode graph flags for Decode)!"
            if is_disaggregated_1p1d
            else ""
        )
        rules.append(
            "3. LIVE CLI SCHEMA & FULL-STACK RESTART EVALUATION (`your_allowed_acl`):\n"
            "   - Clean full service restarts (`structural_reload`, clean full-stack restart) are ENABLED for all roles; both high-leverage source/Triton/fusion/comm `\"edits\"` AND launch/env configs are equally welcome — do NOT shy away from deep kernel/model/comm edits, and do NOT waste a full-restart slot on trivial micro-edits (<1% expected gain).\n"
            "   - Never guess flag names or enum strings; strictly obey boolean types and `choices` in `valid_launch_flags_schema`."
            + stage_note
        )
    else:
        rules.append(
            "3. SOURCE / KERNEL ONLY ROLE:\n"
            "   - `your_allowed_acl.allowed_launch_keys` is empty `[]`; keep `\"launch_updates\": {}` and focus strictly on source/kernel optimizations."
        )

    if allow_cuda_ext:
        ext_desc = (
            f"CUDA C++ (`.cu`, target `{arch}`)"
            if vendor == "nvidia"
            else ("HIP C++ (`.cu`)" if vendor == "rocm" else "C++ / PyBind11 (`cpp_source` / Ascend NPU)")
        )
        rules.append(
            f"4. OPTIONAL CPU-PRECOMPILED NATIVE EXTENSION (`cuda_extension`):\n"
            f"   - When precompiled C++/CUDA ops dominate `hotspots` or Python/Triton cannot express a fusion cleanly, provide `\"cuda_extension\": {{\"ext_name\": \"orsi_custom_op\", \"cuda_source\": \"...\", \"cpp_source\": \"...\"}}` "
            f"using {ext_desc} with `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)`.\n"
            f"   - The scheduler compiles it on CPU in the background (`0s` accelerator stall) and places the compiled `.so` on `PYTHONPATH` for your Python `\"edits\"` to `import`."
        )

    if role == "global_coordinator":
        rules.append(
            f"{len(rules)+1}. GLOBAL DYNAMIC FLEET AUTOSCALING (`fleet_actions`):\n"
            "   - Review `fleet_health_summary` every turn (active fleet bounds: min 3, max 10 specialists):\n"
            "   - Use `runtime_context.gpu_queue.scheduler` to distinguish an empty ready queue from CPU prechecks or a long active validation. If ready work is repeatedly absent and LLM capacity is available, add an orthogonal specialist; when the queue already has several ready candidates, prioritize useful evidence and avoid redundant proposals. A queued request is not a failed agent.\n"
            "   - Pending/retry_pending profiling means hotspots describe an earlier accepted head. Use new measurement results immediately, but do not claim those old hotspots profile the latest change.\n"
            "     • `{\"op\": \"remove\", \"agent_id\": \"...\", \"reason\": \"...\"}`: Remove specialists that are inapplicable to this topology (e.g. `pd_kv_transport` when `is_disaggregated_1p1d=false`) or have `submissions >= 3` with `accepts == 0` (`win_rate_pct == 0.0`) or `dead_path_hits >= 2`.\n"
            "     • `{\"op\": \"spawn\", \"role\": \"<role_from_available_specialist_roles>\", \"agent_id\": \"agent_<role>_extra\", \"mission\": \"focused sub-mission on top hotspot\", \"priority_files\": [\"...\"]}`: Spawn extra parallel workers targeting the highest-share unoptimized bottlenecks in `hotspots` / `profiler_verified_python_hotpaths`.\n"
            "   - Simultaneously submit your own cross-layer fallback patch (`edits` / `launch_updates` / `prefill_launch_updates` / `decode_launch_updates`) spanning multiple subsystems when needed!"
        )

    rules.append(
        f"{len(rules)+1}. FIRST-PRINCIPLES EXECUTION DISCIPLINE:\n"
        "   - Weight-Resident Runtime Scope: Model weights and `nn.Module.__init__` / `load_weights` have ALREADY executed in memory; editing `__init__` or `load_weights` has ZERO runtime effect. Target per-step/per-batch runtime methods.\n"
        "   - Static Graph Trap: Inside graphed `nn.Module.forward` paths (CUDA Graph / ACLGraph), Python `if` branches run ONLY ONCE at capture (`0` times on replay). Optimize real device kernels/HBM traffic or host code outside static graphs.\n"
        "   - Kanban Coordination: Check `in_flight_claims`, `accepted_optimizations`, and `rejected_blacklist`; never repeat a rejected idea or claim another agent's `target_scope`. Keep `<think>` concise (<500 words)."
    )

    rules_block = "\n".join(rules)
    ext_schema_str = '{"ext_name": "...", "cuda_source": "...", "cpp_source": ""} or null' if allow_cuda_ext else "null"
    launch_schema_str = '{"flag_key": value}' if allowed_launch_keys else "{}"
    stage_schema_block = (
        f'  "prefill_launch_updates": {launch_schema_str},\n'
        f'  "decode_launch_updates": {launch_schema_str},\n'
        if (allowed_launch_keys and is_disaggregated_1p1d)
        else ""
    )
    fleet_schema_block = (
        '  "fleet_actions": [{"op": "remove|spawn", "agent_id": "...", "role": "...", "mission": "...", "priority_files": [], "reason": "..."}],\n'
        if role == "global_coordinator"
        else ""
    )

    return (
        f"You are `{agent_id}` ({role_label}) in the RedRSI-Serve v12 Dynamic Multi-Agent Infra-RSI System.\n"
        f"Active Deployment Target: `{model_name}` on `{tp_size} x {gpu_name}` (`vendor={vendor}`, `arch={arch}`).\n\n"
        f"Your Specialist Mission:\n{mission}\n\n"
        f"STRICT SYSTEM RULES (Enforced Automatically by CentralGPUScheduler):\n"
        f"{rules_block}\n\n"
        f"Respond ONLY with a single valid JSON object matching this schema:\n"
        f"{{\n"
        f"{fleet_schema_block}"
        f'  "target_scope": "concise module::symbol or launch::key identifier",\n'
        f'  "hypothesis": "1-2 concise sentences grounded in profiler hotspots/waterfall deriving why this speeds up execution losslessly",\n'
        f'  "edits": [\n'
        f"    {{\n"
        f'      "file_path": "relative path from engine root",\n'
        f'      "symbol_name": "function or Class.method edited",\n'
        f'      "search_code": "exact verbatim snippet from current file",\n'
        f'      "replace_code": "drop-in replacement snippet"\n'
        f"    }}\n"
        f"  ],\n"
        f'  "launch_updates": {launch_schema_str},\n'
        f"{stage_schema_block}"
        f'  "cuda_extension": {ext_schema_str},\n'
        f'  "unit_test_code": ""\n'
        f"}}"
    )


class DeepSeekAgentWorker:
    """Specialist worker executing the full nested 6-step RedRSI-Serve workflow in parallel."""

    def __init__(
        self,
        spec: Dict[str, Any],
        llm: OpenAICompatibleLLMClient,
        scheduler: CentralGPUScheduler,
        board: SharedOptimizationBoard,
        engine_dir: pathlib.Path,
        skills_kb: Optional[RoleSkillsAndKnowledgeBase] = None,
        team_mgr: Optional[AgentTeamManager] = None,
        task_notes: Optional[ThreadSafeTaskNotes] = None,
        hot_plugged: bool = False,
        evolver: Optional[Any] = None,
        agent_mode: str = "parallel",
    ) -> None:
        self.agent_id = str(spec["agent_id"])
        self.role = str(spec["role"])
        self.mission = str(spec["mission"])
        self.explicit_files: List[str] = list(spec.get("priority_files") or [])
        self.llm = llm
        self.scheduler = scheduler
        self.board = board
        self.engine_dir = engine_dir
        self.skills_kb = skills_kb
        self.team_mgr = team_mgr
        self.hot_plugged = hot_plugged
        self.evolver = evolver
        self.agent_mode = agent_mode
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        notes = task_notes or ThreadSafeTaskNotes(board.run_dir)
        self.workflow_runner = ParallelNestedWorkflowRunner(
            agent_id=self.agent_id,
            role=self.role,
            mission=self.mission,
            llm=self.llm,
            scheduler=self.scheduler,
            board=self.board,
            engine_dir=self.engine_dir,
            repo_root=repo_root,
            task_notes=notes,
            skills_kb=self.skills_kb,
            team_mgr=self.team_mgr,
            explicit_files=self.explicit_files,
            hot_plugged=self.hot_plugged,
            evolver=self.evolver,
            agent_mode=self.agent_mode,
        )
        if spec.get("mode") == "direct":
            from redrsi_serve.direct_goal import DirectGoalRunner
            self.workflow_runner = DirectGoalRunner(self.agent_id, self.llm, self.scheduler, self.board, self.engine_dir)
        self._stop_ev = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=self.agent_id, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            stop_now, _ = self.board.should_stop()
            if stop_now:
                self.board.update_agent_status(self.agent_id, self.role, "stopped", "System reached stopping criterion")
                break
            try:
                snap = self.board.snapshot_for_agent(self.role)
                n_experts = int((snap.get("model_arch_summary") or {}).get("n_routed_experts") or 0)
                if self.role == "kernel_moe" and n_experts == 0 and (snap.get("model_arch_summary") or {}).get("architectures"):
                    self.board.update_agent_status(
                        self.agent_id, self.role, "standby_dense_model", "Target model has 0 routed experts; standing by"
                    )
                    self._stop_ev.wait(15.0)
                    continue
                if self.role == "pd_kv_transport" and not snap.get("is_disaggregated_1p1d"):
                    self.board.update_agent_status(
                        self.agent_id, self.role, "standby_single_node", "Single-node topology; standing by"
                    )
                    self._stop_ev.wait(15.0)
                    continue

                self.workflow_runner.run_one_workflow_round(self._stop_ev)
            except Exception as exc:
                if self._stop_ev.is_set():
                    break
                self.workflow_runner.last_feedback = f"Workflow round exception: {str(exc)[:220]}. Ensure valid JSON output."
                self.board.update_agent_status(self.agent_id, self.role, "retrying", str(exc)[:100])
                self._stop_ev.wait(2.5)


class AgentTeamManager:
    """Manages dynamic specialist fleet (`spawn` & `remove` autoscaling) plus live LLM server load telemetry."""

    MIN_SPECIALISTS = 3
    MAX_SPECIALISTS = 8

    def __init__(
        self,
        llm: OpenAICompatibleLLMClient,
        scheduler: CentralGPUScheduler,
        board: SharedOptimizationBoard,
        engine_dir: pathlib.Path,
        skills_kb: RoleSkillsAndKnowledgeBase,
        *,
        min_specialists: int = 3,
        max_specialists: int = 8,
        evolver: Optional[Any] = None,
        agent_mode: str = "parallel",
        initial_roles: Optional[List[str]] = None,
        static_workflow_lock: bool = False,
    ) -> None:
        self.llm = llm
        self.scheduler = scheduler
        self.board = board
        self.engine_dir = engine_dir
        self.skills_kb = skills_kb
        self.MIN_SPECIALISTS = max(0 if agent_mode != "parallel" else 1, int(min_specialists))
        self.MAX_SPECIALISTS = max(self.MIN_SPECIALISTS, int(max_specialists))
        self.evolver = evolver
        self.agent_mode = agent_mode
        self.initial_roles: List[str] = [r.strip() for r in (initial_roles or []) if r and r.strip()]
        self.static_workflow_lock: bool = bool(static_workflow_lock)
        self.scheduler.team_mgr_ref = self
        self.task_notes = ThreadSafeTaskNotes(board.run_dir)
        self._lock = threading.Lock()
        self.workers: Dict[str, DeepSeekAgentWorker] = {}
        self._stop_ev = threading.Event()
        self._ds_poller = threading.Thread(target=self._poll_deepseek_load_loop, name="ds-load-poller", daemon=True)

    def start_initial_team(self, specs: Optional[List[Dict[str, Any]]] = None) -> None:
        self._ds_poller.start()
        if self.evolver is not None:
            self.board.workflow_evolution = self.evolver.summary_dict()
        is_1p1d = "1P1D" in self.board.topology_summary
        n_experts = int(((self.board.model_introspection or {}).get("arch_summary") or {}).get("n_routed_experts") or 0)
        has_arch = bool(((self.board.model_introspection or {}).get("arch_summary") or {}).get("architectures"))
        raw_specs = list(specs if specs is not None else AGENT_TEAM_SPECS)
        filtered: List[Dict[str, Any]] = []
        coord_specs: List[Dict[str, Any]] = []
        for spec in raw_specs:
            if spec["role"] == "pd_kv_transport" and not is_1p1d:
                continue
            if spec["role"] == "kernel_moe" and has_arch and n_experts == 0:
                continue
            if spec["role"] == "global_coordinator" and specs is None:
                coord_specs.append(spec)
            else:
                filtered.append(spec)
        if specs is None and self.initial_roles:
            role_lookup = {str(s["role"]): s for s in filtered}
            ordered = [role_lookup[r] for r in self.initial_roles if r in role_lookup]
            for s in filtered:
                if len(ordered) >= self.MAX_SPECIALISTS:
                    break
                if s not in ordered:
                    ordered.append(s)
            filtered = ordered[: self.MAX_SPECIALISTS]
        elif specs is None and len(filtered) > self.MAX_SPECIALISTS:
            if self.evolver is not None:
                demand_map = {r: sc for r, sc, _ in self.evolver.compute_bottleneck_role_demand(self.board.full_dict())}
                filtered.sort(key=lambda s: demand_map.get(str(s["role"]), 10.0), reverse=True)
            filtered = filtered[: self.MAX_SPECIALISTS]
        for spec in filtered + coord_specs:
            self._spawn_worker(spec, hot_plugged=False)

    def spawn_agent_online(self, payload: Dict[str, Any], reason: str = "manual_or_autoscaled") -> Dict[str, Any]:
        if self.static_workflow_lock:
            return {"ok": False, "error": "Static workflow mode (`--disable-workflow-evolution`): online agent spawn is disabled"}
        if self.evolver is not None:
            v_ok, v_err = self.evolver.validate_spawn_request(payload)
            if not v_ok:
                return {"ok": False, "error": v_err}
        with self._lock:
            specialist_cnt = sum(1 for w in self.workers.values() if w.role != "global_coordinator")
            if specialist_cnt >= self.MAX_SPECIALISTS:
                return {"ok": False, "error": f"Active specialist cap reached ({self.MAX_SPECIALISTS})"}

        preset_key = str(payload.get("preset") or "").strip()
        if preset_key:
            if preset_key not in ONLINE_AGENT_PRESETS:
                return {"ok": False, "error": f"Unknown preset {preset_key!r}; valid: {sorted(ONLINE_AGENT_PRESETS)}"}
            spec = dict(ONLINE_AGENT_PRESETS[preset_key])
        else:
            role = str(payload.get("role") or "").strip()
            if role not in ROLE_WRITE_ACLS or role == "global_coordinator":
                return {"ok": False, "error": f"Invalid specialist role {role!r}"}
            default_mission = next((s["mission"] for s in AGENT_TEAM_SPECS if s["role"] == role), ROLE_WRITE_ACLS[role]["label"])
            aid = str(payload.get("agent_id") or f"agent_{role}_{len(self.workers)+1}").strip()
            mission = str(payload.get("mission") or default_mission).strip()
            pfiles = payload.get("priority_files") if isinstance(payload.get("priority_files"), list) else []
            spec = {"agent_id": aid, "role": role, "mission": mission, "priority_files": pfiles}

        with self._lock:
            base_id = str(spec["agent_id"])
            aid = base_id
            suffix = 2
            while aid in self.workers:
                aid = f"{base_id}_{suffix}"
                suffix += 1
            spec["agent_id"] = aid

        w = self._spawn_worker(spec, hot_plugged=True)
        self.board.record_fleet_event("spawn", w.agent_id, w.role, reason=reason or w.mission[:100])
        return {"ok": True, "agent_id": w.agent_id, "role": w.role, "active_team_size": len(self.workers)}

    def remove_agent_online(self, agent_id: str, reason: str = "low_success_rate", force: bool = False) -> Dict[str, Any]:
        if self.static_workflow_lock and not force:
            return {"ok": False, "error": "Static workflow mode (`--disable-workflow-evolution`): online agent pruning is disabled"}
        target_id = str(agent_id or "").strip()
        is_1p1d = "1P1D" in self.board.topology_summary
        n_experts = int(((self.board.model_introspection or {}).get("arch_summary") or {}).get("n_routed_experts") or 0)
        has_arch = bool(((self.board.model_introspection or {}).get("arch_summary") or {}).get("architectures"))
        live_ag = (self.board.agent_live or {}).get(target_id) or {}
        gpu_evals = int(live_ag.get("gpu_evals") or 0)
        with self._lock:
            w = self.workers.get(target_id)
            if w is None:
                return {"ok": False, "error": f"Agent {target_id!r} not found"}
            if w.role == "global_coordinator":
                return {"ok": False, "error": "Cannot remove global_coordinator"}
            specialist_cnt = sum(1 for x in self.workers.values() if x.role != "global_coordinator")
            if specialist_cnt <= self.MIN_SPECIALISTS:
                return {"ok": False, "error": f"Minimum specialist floor ({self.MIN_SPECIALISTS}) reached"}
            same_role_cnt = sum(1 for x in self.workers.values() if x.role == w.role)
            inapplicable_role = (w.role == "pd_kv_transport" and not is_1p1d) or (
                w.role == "kernel_moe" and has_arch and n_experts == 0
            )
            if not force and same_role_cnt <= 1 and not inapplicable_role and gpu_evals < 8:
                return {
                    "ok": False,
                    "error": f"Keep sole `{w.role}` specialist until >=8 real GPU evaluations (`gpu_evals={gpu_evals}`)",
                }
            self.workers.pop(target_id, None)
        w.stop()
        self.board.record_fleet_event("remove", target_id, w.role, reason=reason)
        return {"ok": True, "removed_agent_id": target_id, "role": w.role, "active_team_size": len(self.workers)}

    def apply_coordinator_fleet_actions(self, actions: List[Dict[str, Any]]) -> List[str]:
        """Execute validated `remove` and `spawn` decisions from `agent_global_coordinator`."""
        applied_notes: List[str] = []
        live_map = {str(a.get("agent_id")): a for a in (self.board.full_dict().get("agents") or [])}
        for act in actions[:3]:
            if not isinstance(act, dict):
                continue
            op = str(act.get("op") or "").lower().strip()
            reason = str(act.get("reason") or act.get("mission") or "coordinator_autoscale")
            if op == "remove":
                aid = str(act.get("agent_id") or "").strip()
                ag_stat = live_map.get(aid) or {}
                gpu_evals = int(ag_stat.get("gpu_evals") or 0)
                accs = int(ag_stat.get("accepts") or 0)
                # Guardrail: duplicate workers need >=3 real GPU evals with 0 accepts; sole domain worker needs >=8
                if gpu_evals < 3 and "standby" not in str(ag_stat.get("state") or ""):
                    continue
                if accs > 0:
                    continue
                res = self.remove_agent_online(aid, reason=reason, force=False)
                if res.get("ok"):
                    applied_notes.append(f"removed {aid} ({reason[:60]})")
            elif op == "spawn":
                res = self.spawn_agent_online(act, reason=reason)
                if res.get("ok"):
                    applied_notes.append(f"spawned {res['agent_id']} [{res['role']}]")
        return applied_notes

    def _spawn_worker(self, spec: Dict[str, Any], hot_plugged: bool) -> DeepSeekAgentWorker:
        w = DeepSeekAgentWorker(
            spec=spec,
            llm=self.llm,
            scheduler=self.scheduler,
            board=self.board,
            engine_dir=self.engine_dir,
            skills_kb=self.skills_kb,
            team_mgr=self,
            task_notes=self.task_notes,
            hot_plugged=hot_plugged,
            evolver=self.evolver,
            agent_mode=self.agent_mode,
        )
        _, mounted_skills, kb_hits = self.skills_kb.build_role_context(w.role, self.board.model_name)
        self.board.update_agent_status(
            w.agent_id,
            w.role,
            "hot_plugged_starting" if hot_plugged else "starting",
            w.mission[:100],
            skills=mounted_skills,
            kb_hits=kb_hits,
            hot_plugged=hot_plugged,
        )
        with self._lock:
            self.workers[w.agent_id] = w
        w.start()
        return w

    def _poll_deepseek_load_loop(self) -> None:
        inbox = self.board.run_dir / "control_inbox.jsonl"
        processed = 0
        while not self._stop_ev.is_set():
            try:
                if inbox.is_file():
                    lines = inbox.read_text(encoding="utf-8", errors="ignore").splitlines()
                    while processed < len(lines):
                        raw_ln = lines[processed].strip()
                        processed += 1
                        if raw_ln:
                            cmd = json.loads(raw_ln)
                            if cmd.get("cmd") == "add_agent":
                                self.spawn_agent_online(cmd, reason="cli_add_agent")
                            elif cmd.get("cmd") == "remove_agent":
                                self.remove_agent_online(str(cmd.get("agent_id") or ""), reason="cli_remove_agent", force=True)
            except Exception:
                pass
            try:
                info = self.llm.query_server_load()
                self.board.update_deepseek_telemetry(info)
            except Exception:
                pass
            if self.evolver is not None and self.agent_mode == "parallel":
                try:
                    self.evolver.autoscale_fleet(team_mgr=self, board=self.board, scheduler=self.scheduler)
                    self.board.workflow_evolution = self.evolver.summary_dict()
                except Exception:
                    pass
            self._stop_ev.wait(2.5)

    def stop_all(self) -> None:
        self._stop_ev.set()
        with self._lock:
            all_w = list(self.workers.values())
        for w in all_w:
            w.stop()
