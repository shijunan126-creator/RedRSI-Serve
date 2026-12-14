"""Parallel Nested 6-Step RedRSI-Serve Workflow Runner (`nested_workflow.py`).

Shared policy/diagnostic helpers and `ThreadSafeTaskNotes` live in
`redrsi_serve.orchestration.workflow_helpers` and are re-exported here for
backward compatibility.
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import pathlib
import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from redrsi_serve.ast_digest import build_target_digest
from redrsi_serve.board import (
    FROZEN_CORE_PATTERNS,
    HOT_RESIDENT_KEY_NAMES,
    IMMUTABLE_LAUNCH_KEYS,
    ROLE_WRITE_ACLS,
    AttemptRecord,
    CudaExtensionSpec,
    FileEdit,
    PatchRequest,
    SharedOptimizationBoard,
    _glob_matches,
    is_foreign_or_unused_file,
    is_infra_or_mechanism_reject,
    is_repairable_startup_or_compile_failure,
    verify_role_write_acl_and_hygiene,
)
from redrsi_serve.fast_screen import validate_topology_memory_coupling
from redrsi_serve.investigator import (
    InvestigationBudget,
    InvestigationToolbox,
    NativeReActInvestigator,
    TaskNotesManager,
)
from redrsi_serve.orchestration.workflow_helpers import (
    ENGINE_SUBTRACKS,
    ThreadSafeTaskNotes,
    _DeepSeekDoctorAdapter,
    _ProxyNotes,
    compute_workload_vs_launch_diagnostics,
    inspect_source_spans,
    launch_implementation_from_investigation,
    load_exploration_dimensions,
    load_universal_workflow_policy,
    parse_inspect_targets,
    summarize_board_breakers_and_ortho,
)
from redrsi_serve.stagnation_doctor import run_stagnation_doctor as run_deepseek_stagnation_doctor



class ParallelNestedWorkflowRunner:
    """Runs one full 6-step RedRSI-Serve workflow cycle per turn for a single specialist worker in the parallel fleet."""

    def __init__(
        self,
        *,
        agent_id: str,
        role: str,
        mission: str,
        llm: Any,
        scheduler: Any,
        board: SharedOptimizationBoard,
        engine_dir: pathlib.Path,
        repo_root: pathlib.Path,
        task_notes: ThreadSafeTaskNotes,
        skills_kb: Optional[Any] = None,
        team_mgr: Optional[Any] = None,
        explicit_files: Optional[List[str]] = None,
        hot_plugged: bool = False,
        evolver: Optional[Any] = None,
        agent_mode: str = "parallel",
    ) -> None:
        self.agent_id = agent_id
        self.role = role
        self.mission = mission
        self.llm = llm
        self.scheduler = scheduler
        self.board = board
        self.engine_dir = engine_dir
        self.repo_root = repo_root
        self.task_notes = task_notes
        self.skills_kb = skills_kb
        self.team_mgr = team_mgr
        self.explicit_files = list(explicit_files or [])
        self.hot_plugged = hot_plugged
        self.evolver = evolver
        self.agent_mode = agent_mode

        self.policy = load_universal_workflow_policy(repo_root)
        self.round_num = 0
        self.consecutive_gpu_non_adopt = 0
        self.doctor_directive: str = ""
        self.doctor_pinned_targets: List[Dict[str, str]] = []
        self.last_feedback: str = "Initial round — inspect live Profiler hotspots, stage waterfall, and actual source before proposing."
        self._digest_cache: Optional[Dict[str, Any]] = None
        self._digest_commit: str = ""

    def _get_or_refresh_digest(self, current_commit: str) -> Dict[str, Any]:
        if self._digest_cache is not None and self._digest_commit == current_commit:
            return self._digest_cache
        eng_kind = str(getattr(self.scheduler.engine, "engine_kind", "sglang") or "sglang")
        model_path = getattr(self.scheduler.engine, "model_path", pathlib.Path("."))
        dig = build_target_digest(
            engine_dir=self.engine_dir,
            engine_type=eng_kind,
            model_cfg={"path": str(model_path)},
            immutable_keys=list(IMMUTABLE_LAUNCH_KEYS),
            stage="e2e",
        )
        self._digest_cache = dig
        self._digest_commit = current_commit
        return dig

    def _discover_seed_files(self, snap: Dict[str, Any]) -> List[str]:
        vendor = str((snap.get("accelerator_profile") or {}).get("vendor") or "")
        lang_only = bool((snap.get("current_launch") or {}).get("language_only", True))
        acl_globs = ROLE_WRITE_ACLS[self.role]["allowed_file_globs"]
        found: List[str] = []

        for rel in self.explicit_files:
            if (self.engine_dir / rel).is_file() and rel not in found:
                found.append(rel)

        # Runtime-instantiated classes outrank static import candidates. Shared
        # vendor code can have an NVIDIA-labelled path on an NPU deployment;
        # actual loading is stronger evidence than that filename heuristic.
        # Loaded is not the same as executed: profiler/call evidence still matters.
        capabilities = snap.get("runtime_context", {}).get("execution_capabilities", {})
        for item in capabilities.get("loaded_module_types") or []:
            try:
                rel=str(pathlib.Path(item.get("source_file") or "").resolve().relative_to(self.engine_dir.resolve()))
            except ValueError:
                continue
            if (self.engine_dir/rel).is_file() and rel not in found and any(_glob_matches(rel,g) for g in acl_globs):
                found.append(rel)

        for hp in snap.get("profiler_verified_python_hotpaths") or []:
            rel = str(hp.get("file_path") or "")
            if (
                rel
                and (self.engine_dir / rel).is_file()
                and not is_foreign_or_unused_file(rel, vendor=vendor, language_only=lang_only)
                and any(_glob_matches(rel, g) for g in acl_globs)
                and rel not in found
            ):
                found.append(rel)

        intro_map = (self.board.model_introspection or {}).get("role_files") or {}
        role_list = (
            [f for fs in intro_map.values() for f in (fs or [])[:2]]
            if self.role == "global_coordinator"
            else (intro_map.get(self.role) or [])
        )
        for rel in role_list:
            if (
                rel
                and (self.engine_dir / rel).is_file()
                and not is_foreign_or_unused_file(rel, vendor=vendor, language_only=lang_only)
                and rel not in found
            ):
                found.append(rel)
        return found[:8]

    def _parse_proposal_to_patch_request(
        self,
        imp_out: Dict[str, Any],
    ) -> Tuple[PatchRequest, List[str]]:
        """Convert workflow `Implement` JSON (`launch_overrides` / `env_overrides` / `search_replace_blocks` / `edits`) into `PatchRequest`."""
        fleet_notes: List[str] = []
        if self.role == "global_coordinator" and self.team_mgr is not None:
            raw_fa = imp_out.get("fleet_actions")
            if isinstance(raw_fa, list) and raw_fa:
                fleet_notes = self.team_mgr.apply_coordinator_fleet_actions(raw_fa)

        cur_launch = dict(self.board.current_launch or {})
        cur_env = dict(getattr(self.scheduler.engine, "env_overrides", None) or {})

        raw_lo = imp_out.get("launch_overrides") or imp_out.get("launch_updates") or {}
        launch_updates = {
            str(k): v
            for k, v in (raw_lo.items() if isinstance(raw_lo, dict) else [])
            if not (str(k) in cur_launch and cur_launch.get(str(k)) == v)
        }

        raw_eo = imp_out.get("env_overrides") or imp_out.get("env_updates") or {}
        env_updates = {
            str(k): (None if v is None else str(v))
            for k, v in (raw_eo.items() if isinstance(raw_eo, dict) else [])
            if not (str(k) in cur_env and cur_env.get(str(k)) == str(v))
        }

        p_launch = imp_out.get("prefill_launch_updates") if isinstance(imp_out.get("prefill_launch_updates"), dict) else {}
        d_launch = imp_out.get("decode_launch_updates") if isinstance(imp_out.get("decode_launch_updates"), dict) else {}

        parsed_edits: List[FileEdit] = []
        raw_blocks = imp_out.get("search_replace_blocks") or imp_out.get("edits") or []
        if isinstance(raw_blocks, list):
            for blk in raw_blocks:
                if not isinstance(blk, dict):
                    continue
                fp = str(blk.get("file") or blk.get("file_path") or blk.get("path") or "").strip()
                sym = str(blk.get("symbol") or blk.get("symbol_name") or "").strip()
                sc = str(blk.get("search") or blk.get("search_code") or "")
                rc = str(blk.get("replace") or blk.get("replace_code") or "")
                if fp and (sc or rc):
                    parsed_edits.append(FileEdit(file_path=fp, symbol_name=sym, search_code=sc, replace_code=rc))

        if not parsed_edits and str(imp_out.get("file_path") or "").strip():
            parsed_edits.append(
                FileEdit(
                    file_path=str(imp_out.get("file_path") or "").strip(),
                    symbol_name=str(imp_out.get("symbol_name") or "").strip(),
                    search_code=str(imp_out.get("search_code") or ""),
                    replace_code=str(imp_out.get("replace_code") or ""),
                )
            )

        cuda_ext_obj: Optional[CudaExtensionSpec] = None
        raw_ce = imp_out.get("cuda_extension")
        if isinstance(raw_ce, dict) and (str(raw_ce.get("cuda_source") or "").strip() or str(raw_ce.get("cpp_source") or "").strip()):
            cuda_ext_obj = CudaExtensionSpec(
                ext_name=str(raw_ce.get("ext_name") or f"orsi_{self.role}_{uuid.uuid4().hex[:4]}").strip(),
                cuda_source=str(raw_ce.get("cuda_source") or ""),
                cpp_source=str(raw_ce.get("cpp_source") or ""),
                extra_cuda_cflags=list(raw_ce.get("extra_cuda_cflags") or []),
            )

        summary = str(imp_out.get("summary") or imp_out.get("hypothesis") or "").strip() or "Workflow candidate optimization"
        target_scope = str(imp_out.get("target_scope") or "").strip()
        if not target_scope:
            if parsed_edits:
                e0 = parsed_edits[0]
                more = f"+{len(parsed_edits)-1}more" if len(parsed_edits) > 1 else ""
                target_scope = f"{e0.file_path}::{e0.symbol_name or 'edit'}{more}"
            elif launch_updates or p_launch or d_launch:
                ks = sorted(set(launch_updates) | set(p_launch) | set(d_launch))
                target_scope = "launch::" + "+".join(ks)
            elif env_updates:
                target_scope = "env::" + "+".join(sorted(env_updates))
            elif cuda_ext_obj:
                target_scope = f"native_ext::{cuda_ext_obj.ext_name}"

        test_code = str(imp_out.get("test_content") or imp_out.get("unit_test_code") or "")
        eval_mode = str(imp_out.get("eval_mode") or imp_out.get("declared_eval_tier") or "").strip()
        req = PatchRequest(
            req_id=f"{self.role[:4]}-r{self.round_num:02d}-{uuid.uuid4().hex[:5]}",
            agent_id=self.agent_id,
            role=self.role,
            target_scope=target_scope,
            hypothesis=summary,
            edits=parsed_edits,
            cuda_extension=cuda_ext_obj,
            launch_updates=launch_updates,
            env_updates=env_updates,
            prefill_launch_updates=p_launch,
            decode_launch_updates=d_launch,
            unit_test_code=test_code,
            declared_eval_tier=eval_mode,
        )
        return req, fleet_notes

    def _call_llm(
        self,
        sys_p: str,
        user_p: str,
        *,
        temperature: float = 0.3,
        timeout: float = 210.0,
        max_tokens: int = 4096,
        reasoning_effort: str = "medium",
    ) -> Tuple[Dict[str, Any], float, float]:
        try:
            return self.llm.chat_json_with_stats(
                sys_p,
                user_p,
                temperature=temperature,
                timeout=timeout,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                agent_id=self.agent_id,
                board=self.board,
            )
        except TypeError:
            return self.llm.chat_json_with_stats(sys_p, user_p, temperature=temperature, timeout=timeout)

    def _validate_candidate_on_cpu(
        self,
        req: PatchRequest,
        ortho_info: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """Run all fast 0-GPU workflow preflight gates (returns `(ok, detailed_error_for_self_repair)`)."""
        if self.evolver is not None and req.all_edits():
            dead_err = self.evolver.check_dead_symbol_preflight(req.all_edits())
            if dead_err:
                return False, dead_err

        ok_acl, acl_err, cand_sources = verify_role_write_acl_and_hygiene(
            req,
            self.engine_dir,
            cli_schema=self.board.cli_schema,
            weight_resident_only=self.board.weight_resident_only,
            engine_internal_only=self.board.engine_internal_only,
        )
        if not ok_acl:
            # Attach exact verbatim snippet if search_code failed to match!
            extra_snip = ""
            if "not found verbatim" in acl_err and req.all_edits():
                e0 = req.all_edits()[0]
                snips = inspect_source_spans(self.engine_dir, [{"file": e0.file_path, "symbol": e0.symbol_name}], max_total_chars=8000)
                if snips:
                    extra_snip = f"\nExact verbatim current source for `{e0.file_path}`:\n{json.dumps(snips, ensure_ascii=False, indent=2)}"
            return False, f"CPU Preflight blocked (warm GPU preserved): {acl_err}{extra_snip}"

        from redrsi_serve.engine_taxonomy import (
            TIER_COLD_RESTART,
            classify_engine_modification,
            verify_submission_eval_tier_contract,
        )
        eng = getattr(self.scheduler, "engine", None)
        hot_active = bool(getattr(eng, "_hook_supported", True) or getattr(eng, "_vllm_control_enabled", False))
        cls_res = classify_engine_modification(
            req,
            self.engine_dir,
            engine_kind=str(getattr(eng, "engine_kind", "sglang") or "sglang"),
            candidate_sources=cand_sources,
            runtime_context=self.board.runtime_context,
            hot_channel_active=hot_active,
        )
        ok_tier, tier_err = verify_submission_eval_tier_contract(
            req, cls_res, require_explicit_declaration=False
        )
        if not ok_tier:
            return False, tier_err
        if not req.declared_eval_tier:
            req.declared_eval_tier = cls_res.tier
        if (
            cls_res.tier == TIER_COLD_RESTART
            and self.agent_mode == "parallel"
            and hot_active
            and self.role in ("kernel_attn", "kernel_moe", "kernel_norm", "model_layer")
        ):
            return (
                False,
                f"Fast-Eval Role Boundary: Role `{self.role}` MUST submit `hot_fast` or `hot_graph` weight-resident patches (<35s); "
                f"this proposal requires `cold_restart` ({'; '.join(cls_res.cold_blockers[:2])}).",
            )
        req.resolved_eval_tier = cls_res.tier
        if req.recapture_decode_graph is None and cls_res.is_hot:
            req.recapture_decode_graph = cls_res.recapture_decode_graph

        dup = self.board.check_duplicate(req)
        if dup:
            return False, f"Duplicate preflight blocked (warm GPU preserved): candidate matches prior attempt ({dup}). Propose a distinct evidence-backed candidate."

        if req.launch_updates:
            prospective = dict(self.board.current_launch or {})
            for k, v in req.launch_updates.items():
                if v is None:
                    prospective.pop(k, None)
                else:
                    prospective[k] = v
            topo_ok, topo_msg = validate_topology_memory_coupling(prospective, self.board.current_launch or {})
            if not topo_ok:
                return False, f"Topology preflight blocked (warm GPU preserved): {topo_msg}"

        return True, "ok"

    def run_one_workflow_round(self, stop_ev: threading.Event) -> None:
        """Execute one complete 6-step RedRSI-Serve workflow cycle (`Profile -> Investigate/Analyze -> Implement -> Apply+Repair -> Measure -> Decide`)."""
        self.round_num += 1
        r_dir = self.board.run_dir / "nested_workflows" / self.agent_id / f"round_{self.round_num:03d}"
        r_dir.mkdir(parents=True, exist_ok=True)
        claimed_scope: Optional[str] = None

        try:
            # =================================================================
            # STEP 1/6: PROFILE & AST DIGEST + STAGNATION DOCTOR
            # =================================================================
            snap = self.board.snapshot_for_agent(self.role)
            board_full = self.board.full_dict()
            scenario_ctx, mounted_skills, kb_hits = (
                self.skills_kb.build_role_context(self.role, snap["model_name"])
                if self.skills_kb is not None
                else ("", [], 0)
            )
            self.board.update_agent_status(
                self.agent_id,
                self.role,
                "1/6_profile",
                f"R{self.round_num} AST digest & bottleneck waterfall",
                skills=mounted_skills,
                kb_hits=kb_hits,
                hot_plugged=self.hot_plugged,
            )

            digest = self._get_or_refresh_digest(str(snap.get("current_commit") or "HEAD"))
            eng = self.scheduler.engine
            acc_prof = getattr(eng, "accelerator_profile", {}) or {}
            wl_diags = compute_workload_vs_launch_diagnostics(
                concurrency=int(getattr(eng, "speed_concurrency", 48)),
                requests=int(getattr(eng, "speed_requests", 48)),
                input_tokens=int(getattr(eng, "speed_input_len", 3840)),
                accepted_launch=snap.get("current_launch") or {},
                is_1p1d=bool(snap.get("is_disaggregated_1p1d")),
                workload_mode=str(getattr(eng, "workload_mode", "online")),
                gpu_count=int(getattr(eng, "gpu_count", 1)),
                single_gpu_mem_gb=float(acc_prof.get("mem_gb") or 0.0),
                arch_summary=(self.board.model_introspection or {}).get("arch_summary") or {},
                vendor=str(acc_prof.get("vendor") or ""),
                workload_observation=((board_full.get("profiler_report") or {}).get("full_workload_observation") or {}),
            )
            ortho_info = summarize_board_breakers_and_ortho(self.role, board_full, self.repo_root)
            seed_files = self._discover_seed_files(snap)
            premount_targets: List[Dict[str, str]] = []
            for hp in (snap.get("profiler_verified_python_hotpaths") or [])[:3]:
                if hp.get("file_path"):
                    premount_targets.append({"file": str(hp["file_path"]), "symbol": str(hp.get("symbol") or "")})
            for sf in seed_files[:2]:
                if not any(t["file"] == sf for t in premount_targets):
                    premount_targets.append({"file": sf, "symbol": ""})
            premounted_hot_sources = inspect_source_spans(self.engine_dir, premount_targets[:3], max_total_chars=12000, max_per_item=4500)

            # Auto-trigger Stagnation Doctor (`self_heal.py`) if >=4 consecutive GPU non-adopts!
            if self.consecutive_gpu_non_adopt >= 4:
                self.board.update_agent_status(
                    self.agent_id, self.role, "1/6_doctor", f"Stagnation Doctor ({self.consecutive_gpu_non_adopt} streak)"
                )
                fake_state = {
                    "primary_metric": "output_tok_s",
                    "baseline": {"output_tok_s": snap.get("baseline_tok_s")},
                    "accepted": {"output_tok_s": snap.get("current_best_tok_s")},
                    "accepted_launch": snap.get("current_launch") or {},
                    "history": [
                        {
                            "round": r.get("seq_id"),
                            "verdict": "reject",
                            "before_primary": r.get("before_tok_s"),
                            "measured_primary": r.get("after_tok_s"),
                            "launch_overrides": {},
                            "changed_files": [r.get("target_scope")],
                            "summary": r.get("hypothesis"),
                            "judge": {"reason": r.get("reject_reason")},
                        }
                        for r in (board_full.get("rejected_recent") or [])[-6:]
                    ],
                }
                doc_plan, _ = run_deepseek_stagnation_doctor(
                    agent=_DeepSeekDoctorAdapter(self.llm),
                    round_num=self.round_num,
                    no_gain_streak=self.consecutive_gpu_non_adopt,
                    state=fake_state,
                    config={"slo": {"direction": "max"}},
                    digest_obj={"model_source_files": seed_files},
                    profile_summary={"hotspots": snap.get("hotspots"), "stage_waterfall": snap.get("stage_waterfall")},
                    out_dir=r_dir / "stagnation_doctor",
                )
                self.doctor_directive = str(doc_plan.get("next_round_directive") or "")
                raw_it = doc_plan.get("inspect_targets")
                if isinstance(raw_it, list):
                    self.doctor_pinned_targets = [
                        {"file": str(x.get("file") or ""), "symbol": str(x.get("symbol") or "")}
                        for x in raw_it
                        if isinstance(x, dict) and x.get("file")
                    ][:3]
                self.consecutive_gpu_non_adopt = 0

            if stop_ev.is_set():
                return

            # =================================================================
            # STEP 2/6: BOUNDED REACT INVESTIGATE + COARSE-TO-FINE ANALYZE
            # =================================================================
            gl_live = board_full.get("gpu_lock") or {}
            sched_live = gl_live.get("scheduler") or {}
            wf_cfg = (
                self.evolver.get_agent_workflow_config(
                    self.agent_id,
                    self.role,
                    agent_mode=self.agent_mode,
                    ready_q_depth=int(gl_live.get("ready_queue_depth") or 0),
                    no_ready_streak_sec=float(sched_live.get("no_ready_streak_sec") or 0.0),
                )
                if self.evolver is not None
                else {
                    "generation": 1,
                    "execution_mode": "standard_6step",
                    "inv_soft_steps": 2,
                    "inv_hard_steps": 3,
                    "inv_soft_sec": 40.0,
                    "inv_hard_sec": 80.0,
                    "fuse_analyze_implement": False,
                    "source_window_per_item": 6500,
                    "source_window_total": 20000,
                    "impl_temperature": 0.25,
                    "dead_symbols": [],
                    "evolved_guardrails": [],
                    "synergy_clues": [],
                }
            )
            acl_info = snap.get("your_allowed_acl") or {}
            runtime_overview = {
                "agent_id": self.agent_id,
                "role": self.role,
                "role_mission": self.mission,
                "workflow_self_evolution": {
                    "generation": wf_cfg["generation"],
                    "execution_mode": wf_cfg["execution_mode"],
                    "banned_dead_symbols": wf_cfg["dead_symbols"],
                    "evolved_guardrails": wf_cfg["evolved_guardrails"],
                    "synergy_clues": wf_cfg["synergy_clues"],
                },
                "model_name": snap.get("model_name"),
                "topology_summary": snap.get("topology_summary"),
                "accelerator_profile": snap.get("accelerator_profile"),
                "model_arch_summary": snap.get("model_arch_summary"),
                "quantization_factory_branches": (digest.get("quantization_factory_branches") or [])[:8],
                "baseline_tok_s": snap.get("baseline_tok_s"),
                "current_best_tok_s": snap.get("current_best_tok_s"),
                "cumulative_speedup_pct": snap.get("cumulative_speedup_pct"),
                "stage_waterfall": snap.get("stage_waterfall"),
                "hotspots": snap.get("hotspots"),
                "profile_status": snap.get("profile_status"),
                "workload_observation":snap.get("workload_observation"),
                "profiler_verified_python_hotpaths": snap.get("profiler_verified_python_hotpaths"),
                "workload_vs_launch_diagnostics": wl_diags,
                "orthogonal_exploration": ortho_info,
                "current_launch": snap.get("current_launch"),
                "runtime_context": snap.get("runtime_context"),
                "current_env": dict(getattr(eng, "env_overrides", None) or {}),
                "seed_candidate_files_in_your_scope": seed_files,
                "premounted_hot_source_windows": premounted_hot_sources,
                "engine_internal_only": bool(self.board.engine_internal_only),
                "your_allowed_acl": {
                    "engine_internal_only": bool(self.board.engine_internal_only),
                    "allowed_launch_keys": acl_info.get("allowed_launch_keys"),
                    "hot_resident_launch_keys": acl_info.get("hot_resident_launch_keys"),
                    "supports_1p1d_stage_launch_updates": acl_info.get("supports_1p1d_stage_launch_updates"),
                    "allowed_file_globs": acl_info.get("allowed_file_globs"),
                    "valid_launch_flags_schema": acl_info.get("valid_launch_flags_schema"),
                },
                "in_flight_claims_by_peers": snap.get("in_flight_claims"),
                "accepted_optimizations": (snap.get("accepted_optimizations") or [])[-8:],
                "harmful_and_tested_ledger": (snap.get("rejected_blacklist") or [])[-18:],
                "last_round_feedback": self.last_feedback,
            }
            if self.doctor_directive:
                runtime_overview["doctor_breakthrough_directive"] = self.doctor_directive
            if self.role == "global_coordinator":
                runtime_overview["fleet_health_summary"] = snap.get("fleet_health_summary")
                runtime_overview["available_specialist_roles"] = snap.get("available_specialist_roles")

            from redrsi_serve.operator_probe import queued_probe_callback
            micro_probe = queued_probe_callback(self.scheduler, self.board, self.agent_id, self.role, snap, stop_ev)

            toolbox = InvestigationToolbox(
                engine_dir=self.engine_dir,
                runtime_snapshot={
                    "accepted_launch": snap.get("current_launch"),
                    "stage_waterfall": snap.get("stage_waterfall"),
                    "hotspots": snap.get("hotspots"),
                    "profile_status":snap.get("profile_status"),
                    "runtime_context":snap.get("runtime_context"),
                    "workload_observation":snap.get("workload_observation"),
                    "profiler_verified_python_hotpaths": snap.get("profiler_verified_python_hotpaths"),
                    "valid_launch_flags_schema": acl_info.get("valid_launch_flags_schema"),
                    "seed_files": seed_files,
                },
                micro_probe_fn=micro_probe,
            )
            last_llm_tps = [0.0]
            last_think_s = [0.0]

            def _inv_step_runner(
                st_name: str,
                sys_pr: str,
                step_ctx: Dict[str, Any],
                st_dir: pathlib.Path,
            ) -> Tuple[Dict[str, Any], Dict[str, int]]:
                s_no = step_ctx.get("step", 1)
                self.board.update_agent_status(
                    self.agent_id,
                    self.role,
                    f"2/6_investigate_s{s_no}",
                    f"ReAct code/hotspot inspection step {s_no}",
                    llm_tok_s=last_llm_tps[0],
                    think_sec=last_think_s[0],
                )
                eng_only_note = (
                    "\n- ENGINE-INTERNAL MODE ACTIVE: Do NOT propose external CLI `launch_overrides` or `env_overrides`! "
                    "Focus 100% on inference-engine internal source/Triton/CUDA/Ascend kernels & fastpaths in your scope."
                    if self.board.engine_internal_only
                    else ""
                )
                inv_user = (
                    f"## Specialist Role `{self.role}` Investigation Context\n"
                    f"```json\n{json.dumps(step_ctx, ensure_ascii=False, indent=2)}\n```\n\n"
                    "Use read-only tools (`read_file_range`, `search_codebase`, `inspect_runtime_state`, `check_python_syntax`) "
                    "to inspect real engine files in your scope (`seed_candidate_files_in_your_scope` / `allowed_file_globs`) "
                    "and verify exact symbols/branches before committing! Notice `premounted_hot_source_windows` already contains "
                    "live AST windows — if your target symbol is already visible, emit `propose_candidate` immediately without extra tool calls! "
                    "Once you have verified the exact file/symbol or CLI flag, "
                    "return `{\"action\": \"propose_candidate\", \"summary\": \"...\", \"inspect_targets\": [{\"file\": \"...\", \"symbol\": \"...\"}], \"open_clues\": [...]}`.\n"
                    "Output a single JSON object only:\n"
                    "- Fast GPU operator experiment: request_micro_probe with probe_kind=operator_compare, reference_module/reference_symbol "
                    "from an actual relevant kernel library, candidate_source defining candidate with the same signature, arguments and "
                    "keyword_arguments. Each argument is {tensor:{shape:[...],dtype:float16|bfloat16|float32}} or {value:literal}. "
                    "Record input_origin from runtime/model evidence. This queues a graph-replay operator comparison without model reload; "
                    "it does not replace full-model correctness and speed acceptance. Inputs total at most512MiB and must fit measured free memory.\n"
                    "- Tool call: `{\"action\": \"tool\", \"tool\": \"read_file_range\", \"args\": {\"path\": \"...\", \"start_line\": 1, \"end_line\": 120}}`\n"
                    "- Ready to implement: `{\"action\": \"propose_candidate\", \"summary\": \"exact hypothesis & mechanism\", \"inspect_targets\": [{\"file\": \"...\", \"symbol\": \"...\"}]}`"
                    f"{eng_only_note}"
                )
                obj, dt_s, tps = self._call_llm(
                    sys_pr, inv_user, temperature=0.25, timeout=120.0, max_tokens=2048, reasoning_effort="low"
                )
                last_llm_tps[0] = tps
                last_think_s[0] = dt_s
                return obj, {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}

            investigator = NativeReActInvestigator(_inv_step_runner)
            inv_budget = InvestigationBudget(
                soft_steps=int(wf_cfg["inv_soft_steps"]),
                soft_sec=float(wf_cfg["inv_soft_sec"]),
                hard_steps=int(wf_cfg["inv_hard_steps"]),
                hard_sec=float(wf_cfg["inv_hard_sec"]),
            )
            inv_report = investigator.investigate(
                round_num=self.round_num,
                toolbox=toolbox,
                task_notes=self.task_notes.as_raw_manager_proxy(),  # type: ignore[arg-type]
                context=runtime_overview,
                budget=inv_budget,
                out_dir=r_dir / "investigate",
            )
            if stop_ev.is_set():
                return

            rules_txt = "\n".join(
                f"  - {r}"
                for r in list(self.policy.get("coarse_to_fine_rules", [])) + list(wf_cfg.get("evolved_guardrails") or [])
            )
            warns_txt = "\n".join(f"  - {w}" for w in self.policy.get("boundary_warnings", []))
            coord_analyze_extra = (
                "\n- 作为 `global_coordinator`，请同时评估 `fleet_health_summary`：若某高占比瓶颈领域需要增援或某副本连续 >=3 次真实 GPU 评测仍 0 收益，请在 `fleet_actions` 给出动态扩缩容动作（严禁派发只读不改代码的 worker）！"
                if self.role == "global_coordinator"
                else ""
            )
            stage_1p1d_hint = (
                '- In 1P1D mode, you may also set `"prefill_launch_updates": {}` and/or `"decode_launch_updates": {}` for stage-specific flags.\n'
                if snap.get("is_disaggregated_1p1d")
                else ""
            )
            coord_imp_hint = (
                '- Optional `"fleet_actions": [{"op": "spawn", "role": "...", "mission": "..."}, {"op": "remove", "agent_id": "...", "reason": "..."}]`.\n'
                if self.role == "global_coordinator"
                else ""
            )
            imp_sys = (
                f"You are RedRSI-Serve Specialist `{self.agent_id}` (role=`{self.role}`) executing Workflow Step 3/6: Implement. "
                "Output a single executable JSON object only."
            )

            launch_impl = launch_implementation_from_investigation(inv_report.get("decision"), acl_info)
            if launch_impl is not None and not self.board.engine_internal_only:
                analyze_out = {**launch_impl, "execution_path": "schema_known_launch_from_investigation"}
                imp_out = launch_impl
                dt_i, tps_i = 0.0, last_llm_tps[0]
                (r_dir / "analyze_output.json").write_text(json.dumps(analyze_out, ensure_ascii=False, indent=2), encoding="utf-8")
                (r_dir / "implement_output.json").write_text(json.dumps(imp_out, ensure_ascii=False, indent=2), encoding="utf-8")
            elif bool(wf_cfg.get("fuse_analyze_implement")):
                # Self-Evolved Turbo Fused Analyze+Implement: single-pass synthesis from resolved AST windows & Profiler
                self.board.update_agent_status(
                    self.agent_id,
                    self.role,
                    "3/6_fused_synth",
                    f"Gen {wf_cfg['generation']} Turbo Analyze+Implement synthesis",
                    llm_tok_s=last_llm_tps[0],
                    think_sec=last_think_s[0],
                )
                req_targets_f: List[Dict[str, str]] = list(self.doctor_pinned_targets)
                dec_obj = inv_report.get("decision") or {}
                if isinstance(dec_obj, dict) and isinstance(dec_obj.get("inspect_targets"), list):
                    for it in dec_obj["inspect_targets"]:
                        if isinstance(it, dict) and it.get("file"):
                            req_targets_f.append({"file": str(it["file"]), "symbol": str(it.get("symbol") or "")})
                req_targets_f.extend(parse_inspect_targets(json.dumps(dec_obj, ensure_ascii=False)))
                for sf in seed_files[:2]:
                    if not any(t["file"] == sf for t in req_targets_f):
                        req_targets_f.append({"file": sf, "symbol": ""})
                editable_sources = inspect_source_spans(
                    self.engine_dir,
                    req_targets_f[:4],
                    max_total_chars=int(wf_cfg["source_window_total"]),
                    max_per_item=int(wf_cfg["source_window_per_item"]),
                )
                slim_overview = {k: v for k, v in runtime_overview.items() if k != "premounted_hot_source_windows"}
                from redrsi_serve.engine_taxonomy import format_engine_taxonomy_prompt_guide
                tier_guide = format_engine_taxonomy_prompt_guide(
                    engine_kind=str(getattr(eng, "engine_kind", "sglang") or "sglang"),
                    runtime_context=self.board.runtime_context,
                    allow_cold_restart_for_role=(
                        not self.board.weight_resident_only
                        and (self.agent_mode != "parallel" or self.role not in ("kernel_attn", "kernel_moe", "kernel_norm", "model_layer"))
                    ),
                )
                fused_user = (
                    f"{scenario_ctx + chr(10) + chr(10) if scenario_ctx else ''}"
                    f"## Coarse-to-Fine & Evolved Guardrails (Gen {wf_cfg['generation']})\n{rules_txt}\n{warns_txt}{coord_analyze_extra}\n\n"
                    f"{tier_guide}\n"
                    f"## Investigation Decision\n```json\n{json.dumps(dec_obj, ensure_ascii=False, indent=2)}\n```\n\n"
                    f"## Shared Persistent Task Notes\n{self.task_notes.render_markdown(max_items=6)}\n\n"
                    f"## Runtime & Profiler Context\n```json\n{json.dumps(slim_overview, ensure_ascii=False, indent=2)}\n```\n\n"
                    f"## Exact Verbatim Current Source Windows (HEAD `{snap.get('current_commit')}` — copy `search` character-for-character!)\n"
                    f"```json\n{json.dumps(editable_sources, ensure_ascii=False, indent=2)}\n```\n\n"
                    "Synthesize ONE highest-ROI lossless optimization strictly inside `your_allowed_acl` (avoid `in_flight_claims_by_peers`, "
                    "`harmful_and_tested_ledger`, and `banned_dead_symbols`) and emit the executable patch directly:\n"
                    "- Explicitly declare `\"eval_mode\"`: `\"hot_fast\"` (<0.2s apply, 0s graph recapture), `\"hot_graph\"` (~4s graph recapture), or `\"cold_restart\"`.\n"
                    "- Put delta launch flags in `launch_overrides` (only keys from `allowed_launch_keys`), delta env vars in `env_overrides`, "
                    "and exact verbatim source edits in `search_replace_blocks` (`[{\"file\": \"...\", \"symbol\": \"...\", \"search\": \"...\", \"replace\": \"...\"}]`).\n"
                    f"{stage_1p1d_hint}{coord_imp_hint}"
                    "Output strictly one JSON object:\n"
                    '{"summary": "...", "mechanism": "...", "target_scope": "...", "eval_mode": "hot_fast", "launch_overrides": {}, "env_overrides": {}, '
                    '"prefill_launch_updates": {}, "decode_launch_updates": {}, "search_replace_blocks": [], "test_content": ""}'
                )
                imp_out, dt_i, tps_i = self._call_llm(
                    imp_sys,
                    fused_user,
                    temperature=float(wf_cfg["impl_temperature"]),
                    timeout=210.0,
                    max_tokens=8192,
                    reasoning_effort="medium",
                )
                last_llm_tps[0], last_think_s[0] = tps_i, dt_i
                (r_dir / "analyze_output.json").write_text(
                    json.dumps({"mode": "turbo_fused", "summary": imp_out.get("summary"), "target_scope": imp_out.get("target_scope")}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                (r_dir / "implement_output.json").write_text(json.dumps(imp_out, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                # Standard Split Step 2B Analyze -> Step 3 Implement
                self.board.update_agent_status(
                    self.agent_id,
                    self.role,
                    "2/6_analyze",
                    "Synthesizing Coarse-to-Fine hypothesis",
                    llm_tok_s=last_llm_tps[0],
                    think_sec=last_think_s[0],
                )
                analyze_sys = (
                    f"You are RedRSI-Serve Specialist `{self.agent_id}` (role=`{self.role}`) executing Workflow Step 2/6: Analyze. "
                    "Output a single JSON object."
                )
                slim_overview = {k: v for k, v in runtime_overview.items() if k != "premounted_hot_source_windows"}
                analyze_user = (
                    f"{scenario_ctx + chr(10) + chr(10) if scenario_ctx else ''}"
                    f"## Coarse-to-Fine Empirical Rules\n{rules_txt}\n\n"
                    f"## Hardware & Lossless Boundary Warnings\n{warns_txt}{coord_analyze_extra}\n\n"
                    f"## Investigation Report (Steps 1..{inv_report.get('steps_used')})\n"
                    f"```json\n{json.dumps({'decision': inv_report.get('decision'), 'steps_trace': inv_report.get('steps_trace')}, ensure_ascii=False, indent=2)}\n```\n\n"
                    f"## Runtime & Profiler Context\n"
                    f"```json\n{json.dumps(slim_overview, ensure_ascii=False, indent=2)}\n```\n\n"
                    "Select ONE highest-ROI lossless optimization strictly inside `your_allowed_acl` (not claimed in `in_flight_claims_by_peers` "
                    "and not in `harmful_and_tested_ledger`). Output JSON:\n"
                    '{"summary": "一句话清晰假设与预期收益机制", "target_scope": "file.py::symbol or launch::key", '
                    '"inspect_targets": [{"file": "path/in/your/acl.py", "symbol": "ClassOrFunc"}], '
                    '"fleet_actions": []}'
                )
                analyze_out, dt_a, tps_a = self._call_llm(
                    analyze_sys, analyze_user, temperature=0.25, timeout=210.0, max_tokens=3584, reasoning_effort="medium"
                )
                last_llm_tps[0], last_think_s[0] = tps_a, dt_a
                (r_dir / "analyze_output.json").write_text(json.dumps(analyze_out, ensure_ascii=False, indent=2), encoding="utf-8")

                if stop_ev.is_set():
                    return

                self.board.update_agent_status(
                    self.agent_id,
                    self.role,
                    "3/6_implement",
                    str(analyze_out.get("summary") or "")[:90],
                    str(analyze_out.get("target_scope") or ""),
                    llm_tok_s=tps_a,
                    think_sec=dt_a,
                )
                req_targets: List[Dict[str, str]] = list(self.doctor_pinned_targets)
                for src_obj in (analyze_out, inv_report.get("decision") or {}):
                    if isinstance(src_obj, dict) and isinstance(src_obj.get("inspect_targets"), list):
                        for it in src_obj["inspect_targets"]:
                            if isinstance(it, dict) and it.get("file"):
                                req_targets.append({"file": str(it["file"]), "symbol": str(it.get("symbol") or "")})
                req_targets.extend(parse_inspect_targets(json.dumps(analyze_out, ensure_ascii=False)))
                for sf in seed_files[:2]:
                    if not any(t["file"] == sf for t in req_targets):
                        req_targets.append({"file": sf, "symbol": ""})

                editable_sources = inspect_source_spans(
                    self.engine_dir,
                    req_targets[:5],
                    max_total_chars=int(wf_cfg["source_window_total"]),
                    max_per_item=int(wf_cfg["source_window_per_item"]),
                )
                from redrsi_serve.engine_taxonomy import format_engine_taxonomy_prompt_guide
                tier_guide = format_engine_taxonomy_prompt_guide(
                    engine_kind=str(getattr(eng, "engine_kind", "sglang") or "sglang"),
                    runtime_context=self.board.runtime_context,
                    allow_cold_restart_for_role=(
                        not self.board.weight_resident_only
                        and (self.agent_mode != "parallel" or self.role not in ("kernel_attn", "kernel_moe", "kernel_norm", "model_layer"))
                    ),
                )
                imp_user = (
                    f"## Step 2 Analyze Decision\n```json\n{json.dumps(analyze_out, ensure_ascii=False, indent=2)}\n```\n\n"
                    f"{tier_guide}\n"
                    f"## Shared Persistent Task Notes\n{self.task_notes.render_markdown(max_items=8)}\n\n"
                    f"## Your Role ACL & Exact Valid Launch Flags Schema\n"
                    f"```json\n{json.dumps(acl_info, ensure_ascii=False, indent=2)}\n```\n\n"
                    f"## Coupled Parameter Guards\n```json\n{json.dumps(self.policy.get('coupled_parameter_guards', []), ensure_ascii=False)}\n```\n\n"
                    f"## Current Accepted Launch & Env\n"
                    f"`accepted_launch`: `{json.dumps(snap.get('current_launch') or {}, ensure_ascii=False)}`\n"
                    f"`accepted_env`: `{json.dumps(runtime_overview['current_env'], ensure_ascii=False)}`\n\n"
                    f"## Exact Verbatim Current Source Windows (HEAD `{snap.get('current_commit')}` — copy `search` character-for-character!)\n"
                    f"```json\n{json.dumps(editable_sources, ensure_ascii=False, indent=2)}\n```\n\n"
                    "Implementation Contract:\n"
                    "- Keep changes minimal, clean, and numerically equivalent under the frozen quality gate.\n"
                    "- Explicitly declare `\"eval_mode\"`: `\"hot_fast\"` (<0.2s apply), `\"hot_graph\"` (~4s graph recapture), or `\"cold_restart\"`.\n"
                    "- Put delta launch flags in `launch_overrides` (only keys from `allowed_launch_keys`), delta env vars in `env_overrides`, "
                    "and exact verbatim source edits in `search_replace_blocks` (`[{\"file\": \"...\", \"symbol\": \"...\", \"search\": \"...\", \"replace\": \"...\"}]`).\n"
                    f"{stage_1p1d_hint}{coord_imp_hint}"
                    "Output strictly one JSON object:\n"
                    '{"summary": "...", "mechanism": "...", "target_scope": "...", "eval_mode": "hot_fast", "launch_overrides": {}, "env_overrides": {}, '
                    '"prefill_launch_updates": {}, "decode_launch_updates": {}, "search_replace_blocks": [], "test_content": ""}'
                )
                imp_out, dt_i, tps_i = self._call_llm(
                    imp_sys, imp_user, temperature=float(wf_cfg["impl_temperature"]), timeout=240.0, max_tokens=8192, reasoning_effort="medium"
                )
                (r_dir / "implement_output.json").write_text(json.dumps(imp_out, ensure_ascii=False, indent=2), encoding="utf-8")

            # =================================================================
            # STEP 4/6: APPLY PREFLIGHT + SAME-ROUND CPU SELF-REPAIR (max_repairs=2)
            # =================================================================
            max_repairs = 2
            repair_idx = 0
            req: Optional[PatchRequest] = None
            fleet_notes: List[str] = []

            while True:
                if stop_ev.is_set():
                    return
                req, f_notes = self._parse_proposal_to_patch_request(imp_out)
                if f_notes:
                    fleet_notes.extend(f_notes)
                if not req.all_edits() and not any((req.launch_updates, req.env_updates, req.prefill_launch_updates,
                                                    req.decode_launch_updates, req.cuda_extension, fleet_notes)):
                    if self.evolver is not None:
                        self.evolver.record_abstain(self.agent_id, self.role)
                        self.board.workflow_evolution = self.evolver.summary_dict()
                    self.last_feedback = (
                        "Empty/abstain output is not progress: when CUDAGraph/ACLGraph (`MODEL_WAIT_COMPLETE`) or multi-stream "
                        "`synchronization_wait` (`NOTIFY_WAIT_SQE`/`EVENT WAIT`) is active, graphed forward/attention/MoE/norm ops "
                        "execute inside the graph-replay container and show <1% raw `share_pct`. Use `active_compute_comm_share_pct` "
                        "and use `inspect_targets` with explicit `symbol` names (e.g. `forward`, `forward_oot`, `execute_model`, `propose`) "
                        "to inspect live runtime method bodies and emit ONE concrete, lossless testable optimization in your ACL!"
                    )
                    self.board.update_agent_status(self.agent_id, self.role, "needs_evidence", self.last_feedback[:150])
                    (r_dir / "abstained.json").write_text(json.dumps({"reason":self.last_feedback,"proposal":imp_out},ensure_ascii=False))
                    return

                # Allow coordinator pure fleet rebalance if it intentionally emitted only fleet_actions
                if (
                    self.role == "global_coordinator"
                    and fleet_notes
                    and not req.all_edits()
                    and not req.launch_updates
                    and not req.env_updates
                    and not req.prefill_launch_updates
                    and not req.decode_launch_updates
                    and not req.cuda_extension
                ):
                    self.last_feedback = f"Executed fleet autoscaling: {fleet_notes}."
                    self.board.update_agent_status(
                        self.agent_id, self.role, "fleet_rebalanced", "; ".join(fleet_notes)[:100], "fleet_autoscaler", llm_tok_s=tps_i, think_sec=dt_i
                    )
                    return

                ok_cpu, cpu_err = self._validate_candidate_on_cpu(req, ortho_info)
                if ok_cpu:
                    break
                if self.evolver is not None:
                    self.evolver.record_preflight_block(self.agent_id, self.role, cpu_err)
                    self.board.workflow_evolution = self.evolver.summary_dict()
                if repair_idx >= max_repairs:
                    self.last_feedback = f"CPU Preflight rejected after {max_repairs} repair attempts: {cpu_err[:320]}"
                    self.board.update_agent_status(
                        self.agent_id, self.role, "4/6_preflight_blocked", cpu_err[:90], req.target_scope
                    )
                    return

                repair_idx += 1
                self.board.update_agent_status(
                    self.agent_id,
                    self.role,
                    f"4/6_self_repair_{repair_idx}",
                    cpu_err[:90],
                    req.target_scope,
                    llm_tok_s=tps_i,
                    think_sec=dt_i,
                )
                repair_prompt = (
                    f"刚才提交的 Implement 候选方案在 Step 4 CPU 快速预检阶段被拦截（GPU 热机未受影响）：\n{cpu_err[-2400:]}\n\n"
                    f"你的角色 `{self.role}` 合法启动参数 `allowed_launch_keys`: {json.dumps(acl_info.get('allowed_launch_keys') or [], ensure_ascii=False)}\n"
                    f"你的角色合法文件范围 `allowed_file_globs`: {json.dumps(acl_info.get('allowed_file_globs') or [], ensure_ascii=False)}\n"
                    f"当前 `accepted_launch`: {json.dumps(snap.get('current_launch') or {}, ensure_ascii=False)}\n\n"
                    "请立即同轮在线修正该问题（必须明确声明匹配的 `\"eval_mode\": \"hot_fast\" | \"hot_graph\" | \"cold_restart\"`；若为重复/越权/非法枚举则更换尚未测试过的合法高价值优化点；若为 `search` 未逐字匹配则严格复制上方给出的真实逐字源码片段），直接输出修正后的严格 JSON 对象：\n"
                    '{"summary": "...", "mechanism": "...", "target_scope": "...", "eval_mode": "hot_fast", "launch_overrides": {}, "env_overrides": {}, '
                    '"prefill_launch_updates": {}, "decode_launch_updates": {}, "search_replace_blocks": [], "test_content": ""}'
                )
                imp_out, dt_i, tps_i = self._call_llm(
                    imp_sys, repair_prompt, temperature=0.2, timeout=210.0, max_tokens=4096, reasoning_effort="medium"
                )
                (r_dir / f"implement_repair_{repair_idx}.json").write_text(
                    json.dumps(imp_out, ensure_ascii=False, indent=2), encoding="utf-8"
                )

            assert req is not None
            if not self.board.try_claim(self.agent_id, self.role, req.target_scope, req.hypothesis):
                self.last_feedback = f"Target `{req.target_scope}` is currently claimed in-flight by a parallel workflow; choose an orthogonal target."
                time.sleep(1.0)
                return
            claimed_scope = req.target_scope

            # =================================================================
            # STEP 5/6: MEASURE (Central Accelerator Mutex Queue -> FastProbe -> Full SLO Bench)
            # =================================================================
            self.board.update_agent_status(
                self.agent_id,
                self.role,
                "5/6_queued_gpu",
                req.hypothesis,
                req.target_scope,
                llm_tok_s=tps_i,
                think_sec=dt_i,
                skills=mounted_skills,
                kb_hits=kb_hits,
                hot_plugged=self.hot_plugged,
            )
            fut = self.scheduler.submit(req)
            # Observation timeouts must not abandon an executing GPU request and submit a competing one.
            while True:
                try:
                    rec: AttemptRecord = fut.result(timeout=5.0)
                    break
                except concurrent.futures.TimeoutError:
                    if stop_ev.is_set() and fut.cancel():
                        return

            # =================================================================
            # STEP 6/6: DECIDE & PERSIST SHARED TASK NOTES
            # =================================================================
            tel_str = json.dumps(rec.eval_telemetry, ensure_ascii=False) if rec.eval_telemetry else "{}"
            fleet_str = f" | Fleet autoscaling: {fleet_notes}" if fleet_notes else ""
            is_transient_rej = (not rec.accepted) and is_infra_or_mechanism_reject(rec.reject_reason)

            repair_map = getattr(self, "_repair_attempts_by_scope", None)
            if not isinstance(repair_map, dict):
                repair_map = {}
                self._repair_attempts_by_scope = repair_map

            if rec.accepted:
                repair_map.pop(rec.target_scope, None)
                self.consecutive_gpu_non_adopt = 0
                self.doctor_directive = ""
                self.doctor_pinned_targets = []
                self.task_notes.record_round_outcome(
                    round_num=rec.seq_id,
                    outcome_class="CANDIDATE_ADOPTED",
                    hypothesis=f"[{self.role}] `{rec.target_scope}`: {rec.hypothesis}",
                    result_summary=f"{rec.after_tok_s} tok/s ({rec.speedup_pct:+.2f}%, mode={rec.apply_mode}, commit={rec.git_commit})",
                )
                if self.skills_kb is not None:
                    self.skills_kb.record_accepted_experience(
                        role=self.role,
                        model_name=snap["model_name"],
                        target_scope=rec.target_scope,
                        speedup_pct=rec.speedup_pct,
                        after_tok_s=float(rec.after_tok_s or 0.0),
                        hypothesis=rec.hypothesis,
                        launch_updates={**req.launch_updates, **req.prefill_launch_updates, **req.decode_launch_updates},
                    )
                self.last_feedback = (
                    f"STEP 6 ADOPTED #{rec.seq_id}! `{rec.target_scope}` -> {rec.after_tok_s} tok/s "
                    f"({rec.speedup_pct:+.2f}%, commit={rec.git_commit}). Real Eval Telemetry: {tel_str}{fleet_str}."
                )
                self.board.update_agent_status(
                    self.agent_id,
                    self.role,
                    "6/6_adopted",
                    f"+{rec.speedup_pct:.2f}% -> {rec.after_tok_s} tok/s",
                    req.target_scope,
                )
            else:
                is_repairable = is_repairable_startup_or_compile_failure(rec.reject_reason, rec.apply_mode)
                repair_cnt = int(repair_map.get(rec.target_scope, 0) or 0)
                if rec.apply_mode != "precheck_reject" and is_repairable and repair_cnt < 2:
                    repair_map[rec.target_scope] = repair_cnt + 1
                    diag_raw = (rec.eval_telemetry or {}).get("diagnostics") or ""
                    diag_snippet = str(diag_raw)[:280]
                    self.task_notes.record_round_outcome(
                        round_num=rec.seq_id,
                        outcome_class="REPAIR_NEEDED",
                        hypothesis=f"[{self.role}] `{rec.target_scope}`: {rec.hypothesis}",
                        result_summary=f"[repair_needed {repair_cnt + 1}/2] {rec.reject_reason[:180]}",
                    )
                    self.doctor_directive = (
                        f"DIAGNOSE & REPAIR (attempt {repair_cnt + 1}/2) on `{rec.target_scope}`: "
                        f"The last trial failed during startup/compilation (`{rec.reject_reason[:200]}`). "
                        f"Diagnostics: {diag_snippet}. Do NOT abandon this direction yet — inspect the root cause, "
                        "fix the missing flag/code/env/compile issue, and resubmit a repaired candidate."
                    )
                    self.doctor_pinned_targets = [rec.target_scope]
                elif rec.apply_mode != "precheck_reject" and is_transient_rej:
                    self.task_notes.record_round_outcome(
                        round_num=rec.seq_id,
                        outcome_class="INFRA_RETRYABLE",
                        hypothesis=f"[{self.role}] `{rec.target_scope}`: {rec.hypothesis}",
                        result_summary=f"[infra_retryable] {rec.reject_reason[:180]}",
                    )
                elif rec.apply_mode != "precheck_reject" and not is_transient_rej:
                    self.consecutive_gpu_non_adopt += 1
                    self.task_notes.record_round_outcome(
                        round_num=rec.seq_id,
                        outcome_class="CANDIDATE_REJECTED",
                        hypothesis=f"[{self.role}] `{rec.target_scope}`: {rec.hypothesis}",
                        result_summary=f"{rec.reject_reason[:180]} | call_counts={(rec.eval_telemetry or {}).get('rebound_call_counts')}",
                    )
                    if self.skills_kb is not None:
                        self.skills_kb.record_negative_experience(
                            role=self.role,
                            model_name=snap["model_name"],
                            target_scope=rec.target_scope,
                            reject_reason=rec.reject_reason,
                        )
                self.last_feedback = (
                    f"STEP 6 REJECTED #{rec.seq_id} on `{rec.target_scope}` (mode={rec.apply_mode}): {rec.reject_reason}. "
                    f"Real Eval Telemetry: {tel_str}{fleet_str}."
                )
                self.board.update_agent_status(
                    self.agent_id,
                    self.role,
                    "6/6_repair_queued" if (rec.apply_mode != "precheck_reject" and is_repairable and repair_cnt < 2) else "6/6_rejected",
                    rec.reject_reason[:90],
                    req.target_scope,
                )
        finally:
            if claimed_scope:
                self.board.release_claim(self.agent_id, claimed_scope)
