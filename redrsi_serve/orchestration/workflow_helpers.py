"""Shared Workflow Policy, Diagnostics, Source Span Inspection, and Thread-Safe Notes."""

from __future__ import annotations

import ast
import json
import pathlib
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from redrsi_serve.board import (
    is_infra_or_mechanism_reject,
    IMMUTABLE_LAUNCH_KEYS,
    ROLE_WRITE_ACLS,
    _glob_matches,
    is_foreign_or_unused_file,
)
from redrsi_serve.investigator import TaskNotesManager


ENGINE_SUBTRACKS: List[Dict[str, Any]] = [
    {
        "id": "kernel_epilogue_prologue_fusion",
        "label": "算子前后缀融合 (Norm+Quant / QK-RMSNorm / Activation+Quant Triton/原生融合)",
        "match_keywords": ["layernorm", "rmsnorm", "qk_norm", "quant", "silu", "triton", "engram"],
        "focus": "针对真实 Profiler Top 算子，用单个融合核合并相邻访存密集算子，真实减少 HBM 读写往返与 Kernel Launch 数量。",
    },
    {
        "id": "attention_and_linear_attn_metadata",
        "label": "注意力/MLA/稀疏DSA/线性注意力算子链与跨层元数据复用",
        "match_keywords": ["attn", "fla", "kda", "mla", "dsa", "indexer", "rope", "mamba"],
        "focus": "在多层同构层间缓存并复用相同的序列长度/位置/注意力计划元数据，或融合注意力/门控前后的多步逐元素算子。",
    },
    {
        "id": "comm_and_symmmem_fastpath",
        "label": "集合通信融合窗口与对称内存快路径 (AllReduce+RMSNorm / SymmMem / EP A2A)",
        "match_keywords": ["comm", "symmetric_memory", "all_reduce", "allreduce", "reduce_scatter", "dp_attention", "a2a"],
        "focus": "扩大 AllReduce+Residual+RMSNorm 融合窗口、命中对称内存快路径，或消除集合通信前冗余的张量克隆与跨流同步。",
    },
    {
        "id": "cpu_scheduler_and_runner_overhead",
        "label": "静态图外 CPU 调度、PD 传输流水与 Host-Sync 消除",
        "match_keywords": ["forward_batch", "schedule_batch", "scheduler", "disagg", "mooncake", "pin_memory", "non_blocking"],
        "focus": "消除静态图外 `.tolist()`/`.item()`/`.cpu()` 阻塞同步、冗余 H2D 拷贝或 PD KV 传输握手等待。",
    },
    {
        "id": "sampler_and_logits_hotpath",
        "label": "采样器、投机验证与 Logits 后处理热路径",
        "match_keywords": ["sampler", "logits", "argmax", "softmax", "top_k", "speculative", "eagle", "mtp", "dfly"],
        "focus": "优化采样器快路径、投机解码草稿/验证步图捕获与词表并行通信开销。",
    },
]

ROLE_DEFAULT_SUBTRACK: Dict[str, str] = {
    "schedule": "cpu_scheduler_and_runner_overhead",
    "pd_kv_transport": "cpu_scheduler_and_runner_overhead",
    "spec_graph": "sampler_and_logits_hotpath",
    "comm_compile": "comm_and_symmmem_fastpath",
    "model_layer": "attention_and_linear_attn_metadata",
    "kernel_attn": "attention_and_linear_attn_metadata",
    "kernel_moe": "kernel_epilogue_prologue_fusion",
    "kernel_norm": "kernel_epilogue_prologue_fusion",
    "global_coordinator": "comm_and_symmmem_fastpath",
}


class ThreadSafeTaskNotes:
    """Thread-safe shared `TaskNotesManager` so all parallel nested workflows share confirmed facts & falsified hypotheses."""

    def __init__(self, run_dir: pathlib.Path) -> None:
        self._lock = threading.Lock()
        self._mgr = TaskNotesManager(run_dir)

    def add_fact(self, fact: str, round_num: int = 0) -> None:
        with self._lock:
            self._mgr.add_fact(fact, round_num=round_num)

    def record_round_outcome(
        self,
        *,
        round_num: int,
        outcome_class: str,
        hypothesis: str,
        result_summary: str,
        next_clues: Optional[Sequence[str]] = None,
    ) -> None:
        with self._lock:
            self._mgr.record_round_outcome(
                round_num=round_num,
                outcome_class=outcome_class,
                hypothesis=hypothesis,
                result_summary=result_summary,
                next_clues=next_clues,
            )

    def update_open_clues(self, clues: Sequence[str]) -> None:
        with self._lock:
            self._mgr.update_open_clues(clues)

    def render_markdown(self, max_items: int = 10) -> str:
        with self._lock:
            return self._mgr.render_markdown(max_items=max_items)

    def as_raw_manager_proxy(self) -> "_ProxyNotes":
        return _ProxyNotes(self)


class _ProxyNotes:
    def __init__(self, parent: ThreadSafeTaskNotes) -> None:
        self._p = parent

    def render_markdown(self, max_items: int = 8) -> str:
        return self._p.render_markdown(max_items=max_items)

    def update_open_clues(self, clues: Sequence[str]) -> None:
        self._p.update_open_clues(clues)


def load_universal_workflow_policy(repo_root: pathlib.Path) -> Dict[str, Any]:
    pol_fp = repo_root / "redrsi_serve" / "data" / "workflow_policy.json"
    if pol_fp.is_file():
        try:
            return json.loads(pol_fp.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "policy_version": "v11.0-universal-nested",
        "coarse_to_fine_rules": [
            "Inspect workload_vs_launch_diagnostics and stage_waterfall first.",
            "Never repeat rejected launch_overrides, env_overrides, or patches in harmful_and_tested_ledger.",
            "Ground every edit in real Profiler hotspots and verbatim source inspected via read_file_range / INSPECT_SOURCE.",
        ],
        "coupled_parameter_guards": [],
        "boundary_warnings": [],
    }


def load_exploration_dimensions(repo_root: pathlib.Path) -> List[Dict[str, Any]]:
    dim_fp = repo_root / "references" / "exploration_dimensions.json"
    if dim_fp.is_file():
        try:
            obj = json.loads(dim_fp.read_text(encoding="utf-8"))
            if isinstance(obj.get("dimensions"), list):
                return obj["dimensions"]
        except Exception:
            pass
    return []


def compute_workload_vs_launch_diagnostics(
    *,
    concurrency: int,
    requests: int,
    input_tokens: int,
    accepted_launch: Dict[str, Any],
    is_1p1d: bool = False,
    workload_mode: str = "online",
    gpu_count: int = 1,
    single_gpu_mem_gb: float = 0.0,
    arch_summary: Optional[Dict[str, Any]] = None,
    vendor: str = "",
    workload_observation: Optional[Dict[str, Any]] = None,
) -> List[str]:
    max_run = accepted_launch.get("max_running_requests") or accepted_launch.get("max_num_seqs")
    cg_bs = accepted_launch.get("cuda_graph_max_bs_decode") or accepted_launch.get("cuda_graph_max_bs")
    chunk = accepted_launch.get("chunked_prefill_size")
    notes: List[str] = []
    arch_info = arch_summary or {}

    # Admission caps describe capacity, not serialized scheduling waves. DP
    # divides the client load; continuous batching can overlap queued requests.
    dp = accepted_launch.get("data_parallel_size") or accepted_launch.get("dp_size") or accepted_launch.get("attn_dp_size") or 1
    dp = dp if isinstance(dp, int) and dp > 0 else 1
    per_replica = (min(concurrency, requests) + dp - 1) // dp
    if isinstance(max_run, int) and max_run > 0:
        notes.append(
            f"ADMISSION_CAPACITY: workload_mode={workload_mode}, client_concurrency={concurrency}, requests={requests}, configured_dp={dp}, "
            f"per_replica_admission_cap={max_run}, balanced_load_estimate={per_replica}. "
            + (
                f"In OFFLINE batch mode all {requests} requests arrive at t=0 with zero TTFT/TPOT latency SLO: raising `max_running_requests` / `max_num_seqs` "
                f"toward {per_replica} and increasing `chunked_prefill_size` / `num_continuous_decode_steps` directly maximizes arithmetic intensity."
                if workload_mode == "offline"
                else (
                    "DP routing may be uneven and admission-cap scope must be checked in the installed scheduler. "
                    "A cap below client concurrency does NOT prove serialized waves or predict a gain from increasing it. "
                    "Use actual queue/batch traces and the measured bottleneck; continuous batching overlaps requests."
                )
            )
        )
    # 1. Macro Topology, Idle Accelerator Scaling & DP-Attention / Multi-Replica Opportunity
    tp_cur = accepted_launch.get("tensor_parallel_size") or accepted_launch.get("tp_size") or 1
    tp_cur = tp_cur if isinstance(tp_cur, int) and tp_cur > 0 else 1
    active_devs = tp_cur * dp
    if not is_1p1d and gpu_count > active_devs:
        notes.append(
            f"IDLE_ACCELERATOR_SCALING_OPPORTUNITY: Only {active_devs} of {gpu_count} visible accelerators are currently active "
            f"(`tp={tp_cur}, dp={dp}` leaves {gpu_count - active_devs} devices 100% idle!). "
            f"Evaluate scaling `dp_size` / `data_parallel_size` up to `{gpu_count // tp_cur}` (for ~{gpu_count // tp_cur}x concurrent serving capacity) "
            f"or increasing `tp_size` / `tensor_parallel_size` (and `load_balance_method='total_tokens'` when DP > 1)!"
        )
    n_exp = int(arch_info.get("n_routed_experts") or 0)
    kv_lora = arch_info.get("kv_lora_rank")
    model_gb = float(arch_info.get("model_weight_gb") or 0.0)
    node_vram_gb = gpu_count * single_gpu_mem_gb if single_gpu_mem_gb > 0 else 0.0
    if gpu_count >= 4 and dp == 1:
        if kv_lora or n_exp >= 16:
            notes.append(
                f"MACRO_TOPOLOGY_OPPORTUNITY: Currently single DP replica (`dp=1`, `gpu_count={gpu_count}`, `n_routed_experts={n_exp}`, `kv_lora_rank={kv_lora}`). "
                "For MLA/MoE models under high concurrency, inspect `enable_dp_attention` (`dp_size`/`attn_dp_size` + `ep_size`/`enable_expert_parallel` + `enable_dp_lm_head`) "
                "or multi-replica `tp_size × dp_size` resplitting (when model weights fit in smaller TP shards) to slash AllReduce barriers!"
            )

    # 1b. Cross-Round KV-Cache Admission Cliff Experience Rule (Signal-Driven)
    obs = workload_observation or {}
    workers_obs = obs.get("workers") if isinstance(obs.get("workers"), dict) else {}
    max_q = max((int((w or {}).get("max_logged_queue") or 0) for w in workers_obs.values()), default=0)
    mem_frac = accepted_launch.get("gpu_memory_utilization") or accepted_launch.get("mem_fraction_static")
    mem_val = float(mem_frac) if isinstance(mem_frac, (int, float)) else 0.88
    max_ctx = accepted_launch.get("max_model_len") or accepted_launch.get("context_length")
    if per_replica >= 8 and (max_q > 0 or mem_val < 0.955 or (isinstance(max_ctx, int) and max_ctx >= 32768)):
        notes.append(
            f"KV_ADMISSION_CLIFF_EXPERIENCE: per_replica_concurrency={per_replica}, observed_max_queue={max_q}, "
            f"current_mem_fraction={mem_frac!r}, max_model_len={max_ctx!r}. "
            "When KV cache blocks fall even 1-2% short of holding all concurrent requests simultaneously, the scheduler serializes the wave into 2-3 sequential waves! "
            "Even if memory fraction is already 0.88-0.95, probing `gpu_memory_utilization` / `mem_fraction_static` upward toward `0.95-0.96` (within safe cap <=0.96) "
            "or right-sizing `max_model_len` to free KV blocks can unlock single-wave execution (+50% to +170% step jump)."
        )
    # 2. 2-Node Symmetric DP-Pool Opportunity for Offline Inference
    cur_disagg = str(accepted_launch.get("disaggregation_mode") or "")
    if is_1p1d and workload_mode == "offline" and cur_disagg not in ("dp_pool", "null", "none", "disabled", "symmetric"):
        if node_vram_gb <= 0 or model_gb <= 0 or model_gb < node_vram_gb * 0.82:
            notes.append(
                f"OFFLINE_2NODE_SYMMETRIC_POOL_OPPORTUNITY: Deployment has 2 nodes (`model_weight_gb={model_gb}`, `single_node_vram_gb={round(node_vram_gb,1)}`), "
                "currently in `1P1D` mode where all Prefill GPUs sit idle during the decode tail. Setting `launch_overrides={\"disaggregation_mode\": \"null\"}` "
                "switches the 2 nodes into a Symmetric 2-Replica Data-Parallel Worker Pool so ALL 16 GPUs execute both prefill and decode concurrently!"
            )
    # 3. Native Bundled Speculative Layers (`NEXTN` / `DSPARK` / `MTP` / `DFLY`)
    spec_hints = arch_info.get("bundled_speculative_config") or {}
    has_active_spec = bool(accepted_launch.get("speculative_algorithm") or accepted_launch.get("speculative_config"))
    if spec_hints and not has_active_spec:
        notes.append(
            f"CHECKPOINT_SPECULATIVE_HEAD_AVAILABLE: Model checkpoint embeds native speculative config `{spec_hints}` while speculative decoding is currently OFF. "
            "Inspect engine speculative flags (`speculative_algorithm` / `speculative_config`, e.g. `NEXTN`, `DSPARK`, `DFLY`, `mtp`) and verify loader compatibility."
        )
    # 4. Ascend Native `additional_config`, `compilation_config`, Graph Padding & Engram Offload Opportunity
    if vendor == "ascend":
        raw_add = accepted_launch.get("additional_config")
        raw_comp = accepted_launch.get("compilation_config")
        raw_eng = accepted_launch.get("engram_config")
        add_cfg = str(raw_add or "")
        comp_cfg = str(raw_comp or "")
        ascend_hints = []
        comp_obj = raw_comp if isinstance(raw_comp, dict) else None
        if isinstance(raw_comp, str) and raw_comp.strip().startswith("{"):
            try:
                comp_obj = json.loads(raw_comp)
            except Exception:
                comp_obj = None
        if isinstance(comp_obj, dict) and concurrency >= 2:
            cap_sizes = comp_obj.get("decode_cudagraph_capture_request_sizes") or []
            if isinstance(cap_sizes, list) and cap_sizes and concurrency not in cap_sizes:
                next_ge = min((s for s in cap_sizes if isinstance(s, int) and s >= concurrency), default=None)
                waste = f" (currently pads {concurrency}->{next_ge}, +{int(((next_ge - concurrency) / concurrency) * 100)}% wasted decode compute)" if next_ge else ""
                ascend_hints.append(f"concurrency={concurrency} is MISSING from decode_cudagraph_capture_request_sizes={cap_sizes}{waste}")
        eng_obj = raw_eng if isinstance(raw_eng, dict) else None
        if isinstance(raw_eng, str) and raw_eng.strip().startswith("{"):
            try:
                eng_obj = json.loads(raw_eng)
            except Exception:
                eng_obj = None
        if isinstance(eng_obj, dict) and eng_obj.get("cpu_offload") is True:
            ascend_hints.append("engram_config.cpu_offload=True (test cpu_offload=False if HBM headroom allows keeping PLE/Engram weights on NPU)")
        hint_suffix = (" | DETECTED_GAPS: " + "; ".join(ascend_hints)) if ascend_hints else ""
        notes.append(
            f"ASCEND_NATIVE_CONFIG_CHECK: current `compilation_config={comp_cfg!r}`, `additional_config={add_cfg!r}`{hint_suffix}. "
            "Inspect `vllm_ascend` high-leverage knobs: `enable_flashcomm1`, `enable_expert_parallel` (TP-only vs EP), "
            "`speculative_config.num_speculative_tokens`, `attention_config.indexer_kv_dtype`, "
            "`enable_static_kernel`+`enable_super_kernel`, `cudagraph_mode` (`FULL_DECODE_ONLY` / `PIECEWISE`), "
            "NOTE: Ascend 910C does NOT support FP8 — do NOT propose `fp8`/`fp8_e4m3` for `kv_cache_dtype` or `indexer_kv_dtype` (use `bfloat16`/`int8` only). "
            "`enable_npugraph_ex`, `multistream_overlap_shared_expert`, and `enable_shared_expert_dp`."
        )
    if isinstance(cg_bs, int) and cg_bs < min(per_replica, int(max_run or per_replica)):
        target_bs = min(per_replica, int(max_run or per_replica))
        notes.append(
            f"GRAPH_COVERAGE_CHECK: configured graph max_bs={cg_bs}, balanced per-replica upper estimate={target_bs}; "
            "inspect actual captured sizes and batch traces. A flag alone does not prove replay coverage."
        )
    if (
        2 <= concurrency <= 32
        and not accepted_launch.get("cuda_graph_bs")
        and not accepted_launch.get("cuda_graph_bs_decode")
        and not accepted_launch.get("disable_cuda_graph")
        and not accepted_launch.get("disable_decode_cuda_graph")
    ):
        notes.append(
            f"DENSE_CUDA_GRAPH_BS_HINT: 当前并发度 concurrency={concurrency} 属于中小批形状，稀疏静态图档位可能向上 padding 浪费算力。"
        )
    if isinstance(chunk, int) and input_tokens >= 3072:
        notes.append(
            f"PREFILL_CHUNK_INFO: 平均单请求输入 input_tokens={input_tokens}，当前 chunked_prefill_size={chunk}"
            + (" (1P1D 分离模式下可使用 prefill_launch_updates / decode_launch_updates 分阶段独立调优)。" if is_1p1d else "。")
        )
    return notes


def summarize_board_breakers_and_ortho(
    role: str,
    board_full: Dict[str, Any],
    repo_root: pathlib.Path,
) -> Dict[str, Any]:
    """Derive circuit-broken keys, banned values, protected keys, and recommended subtrack from SharedOptimizationBoard."""
    acc_list = board_full.get("accepted_ledger") or []
    rej_list = board_full.get("rejected_recent") or []

    protected_keys: set[str] = set()
    high_gain_keys: set[str] = set()
    for a in acc_list:
        scope = str(a.get("target_scope") or "")
        if scope.startswith("launch::"):
            ks = scope[len("launch::"):].split("+")
            protected_keys.update(ks)
            if float(a.get("speedup_pct") or 0.0) >= 3.0:
                high_gain_keys.update(ks)

    key_fail_counts: Dict[str, int] = {}
    file_fail_counts: Dict[str, int] = {}
    for r in rej_list:
        reason = str(r.get("reject_reason") or "")
        if is_infra_or_mechanism_reject(reason):
            continue
        scope = str(r.get("target_scope") or "")
        if scope.startswith("launch::"):
            for k in scope[len("launch::"):].split("+"):
                key_fail_counts[k] = key_fail_counts.get(k, 0) + 1
        elif "::" in scope:
            fp = scope.split("::", 1)[0].strip()
            if fp.endswith(".py"):
                file_fail_counts[fp] = file_fail_counts.get(fp, 0) + 1

    default_st_id = ROLE_DEFAULT_SUBTRACK.get(role, "kernel_epilogue_prologue_fusion")
    chosen_st = next((s for s in ENGINE_SUBTRACKS if s["id"] == default_st_id), ENGINE_SUBTRACKS[0])
    dims = load_exploration_dimensions(repo_root)

    return {
        "ExplorationDimensions": [{"id": d.get("id"), "label": d.get("label")} for d in dims],
        "recommended_engine_subtrack": chosen_st,
        "failed_attempt_counts_by_key": key_fail_counts,
        "failed_attempt_counts_by_file": file_fail_counts,
        "proven_gain_keys": sorted(high_gain_keys),
        "accepted_keys": sorted(protected_keys),
        "interpretation": "Failures apply to tested patches/configurations, not entire files or knobs. "
                          "Exploit a demonstrated gain with new values or coupled changes when evidence supports it; "
                          "diversify when evidence weakens. All candidates still pass the same transactional gate.",
    }


def launch_implementation_from_investigation(decision, acl):
    """Reuse an exact, schema-known launch proposal; all normal gates still run.

    This only eliminates redundant Analyze/Implement model calls. Mixed source,
    environment or extension changes retain the full source-inspection path.
    """
    if not isinstance(decision, dict) or decision.get("action") != "propose_candidate":
        return None
    proposal = decision.get("implementation")
    if not isinstance(proposal, dict) or not decision.get("summary"):
        return None
    allowed_fields = {"summary", "mechanism", "target_scope", "eval_mode", "launch_overrides",
                      "prefill_launch_updates", "decode_launch_updates"}
    if set(proposal) - allowed_fields:
        return None
    known = set(acl.get("valid_launch_flags_schema") or {}) & set(acl.get("allowed_launch_keys") or [])
    keys = set()
    for name in ("launch_overrides", "prefill_launch_updates", "decode_launch_updates"):
        values = proposal.get(name, {})
        if not isinstance(values, dict):
            return None
        if name != "launch_overrides" and values and not acl.get("supports_1p1d_stage_launch_updates"):
            return None
        keys.update(values)
    if not keys or not keys <= known:
        return None
    from redrsi_serve.engine_taxonomy import SGLANG_TIER0_HOT_FAST_KEYS, SGLANG_TIER1_HOT_GRAPH_KEYS
    auto_tier = (
        "hot_fast"
        if keys <= SGLANG_TIER0_HOT_FAST_KEYS
        else ("hot_graph" if keys <= (SGLANG_TIER0_HOT_FAST_KEYS | SGLANG_TIER1_HOT_GRAPH_KEYS) else "cold_restart")
    )
    return {"eval_mode": auto_tier, **proposal, "summary": decision["summary"]}


def parse_inspect_targets(text: str) -> List[Dict[str, str]]:
    targets: List[Dict[str, str]] = []
    txt = str(text or "")
    for m in re.finditer(r"INSPECT_SOURCE:\s*([^\s:`'\"]+)(?:::([A-Za-z0-9_.]+))?", txt):
        f_clean = m.group(1).strip("`'\".,;)")
        s_clean = (m.group(2) or "").strip("`'\".,;)")
        if not f_clean.endswith((".cu", ".cuh", ".cpp", ".cc", ".so")):
            targets.append({"file": f_clean, "symbol": s_clean})
    for m2 in re.finditer(r"((?:(?:python/)?sglang|vllm_ascend|vllm)/[A-Za-z0-9_/]+\.py)(?:::([A-Za-z0-9_.]+))?", txt):
        f_hit = m2.group(1)
        sym_hit = (m2.group(2) or "").strip("`'\".,;)")
        if not any(t["file"] == f_hit and t["symbol"] == sym_hit for t in targets):
            targets.append({"file": f_hit, "symbol": sym_hit})
    return targets[:5]


def inspect_source_spans(
    engine_dir: pathlib.Path,
    targets: Sequence[Dict[str, str]],
    max_total_chars: int = 24000,
    max_per_item: int = 6500,
) -> Dict[str, str]:
    """Resolve `file::symbol` via AST and return exact verbatim Python source (zero line numbers so copy-paste is exact!)."""
    out: Dict[str, str] = {}
    used = 0
    for t in targets:
        if used >= max_total_chars:
            break
        raw_f = (t.get("file") or "").strip().lstrip("/")
        sym = (t.get("symbol") or "").strip()
        if not raw_f:
            continue
        fp = engine_dir / raw_f
        if not fp.is_file() and (engine_dir / "python" / raw_f).is_file():
            raw_f = "python/" + raw_f
            fp = engine_dir / raw_f
        if not fp.is_file():
            continue
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        snippet = ""
        key_label = raw_f
        if sym:
            try:
                tree = ast.parse(src)
                lines = src.splitlines()
                parts = sym.split(".")
                target_node: Optional[ast.AST] = None
                if len(parts) == 2:
                    cls_n, meth_n = parts
                    for n in tree.body:
                        if isinstance(n, ast.ClassDef) and n.name == cls_n:
                            for sub in n.body:
                                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == meth_n:
                                    target_node = sub
                                    break
                else:
                    for n in ast.walk(tree):
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == parts[0]:
                            target_node = n
                            break
                if target_node is not None and hasattr(target_node, "lineno"):
                    s_ln = max(1, int(getattr(target_node, "lineno", 1)) - 5)
                    e_ln = min(len(lines), int(getattr(target_node, "end_lineno", s_ln + 110)) + 5)
                    snippet = "\n".join(lines[s_ln - 1 : e_ln])
                    key_label = f"{raw_f}::{sym} (L{s_ln}-L{e_ln})"
            except SyntaxError:
                pass
        if not snippet:
            snippet = src[:max_per_item]
        if len(snippet) > max_per_item:
            snippet = snippet[:max_per_item] + "\n# ... [truncated: use read_file_range or narrower INSPECT_SOURCE symbol]"
        out[key_label] = snippet
        used += len(snippet)
    return out


class _DeepSeekDoctorAdapter:
    """Adapts `OpenAICompatibleLLMClient` to `self_heal.run_deepseek_stagnation_doctor`'s `agent.run_step` interface."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def run_step(
        self,
        step_name: str,
        prompt: str,
        context: Dict[str, Any],
        schema: Optional[Dict[str, Any]],
        out_dir: pathlib.Path,
    ) -> Tuple[Dict[str, Any], Dict[str, int]]:
        sys_p = f"You are RedRSI-Serve's {step_name} architect. Output a single valid JSON object only."
        obj, _, _ = self.llm.chat_json_with_stats(sys_p, prompt, temperature=0.25)
        return obj, {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}

