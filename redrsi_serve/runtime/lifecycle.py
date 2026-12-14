"""Serving Worker Lifecycle, IPC Resident Weight Cache Daemon, and Process Supervision."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import glob
import gzip
import hashlib
import json
import math
import os
import pathlib
import random
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.agent_session_bench import MultiTurnAgentSessionSuite
from redrsi_serve.async_benchmark import run_requests
from redrsi_serve.board import (
    CudaExtensionSpec,
    PatchRequest,
    compute_roofline_bounds,
    introspect_model_and_engine,
)
from redrsi_serve.diagnostics import summarize_log
from redrsi_serve.engine_taxonomy import (
    SGLANG_TIER0_HOT_FAST_KEYS,
    SGLANG_TIER1_HOT_GRAPH_KEYS,
    TIER_COLD_RESTART,
    TIER_HOT_FAST,
    TIER_HOT_GRAPH,
    classify_engine_modification,
    patch_sglang_source_for_hot_reload,
)
from redrsi_serve.measurement import require_complete_measurement
from redrsi_serve.native_environment import merge_paths, native_environment
from redrsi_serve.process_ownership import owned_processes, terminate_owned
from redrsi_serve.profile_trace import export_ascend_traces, hardware_hotspots
from redrsi_serve.reference_pack import load_pack, save_pack
from redrsi_serve.runtime.hardware import (
    _ADMIN_KEY,
    _DECODE_ONLY_KEYS,
    _NO_PROXY_OPENER,
    _PREFILL_ONLY_KEYS,
    HOT_GRAPH_SCHED_KEYS,
    HOT_SCHED_KEYS,
    _cuda_compat_needed,
    _detect_local_ip,
    _detect_rdma_ib_devices,
    _find_cuda_compat,
    _http_json,
    _http_json_url,
    _resolve_engine_hook,
    _resolve_serving_python,
    detect_accelerator_profile,
    detect_engine_kind,
    prefer_runtime_cuda_evidence,
)
from redrsi_serve.source_control import clone_independent
from redrsi_serve.workload_observation import observe_sglang_workers


def _parse_cfg_dict(val: Any) -> Dict[str, Any]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val.strip().startswith("{"):
        try:
            obj = json.loads(val)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


_ACTIVE_COMPILER_NAMES = (
    "op_compiler", "bisheng", "ccec", "aicpu", "triton",
    "ptxas", "nvcc", "cc1plus", "clang", "g++", "ninja", "cmake",
)


def _has_active_compile_descendant(root_pid: Optional[int]) -> bool:
    """Return True if root_pid currently has any live compiler descendant in /proc."""
    if not root_pid or root_pid <= 0:
        return False
    proc_root = pathlib.Path("/proc")
    if not proc_root.is_dir():
        return False
    children_by_ppid: Dict[int, List[int]] = {}
    info_by_pid: Dict[int, str] = {}
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat_txt.rfind(")")
                if rparen <= 0:
                    continue
                rest = stat_txt[rparen + 2:].split()
                ppid = int(rest[1]) if len(rest) > 1 else 0
                children_by_ppid.setdefault(ppid, []).append(pid)
                cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
                info_by_pid[pid] = (stat_txt[:rparen] + " " + cmd).lower()
            except OSError:
                continue
        stack = list(children_by_ppid.get(root_pid, []))
        seen = {root_pid}
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if any(name in info_by_pid.get(cur, "") for name in _ACTIVE_COMPILER_NAMES):
                return True
            stack.extend(children_by_ppid.get(cur, []))
    except OSError:
        return False
    return False


def _has_heavy_compile_config(boot_launch: Optional[Dict[str, Any]]) -> bool:
    """Return True when launch config requests heavy first-time kernel/graph compilation."""
    if not isinstance(boot_launch, dict):
        return False
    add_cfg = _parse_cfg_dict(boot_launch.get("additional_config"))
    ascend_comp = _parse_cfg_dict(add_cfg.get("ascend_compilation_config"))
    if ascend_comp.get("enable_static_kernel") or ascend_comp.get("enable_super_kernel"):
        return True
    comp_cfg = _parse_cfg_dict(boot_launch.get("compilation_config"))
    cg_mode = str(comp_cfg.get("cudagraph_mode") or "").upper()
    return "PIECEWISE" in cg_mode


class EngineLifecycleMixin:
    """Manages process environment, IPC weight-cache daemon, startup/restart, and clean shutdown."""

    def build_env(self) -> Dict[str, str]:
        env = native_environment(getattr(self,'_native_environment',os.environ),self.engine_kind,self.engine_dir)
        self.csrc_build_dir.mkdir(parents=True, exist_ok=True)
        py_parts = [str(self.csrc_build_dir), str(self.hook_dir)]
        if (self.engine_dir / "python").is_dir():
            py_parts.append(str(self.engine_dir / "python"))
        py_parts.append(str(self.engine_dir))

        for sp_root in (self.run_dir.parent / ".redrsi_jit_cache", pathlib.Path("/workspace/.redrsi_jit_cache")):
            for sp in sorted(glob.glob(str(sp_root / "companion_wheels" / "sp_*"))):
                if sp not in py_parts:
                    py_parts.append(sp)
        if env.get("PYTHONPATH"):
            py_parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = ":".join(py_parts)

        if self.accelerator_profile.get("vendor") == "nvidia":
            compat = _find_cuda_compat()
            if compat:
                if _cuda_compat_needed(self.python_bin,env.get('LD_LIBRARY_PATH',''),
                                       env.get('CUDA_VISIBLE_DEVICES','__unset__'),compat):
                    env["LD_LIBRARY_PATH"] = compat + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

        jit_dir = self.run_dir.parent / ".redrsi_jit_cache"
        for sub_d in ("", "triton", "torch-ext", "sglang_cache", "deep_gemm", "flashinfer", "vllm_cache", "inductor", "ascend_cache"):
            with contextlib.suppress(OSError):
                (jit_dir / sub_d if sub_d else jit_dir).mkdir(parents=True, exist_ok=True)
        no_proxy_hosts = ",".join([h for h in [self.decode_host, *self.peer_hosts] if h])
        no_proxy_val = f"localhost,127.0.0.1,::1{',' + no_proxy_hosts if no_proxy_hosts else ''}"
        env.update({
            "OPEN_RSI_V12_HOT_HOOK": "0" if getattr(self, "disable_hot_runtime", False) else "1",
            "OPEN_RSI_V12_CMD_DIR": "" if getattr(self, "disable_hot_runtime", False) else str(self.run_dir),
            "VLLM_SERVER_DEV_MODE": "1",
            "SGLANG_ADMIN_API_KEY": _ADMIN_KEY,
            "SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK": "1",
            "FLASHINFER_DISABLE_VERSION_CHECK": "1",
            "SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "NO_PROXY": no_proxy_val,
            "no_proxy": no_proxy_val,
            "TRITON_CACHE_DIR": str(jit_dir / "triton"),
            "TORCH_EXTENSIONS_DIR": str(jit_dir / "torch-ext"),
            "SGLANG_CACHE_DIR": str(jit_dir / "sglang_cache"),
            "SGLANG_DG_CACHE_DIR": str(jit_dir / "deep_gemm"),
            "DG_JIT_CACHE_DIR": str(jit_dir / "deep_gemm"),
            "FLASHINFER_WORKSPACE_BASE": str(jit_dir / "flashinfer"),
            "VLLM_CACHE_ROOT": str(jit_dir / "vllm_cache"),
            "TORCHINDUCTOR_CACHE_DIR": str(jit_dir / "inductor"),
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "ASCEND_CACHE_PATH": str(jit_dir / "ascend_cache"),
            # Disable the 65,536-M single-threaded startup precompile sweep (saves ~83s per restart; active Ms JIT & cache on demand)
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0",
        })
        if self.accelerator_profile.get("vendor") == "ascend":
            if pathlib.Path("/host-lib64/libhrn5-rdmav34.so").is_file():
                cur_lp = env.get("LD_PRELOAD", "")
                if "/host-lib64/libhrn5-rdmav34.so" not in cur_lp:
                    env["LD_PRELOAD"] = "/host-lib64/libhrn5-rdmav34.so" + (":" + cur_lp if cur_lp else "")
            env.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
            if self.peer_hosts:
                env.setdefault("VLLM_HOST_IP", self.master_ip)
                env.setdefault("HCCL_IF_IP", self.master_ip)
                env.setdefault("HCCL_BUFFSIZE", "1024")
                env.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
        if self.decode_host:
            env.setdefault("SGLANG_USE_CUDA_IPC_TRANSPORT", "1")
            env.setdefault("SGLANG_DISAGG_EXPANDED_INPUT_LEN", "1")
            env.setdefault("NCCL_SOCKET_IFNAME", os.environ.get("REDRSI_NCCL_SOCKET_IFNAME", "eth0"))
            env.setdefault("SGLANG_NUMA_BIND_V2", "0")
        for ek, ev in self.env_overrides.items():
            if ek in ('LD_LIBRARY_PATH','ASCEND_CUSTOM_OPP_PATH','PYTHONPATH','PATH'):
                env[str(ek)]=merge_paths(ev,env.get(str(ek)))
            else:env[str(ek)] = str(ev)
        if self._vllm_control_enabled:
            env['OPEN_RSI_CONTROL_TOKEN']=self._vllm_control_token
        env['OPEN_RSI_ENGINE_GENERATION']=self._generation_id
        return env

    def request_stop(self):
        self._stop_requested.set()
        if getattr(self, "agent_session_suite", None) is not None:
            with contextlib.suppress(Exception):
                self.agent_session_suite.close()

    def _vllm_control(self, action, timeout=30, **parameters):
        return _http_json_url(f'http://127.0.0.1:{self.port}/orsi/control',
            {'action':action,**parameters},timeout=timeout,
            extra_headers={'Authorization':'Bearer '+self._vllm_control_token})

    def ensure_accepted_service(self):
        """Recover before diagnostics, including the frozen numerical gate."""
        if self._server_dirty:
            self.start_or_restart_server()
            ok, reason, *_ = self._run_golden_accuracy(record_reference=False)
            if not ok:
                self._server_dirty = True
                raise RuntimeError('Accepted service recovery failed numerical gate: '+reason)

    def run_operator_probe(self, spec):
        self.ensure_accepted_service()
        try:
            if self.engine_kind=='vllm' and self._vllm_control_enabled:
                result=self._vllm_control('operator_probe',timeout=55,spec=spec)
                workers=result.get('results') or []
                if any(w.get('recovery_required') for w in workers):self._server_dirty=True
                return {'ok':bool(workers) and all(w.get('ok') for w in workers),'workers':workers,
                        'scope':'operator diagnostics; model acceptance unchanged'}
            if not self._hook_supported:
                raise RuntimeError('This resident engine has no operator diagnostic control')
            probe_id=secrets.token_hex(8)
            ok,result=self._send_hook_cmd({'action':'operator_probe','spec':spec,'probe_id':probe_id},timeout=55)
            pattern=f'operator_probe_{probe_id}.*.json'
            def read_local_records():
                records=[]
                for path in self.run_dir.glob(pattern):
                    try:records.append(json.loads(path.read_text()))
                    except (OSError,ValueError):pass
                return records
            deadline=time.monotonic()+55
            workers=read_local_records()
            while len(workers)<self.gpu_count and time.monotonic()<deadline:
                time.sleep(.01);workers=read_local_records()
            if self.decode_host:
                reader=("import pathlib,json,time; root=pathlib.Path("+repr(str(self.run_dir))+"); end=time.monotonic()+55; rows=[]\n"
                        "while len(rows)<"+str(self.gpu_count)+" and time.monotonic()<end:\n"
                        " rows=[]\n"
                        " for path in root.glob("+repr(pattern)+"):\n"
                        "  try: rows.append(json.loads(path.read_text()))\n"
                        "  except (OSError,ValueError): pass\n"
                        " if len(rows)<"+str(self.gpu_count)+": time.sleep(.01)\n"
                        "print(json.dumps(rows))")
                remote=self._run_decode_ssh(f'{shlex.quote(self.python_bin)} -c {shlex.quote(reader)}',timeout=60)
                if remote.returncode==0:workers.extend(json.loads(remote.stdout))
            expected=self.gpu_count*(2 if self.decode_host else 1)
            fatal=any(w.get('recovery_required') for w in workers)
            if fatal or len(workers)<expected:self._server_dirty=True
            return {'ok':len(workers)==expected and all(w.get('ok') for w in workers),
                    'accuracy_passed':bool(workers) and all(w.get('accuracy_passed') for w in workers),
                    'workers':workers,'expected_workers':expected,'recovery_required':self._server_dirty,
                    'scope':'per-worker operator diagnostic; model acceptance unchanged'}
        except Exception:
            # A failing diagnostic must not poison subsequent candidate tests.
            self._server_dirty=True
            raise

    def _verify_vllm_workers(self):
        response=self._vllm_control('ping')
        workers=response.get('results') or []
        tp=int(self.launch_cfg.get('tensor_parallel_size') or 1)
        pp=int(self.launch_cfg.get('pipeline_parallel_size') or 1)
        dp_total=int(self.launch_cfg.get('data_parallel_size') or 0)
        dp_local=int(self.launch_cfg.get('data_parallel_size_local') or dp_total or 1)
        if getattr(self,'peer_hosts',None):
            n_nodes=1+len(self.peer_hosts)
            eff_dp=dp_total if dp_total>=n_nodes else max(1,(getattr(self,'gpu_count',tp)//max(1,tp*pp)))*n_nodes
            expected_set={tp*pp*eff_dp}
        else:
            expected_set={tp*pp*dp_local}
            if dp_total>dp_local:
                expected_set.add(tp*pp*dp_total)
        identities={(w.get('dp_rank'),w.get('rank')) for w in workers}
        if len(workers) not in expected_set or len(identities)!=len(workers) or not all(
            w.get('ok') and w.get('run_dir')==str(self.run_dir) and w.get('generation')==self._generation_id for w in workers):
            raise RuntimeError(f'Incomplete vLLM worker identity or generation mismatch: {len(identities)} distinct ranks, expected {sorted(expected_set)}')
        (self.run_dir/'worker_identity.json').write_text(json.dumps(workers,indent=2))
        return workers

    @staticmethod
    def _dict_to_cli_flags(cfg_map: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        for k, v in cfg_map.items():
            if k.startswith("_") or v is None or v is False:
                continue
            out.append("--" + k.replace("_", "-"))
            if v is not True:
                if isinstance(v, list):
                    out.extend(str(x) for x in v)
                elif isinstance(v, dict):
                    out.append(json.dumps(v, ensure_ascii=False))
                else:
                    out.append(str(v))
        return out

    # --------------------------------------- Resident Weight Cache & RAM Prewarm

    def _start_async_checkpoint_page_cache_prewarm(self) -> None:
        """Asynchronously fault `.safetensors` shards into Linux Host-RAM PageCache so cold/reshard loads hit >35 GB/s RAM."""
        if getattr(self, "disable_hot_runtime", False) or getattr(self, "_page_cache_warmed", False) or not self.model_path.is_dir():
            return
        self._page_cache_warmed = True
        shards = sorted(self.model_path.glob("*.safetensors"))
        if not shards:
            return
        try:
            total_bytes = sum(p.stat().st_size for p in shards)
            avail_kb = 0
            if pathlib.Path("/proc/meminfo").is_file():
                for ln in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.startswith("MemAvailable:"):
                        avail_kb = int(ln.split()[1])
                        break
            if avail_kb > 0 and (avail_kb * 1024) < int(total_bytes * 1.30):
                return
        except Exception:
            return

        def _warm_worker() -> None:
            def _read_one(fp: pathlib.Path) -> None:
                with contextlib.suppress(OSError):
                    fd = os.open(str(fp), os.O_RDONLY)
                    try:
                        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
                        while os.read(fd, 16 * 1024 * 1024):
                            if self._stop_requested.is_set():
                                break
                    finally:
                        os.close(fd)

            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
                list(pool.map(_read_one, shards))

            for peer_h in list(getattr(self, "peer_hosts", []) or []):
                peer_warm_py = (
                    "import concurrent.futures, glob, os\n"
                    f"shards = sorted(glob.glob({str(self.model_path / '*.safetensors')!r}))\n"
                    "def _r(p):\n"
                    "    try:\n"
                    "        fd = os.open(p, os.O_RDONLY)\n"
                    "        try:\n"
                    "            if hasattr(os, 'posix_fadvise'): os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)\n"
                    "            while os.read(fd, 16777216): pass\n"
                    "        finally: os.close(fd)\n"
                    "    except OSError: pass\n"
                    "with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex: list(ex.map(_r, shards))\n"
                )
                with contextlib.suppress(Exception):
                    self._run_peer_ssh(peer_h, f"nohup {shlex.quote(self.python_bin)} -c {shlex.quote(peer_warm_py)} >/dev/null 2>&1 &", timeout=10.0)

        threading.Thread(target=_warm_worker, name="orsi-pagecache-prewarm", daemon=True).start()

    def _compute_weight_cache_sig(self, cfg_map: Dict[str, Any]) -> Tuple[Any, ...]:
        return (
            str(getattr(self, "model_path", "")),
            int(cfg_map.get("tp_size") or 1),
            int(cfg_map.get("dp_size") or 1),
            int(cfg_map.get("ep_size") or 1),
            int(cfg_map.get("pp_size") or 1),
            str(cfg_map.get("quantization") or ""),
            str(cfg_map.get("dtype") or "auto"),
            bool(cfg_map.get("enable_dp_attention", False)),
            bool(cfg_map.get("enable_dp_lm_head", False)),
            str(cfg_map.get("moe_a2a_backend") or "none"),
            str(cfg_map.get("moe_runner_backend") or "auto"),
        )

    def _supports_sglang_ipc_weight_cache(self, cfg_map: Dict[str, Any]) -> bool:
        """True when SGLang's Zero-Copy CUDA IPC WeightCacheDaemon can hold weights across Tier-3 restarts."""
        if getattr(self, "disable_hot_runtime", False) or os.environ.get("OPEN_RSI_DISABLE_WEIGHT_CACHE_DAEMON", "0").strip() == "1":
            return False
        if getattr(self, "_ipc_weight_cache_blacklisted", False) or getattr(self, "weight_resident_only", False):
            return False
        if getattr(self, "engine_kind", "") != "sglang" or getattr(self, "decode_host", "") or getattr(self, "custom_launch_cmd", ""):
            return False
        if (getattr(self, "accelerator_profile", None) or {}).get("vendor") != "nvidia":
            return False
        eng_dir = getattr(self, "engine_dir", None)
        mod_path = getattr(self, "model_path", None)
        if not isinstance(eng_dir, pathlib.Path) or not isinstance(mod_path, pathlib.Path):
            return False
        schema = getattr(self, "_cli_schema_cache", None) or {}
        if schema and "weight_cache_mode" not in schema:
            return False
        if not (
            (eng_dir / "python" / "sglang" / "srt" / "weight_cache" / "daemon.py").is_file()
            or (eng_dir / "sglang" / "srt" / "weight_cache" / "daemon.py").is_file()
        ):
            return False
        # Verify quantization is in SGLang's verified zero-copy IPC allowlist (unquantized BF16/FP16 or block-wise FP8)
        cfg_file = mod_path / "config.json"
        if cfg_file.is_file():
            try:
                m_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                t_cfg = m_cfg.get("text_config") if isinstance(m_cfg.get("text_config"), dict) else {}
                q_cfg = m_cfg.get("quantization_config") or t_cfg.get("quantization_config")
                explicit_q = str(cfg_map.get("quantization") or "").strip().lower()
                if q_cfg is None and not explicit_q:
                    return True
                q_method = explicit_q or str((q_cfg or {}).get("quant_method") or "").strip().lower()
                if q_method == "fp8" and isinstance(q_cfg, dict) and q_cfg.get("weight_block_size") is not None:
                    return True
                return False
            except Exception:
                return False
        return False

    def _stop_weight_cache_daemon(self) -> None:
        procs = list(getattr(self, "_weight_cache_procs", []) or [])
        self._weight_cache_procs = []
        self._weight_cache_sig = None
        sock_tpl = getattr(self, "_weight_cache_sock_prefix", "")
        for p in procs:
            if p is None:
                continue
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(p.pid, signal.SIGTERM)
        if procs:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and any(p.poll() is None for p in procs if p is not None):
                time.sleep(0.15)
            for p in procs:
                if p is not None and p.poll() is None:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        os.killpg(p.pid, signal.SIGKILL)
        if sock_tpl:
            for stale_p in glob.glob(sock_tpl + "_*"):
                with contextlib.suppress(OSError):
                    pathlib.Path(stale_p).unlink()

    def _ensure_weight_cache_daemon(self, boot_launch: Dict[str, Any], base_env: Dict[str, str]) -> bool:
        """Ensure per-GPU Zero-Copy CUDA IPC WeightCacheDaemon is running for `boot_launch` topology."""
        if not self._supports_sglang_ipc_weight_cache(boot_launch):
            self._stop_weight_cache_daemon()
            return False

        target_sig = self._compute_weight_cache_sig(boot_launch)
        sock_prefix = f"/tmp/orsi_wc_{self.port}_{abs(hash(str(self.run_dir))) % 100000}"
        self._weight_cache_sock_prefix = sock_prefix
        sock_tpl = sock_prefix + "_{device_uuid}.sock"
        ready_tpl = sock_prefix + "_{device_uuid}.ready"

        live_procs = [p for p in getattr(self, "_weight_cache_procs", []) if p is not None and p.poll() is None]
        if self._weight_cache_sig == target_sig and live_procs and len(live_procs) == len(self._weight_cache_procs):
            base_env["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"] = sock_tpl
            base_env["SGLANG_WEIGHT_CACHE_READY_TEMPLATE"] = ready_tpl
            return True

        # Topology changed or first spawn: tear down any old daemon first so zero stale HBM remains allocated!
        self._stop_weight_cache_daemon()

        tp_sz = max(1, int(boot_launch.get("tp_size") or 1))
        dp_sz = max(1, int(boot_launch.get("dp_size") or 1))
        pp_sz = max(1, int(boot_launch.get("pp_size") or 1))
        ep_sz = max(1, int(boot_launch.get("ep_size") or 1))
        total_ranks = tp_sz * dp_sz * pp_sz
        if total_ranks > self.gpu_count:
            return False

        # Isolation: strip OPEN_RSI_V12_CMD_DIR so mid-run `stop_server(keep_weight_cache=True)` keeps weights resident!
        wc_env = dict(base_env)
        wc_env.pop("OPEN_RSI_V12_CMD_DIR", None)
        wc_env["OPEN_RSI_V12_HOT_HOOK"] = "0"
        wc_env["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"] = sock_tpl
        wc_env["SGLANG_WEIGHT_CACHE_READY_TEMPLATE"] = ready_tpl
        base_env["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"] = sock_tpl
        base_env["SGLANG_WEIGHT_CACHE_READY_TEMPLATE"] = ready_tpl

        for stale_p in glob.glob(sock_prefix + "_*"):
            with contextlib.suppress(OSError):
                pathlib.Path(stale_p).unlink()

        common_flags: List[str] = [
            "--model-path", str(self.model_path),
            "--tp-size", str(tp_sz),
            "--pp-size", str(pp_sz),
            "--dp-size", str(dp_sz),
            "--ep-size", str(ep_sz),
            "--force",
        ]
        if boot_launch.get("trust_remote_code", True):
            common_flags.append("--trust-remote-code")
        for opt_k in ("quantization", "dtype", "moe_a2a_backend", "moe_runner_backend"):
            if boot_launch.get(opt_k) is not None:
                common_flags.extend(["--" + opt_k.replace("_", "-"), str(boot_launch[opt_k])])
        for bool_k in ("enable_dp_attention", "enable_dp_lm_head", "weight_loader_prefetch_checkpoints"):
            if boot_launch.get(bool_k):
                common_flags.append("--" + bool_k.replace("_", "-"))

        spawned: List[subprocess.Popen[Any]] = []
        ts = int(time.time())
        try:
            groups = 1 if boot_launch.get("enable_dp_attention") else dp_sz
            step_gpus = tp_sz * pp_sz
            for g_idx in range(groups):
                base_gpu = g_idx * step_gpus
                cmd_argv = [
                    self.python_bin, "-m", "sglang.srt.weight_cache.daemon",
                    *common_flags,
                    "--base-gpu-id", str(base_gpu),
                ]
                wc_log = (self.run_dir / f"weight-cache-g{g_idx}-{ts}.log").open("w", encoding="utf-8")
                p = subprocess.Popen(
                    cmd_argv,
                    cwd=str(self.engine_dir),
                    env=wc_env,
                    stdin=subprocess.DEVNULL,
                    stdout=wc_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                wc_log.close()
                spawned.append(p)

            expected_ready = groups * step_gpus
            deadline = time.monotonic() + 240.0
            while time.monotonic() < deadline:
                if self._stop_requested.is_set():
                    raise InterruptedError("Weight cache daemon startup cancelled")
                if any(p.poll() is not None for p in spawned):
                    break
                ready_files = glob.glob(sock_prefix + "_*.ready")
                if len(ready_files) >= expected_ready:
                    self._weight_cache_procs = spawned
                    self._weight_cache_sig = target_sig
                    return True
                time.sleep(0.20)
        except Exception:
            pass

        for p in spawned:
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(p.pid, signal.SIGKILL)
        for stale_p in glob.glob(sock_prefix + "_*"):
            with contextlib.suppress(OSError):
                pathlib.Path(stale_p).unlink()
        return False

    def start_or_restart_server(self) -> None:
        if self._stop_requested.is_set():raise InterruptedError('Engine startup cancelled')
        boot_preview = dict(self.launch_cfg)
        prev_wc_sig = getattr(self, "_weight_cache_sig", None)
        keep_wc = bool(
            prev_wc_sig is not None
            and prev_wc_sig == self._compute_weight_cache_sig(boot_preview)
        )
        if keep_wc:
            self.stop_server(keep_weight_cache=True)
        else:
            self.stop_server()
        t_boot = time.monotonic()
        self._generation_id=secrets.token_hex(16)
        self._vllm_control_token=secrets.token_hex(32)
        env = self.build_env()
        ts = int(time.time())
        self._active_log_paths = []
        # Reserve a native launch-time buffer envelope, then restore the actual
        # scheduling budget before any inference/measurement. Never resize a
        # symmetric P2P allocation underneath an already-captured graph.
        boot_launch = dict(self.launch_cfg)
        if not self.decode_host and "weight_cache_mode" not in boot_launch:
            if self._ensure_weight_cache_daemon(boot_launch, env):
                boot_launch["weight_cache_mode"] = "client"
                schema = getattr(self, "_cli_schema_cache", None) or {}
                if (not schema or "skip_server_warmup" in schema) and "skip_server_warmup" not in boot_launch:
                    boot_launch["skip_server_warmup"] = True
        active_prefill = {**self.launch_cfg, **(self.prefill_overrides if self.decode_host else {})}
        original_prefill = {k:active_prefill[k] for k in ('chunked_prefill_size','max_prefill_tokens') if k in active_prefill}
        reserve = self.engine_kind == 'sglang' and len(original_prefill) == 2 and all(isinstance(v,int) and v>0 for v in original_prefill.values())
        reserve = reserve and self.resident_prefill_capacity > max(original_prefill.values())
        if reserve:
            boot_launch.update(chunked_prefill_size=self.resident_prefill_capacity, max_prefill_tokens=self.resident_prefill_capacity)

        def restore_prefill_budget():
            if not reserve:
                return
            # Materialize lazy buffers before restoring the logical budget.
            # This request is outside every quality/performance window.
            self._infer_one(text="Reply with yes.", max_new_tokens=1, return_logprob=False, timeout=120)
            ok_caps, caps = self._send_hook_cmd({'action':'ping'}, timeout=15)
            if not ok_caps:
                raise RuntimeError('Capacity prewarm lost worker identity')
            command={'action':'hot_sched', 'prefill_updates' if self.decode_host else 'updates':original_prefill}
            ok, detail=self._send_hook_cmd(command,timeout=15)
            if not ok:
                raise RuntimeError(f'Cannot restore scheduling budget after native capacity reservation: {detail}')
            ok,detail=self._send_hook_cmd({'action':'commit'},timeout=15)
            if not ok:
                raise RuntimeError(f'Capacity transaction was not committed: {detail}')
            (self.run_dir/'resident_envelope.json').write_text(json.dumps({'reserved_rows':self.resident_prefill_capacity,
                'observed_buffer_rows':caps.get('resident_buffer_rows',{}),
                'active_prefill_budget':original_prefill,'checkpoint_modified':False},indent=2))

        if not self.decode_host:
            master_host_bind = "0.0.0.0" if self.peer_hosts else "127.0.0.1"
            if self.peer_hosts and self.engine_kind == "vllm":
                tp_sz = max(1, int(boot_launch.get("tensor_parallel_size") or self.gpu_count))
                pp_sz = max(1, int(boot_launch.get("pipeline_parallel_size") or 1))
                n_nodes = 1 + len(self.peer_hosts)
                rpc_port = int(boot_launch.get("data_parallel_rpc_port") or 29880)
                if tp_sz * pp_sz <= self.gpu_count:
                    dp_local = max(1, self.gpu_count // (tp_sz * pp_sz))
                    dp_total = dp_local * n_nodes
                    boot_launch["tensor_parallel_size"] = tp_sz
                    boot_launch["data_parallel_size"] = dp_total
                    boot_launch["data_parallel_size_local"] = dp_local
                    boot_launch["data_parallel_address"] = self.master_ip
                    boot_launch["data_parallel_rpc_port"] = rpc_port
                    self.launch_cfg["tensor_parallel_size"] = tp_sz
                    self.launch_cfg["data_parallel_size"] = dp_total
                    self.launch_cfg["data_parallel_size_local"] = dp_local

                    peer_env_sub = {
                        k: v for k, v in env.items()
                        if k.startswith((
                            "PYTHONPATH", "OPEN_RSI_", "VLLM_", "ASCEND_", "HCCL_", "GLOO_", "TP_", "PYTORCH_",
                            "OMP_", "RAYON_", "TASK_QUEUE_", "RSI_", "TRITON_", "TORCH_", "TORCHINDUCTOR_",
                            "HF_", "TRANSFORMERS_", "NO_PROXY", "no_proxy", "LD_LIBRARY_PATH", "LD_PRELOAD", "PATH",
                        ))
                    }

                    def _spawn_headless_peer(idx_and_host: Tuple[int, str]) -> None:
                        p_idx, p_host = idx_and_host
                        peer_cfg = dict(boot_launch)
                        peer_cfg["data_parallel_start_rank"] = p_idx * dp_local
                        peer_argv = [*self._launch_module_args(), "--headless", *self._dict_to_cli_flags(peer_cfg)]
                        peer_log = self.run_dir / f"peer-{p_idx}-{p_host}-{ts}.log"
                        spawner_py = (
                            "import fcntl, os, pathlib, socket, struct, subprocess\n"
                            f"pathlib.Path({str(self.run_dir)!r}).mkdir(parents=True, exist_ok=True)\n"
                            f"e = os.environ.copy(); e.update({peer_env_sub!r})\n"
                            f"e['VLLM_HOST_IP'] = {p_host!r}; e['HCCL_IF_IP'] = {p_host!r}\n"
                            "for ifn in sorted(os.listdir('/sys/class/net')):\n"
                            "    if ifn == 'lo': continue\n"
                            "    try:\n"
                            "        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
                            "        ip = socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack('256s', ifn[:15].encode()))[20:24])\n"
                            "        s.close()\n"
                            f"        if ip == {p_host!r}:\n"
                            "            for k in ('GLOO_SOCKET_IFNAME', 'TP_SOCKET_IFNAME', 'HCCL_SOCKET_IFNAME'): e[k] = ifn\n"
                            "            break\n"
                            "    except Exception: pass\n"
                            "if os.path.isfile('/host-lib64/libhrn5-rdmav34.so') and '/host-lib64/libhrn5-rdmav34.so' not in e.get('LD_PRELOAD', ''):\n"
                            "    e['LD_PRELOAD'] = '/host-lib64/libhrn5-rdmav34.so' + (':' + e['LD_PRELOAD'] if e.get('LD_PRELOAD') else '')\n"
                            f"lf = open({str(peer_log)!r}, 'w', encoding='utf-8')\n"
                            f"p = subprocess.Popen({peer_argv!r}, cwd={str(self.engine_dir)!r}, env=e, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
                            "lf.close()\n"
                            f"pathlib.Path({str(self.run_dir / f'peer_{p_idx}_worker.pid')!r}).write_text(str(p.pid))\n"
                        )
                        r_p = self._run_peer_ssh(p_host, f"{shlex.quote(self.python_bin)} -c {shlex.quote(spawner_py)}", timeout=25.0)
                        if r_p.returncode != 0:
                            raise RuntimeError(f"Failed launching headless vLLM DP peer #{p_idx} on {p_host}: {r_p.stderr or r_p.stdout}")

                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.peer_hosts)) as pool:
                        for fut in [pool.submit(_spawn_headless_peer, (i + 1, h)) for i, h in enumerate(self.peer_hosts)]:
                            fut.result()
                else:
                    # Multi-node TP across `n_nodes` (`TP = gpu_count * n_nodes`, e.g. TP=16 across 4x4 NPUs)
                    boot_launch["nnodes"] = n_nodes
                    boot_launch["node_rank"] = 0
                    boot_launch["master_addr"] = self.master_ip
                    boot_launch["master_port"] = int(boot_launch.get("master_port") or 29680)
                    peer_env_sub = {
                        k: v for k, v in env.items()
                        if k.startswith((
                            "PYTHONPATH", "OPEN_RSI_", "VLLM_", "ASCEND_", "HCCL_", "GLOO_", "TP_", "PYTORCH_",
                            "OMP_", "RAYON_", "TASK_QUEUE_", "RSI_", "TRITON_", "TORCH_", "TORCHINDUCTOR_",
                            "HF_", "TRANSFORMERS_", "NO_PROXY", "no_proxy", "LD_LIBRARY_PATH", "LD_PRELOAD", "PATH",
                        ))
                    }

                    def _spawn_tp_peer(idx_and_host: Tuple[int, str]) -> None:
                        p_idx, p_host = idx_and_host
                        peer_cfg = dict(boot_launch)
                        peer_cfg["node_rank"] = p_idx
                        peer_argv = [*self._launch_module_args(), "--headless", *self._dict_to_cli_flags(peer_cfg)]
                        peer_log = self.run_dir / f"peer-tp-{p_idx}-{p_host}-{ts}.log"
                        spawner_py = (
                            "import os, pathlib, subprocess\n"
                            f"pathlib.Path({str(self.run_dir)!r}).mkdir(parents=True, exist_ok=True)\n"
                            f"e = os.environ.copy(); e.update({peer_env_sub!r})\n"
                            f"e['VLLM_HOST_IP'] = {p_host!r}; e['HCCL_IF_IP'] = {p_host!r}\n"
                            f"lf = open({str(peer_log)!r}, 'w', encoding='utf-8')\n"
                            f"p = subprocess.Popen({peer_argv!r}, cwd={str(self.engine_dir)!r}, env=e, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
                            "lf.close()\n"
                        )
                        r_p = self._run_peer_ssh(p_host, f"{shlex.quote(self.python_bin)} -c {shlex.quote(spawner_py)}", timeout=25.0)
                        if r_p.returncode != 0:
                            raise RuntimeError(f"Failed launching headless vLLM TP peer #{p_idx} on {p_host}: {r_p.stderr or r_p.stdout}")

                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.peer_hosts)) as pool:
                        for fut in [pool.submit(_spawn_tp_peer, (i + 1, h)) for i, h in enumerate(self.peer_hosts)]:
                            fut.result()

            argv = [*self._launch_module_args(), "--host", master_host_bind, "--port", str(self.port), *self._dict_to_cli_flags(boot_launch)]
            log_path = self.run_dir / f"engine-{ts}.log"
            self._active_log_paths = [log_path]
            log_f = log_path.open("w", encoding="utf-8")
            self.proc = subprocess.Popen(
                argv, cwd=str(self.engine_dir), env=env, stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True
            )
            log_f.close()
            is_vllm_boot = (self.engine_kind == "vllm")
            has_spec_or_cg = bool(
                boot_launch.get("speculative_algorithm")
                or boot_launch.get("speculative_config")
                or (not boot_launch.get("disable_cuda_graph") and not boot_launch.get("disable_decode_cuda_graph"))
            )
            extra_headroom = 150.0 if has_spec_or_cg else 45.0
            max_boot_timeout_s = max(540.0, float(os.environ.get("REDRSI_MAX_BOOT_TIMEOUT_S", "1200") or "1200"))
            heavy_compile = _has_heavy_compile_config(boot_launch)
            boot_timeout_s = (
                max(
                    260.0 if (self.peer_hosts or is_vllm_boot or has_spec_or_cg) else 150.0,
                    min(
                        max_boot_timeout_s if heavy_compile else 540.0,
                        self.baseline_startup_sec * (1.65 if (self.peer_hosts or is_vllm_boot) else 1.45) + extra_headroom,
                    ),
                )
                if self.baseline_startup_sec > 0.0
                else max(900.0, max_boot_timeout_s if heavy_compile else 900.0)
            )
            if heavy_compile:
                boot_timeout_s = max(boot_timeout_s, max_boot_timeout_s)
            hard_cap_s = max(0.0, float(os.environ.get("REDRSI_HARD_BOOT_CAP_S", "0") or "0"))
            stall_timeout_s = max(30.0, float(os.environ.get("REDRSI_STARTUP_STALL_TIMEOUT_S", "300")))
            deadline = time.monotonic() + boot_timeout_s
            last_log_sz = -1
            last_log_growth_ts = time.monotonic()
            while True:
                now_ts = time.monotonic()
                proc_pid = getattr(self.proc, "pid", None) if self.proc is not None else None
                compiler_alive = _has_active_compile_descendant(proc_pid)
                if now_ts >= deadline:
                    within_cap = (hard_cap_s <= 0.0) or ((now_ts - t_boot) < hard_cap_s)
                    making_progress = ((now_ts - last_log_growth_ts) < stall_timeout_s) or compiler_alive
                    if within_cap and making_progress:
                        deadline = now_ts + 60.0
                    else:
                        break
                if self._stop_requested.is_set():raise InterruptedError('Engine startup cancelled')
                try:
                    cur_sz = log_path.stat().st_size if log_path.is_file() else 0
                except OSError:
                    cur_sz = 0
                if cur_sz != last_log_sz:
                    last_log_sz = cur_sz
                    last_log_growth_ts = time.monotonic()
                elif self.baseline_startup_sec > 0.0:
                    if (time.monotonic() - t_boot) > 45.0 and (time.monotonic() - last_log_growth_ts) > stall_timeout_s and not compiler_alive:
                        self.stop_server()
                        raise RuntimeError(f"Engine startup stalled (0 bytes log output for {int(stall_timeout_s)}s; fast-aborted instead of waiting {int(boot_timeout_s)}s)")
                from redrsi_serve.diagnostics import terminal_startup_failure
                fatal=terminal_startup_failure(log_path)
                if fatal:
                    if boot_launch.get("weight_cache_mode") == "client" and any(t in str(fatal) for t in ("WeightCache", "IpcModelLoader")):
                        self._ipc_weight_cache_blacklisted = True
                        self.stop_server(keep_weight_cache=False)
                        return self.start_or_restart_server()
                    raise RuntimeError(f'Terminal worker failure during startup: {fatal}')
                if self.proc.poll() is not None:
                    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
                    if boot_launch.get("weight_cache_mode") == "client" and any(t in log_txt for t in ("WeightCacheModelLoader", "IpcModelLoader")):
                        self._ipc_weight_cache_blacklisted = True
                        self.stop_server(keep_weight_cache=False)
                        return self.start_or_restart_server()
                    err_lines = [ln.strip() for ln in log_txt.splitlines() if any(k in ln for k in ("Error:", "Exception:", "AssertionError", "ValueError:"))]
                    raise RuntimeError(f"Engine exited during startup: {err_lines[-1] if err_lines else log_txt[-400:].strip()}")
                try:
                    _resolve_engine_hook('_http_json', _http_json)(self.port, "/health", timeout=3.0)
                    if getattr(self, "disable_hot_runtime", False):
                        self._hook_supported = False
                    elif self.engine_kind == "sglang":
                        ok, info = self._send_hook_cmd({"action": "ping"}, timeout=5.0)
                        self._hook_supported = bool(ok and info.get("hook_active") and info.get("run_dir") == str(self.run_dir))
                        self._hook_supported = self._hook_supported and info.get('generation')==self._generation_id
                        if not self._hook_supported:
                            raise RuntimeError("Health response did not identify this run's resident workers")
                    elif self._vllm_control_enabled:
                        self._verify_vllm_workers()
                    restore_prefill_budget()
                    self._server_dirty = False
                    if self.baseline_startup_sec <= 0.0:
                        self.baseline_startup_sec = round(time.monotonic() - t_boot, 2)
                    return
                except Exception:
                    pass
                time.sleep(0.25)
            if getattr(self, "_weight_cache_sig", None) is not None:
                self.stop_server(keep_weight_cache=True)
            else:
                self.stop_server()
            tail_note = ""
            try:
                non_empty = [ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                if non_empty:
                    tail_note = f" | last_log={' // '.join(non_empty[-2:])[:240]}"
            except OSError:
                pass
            raise RuntimeError(f"Engine startup timed out after {int(time.monotonic() - t_boot)}s{tail_note}")

        # --- 2-Node Orchestration: Either 1P1D PD-Disaggregated OR Symmetric 2-Node Data-Parallel Pool (`dp_pool`) ---
        disagg_raw = str(self.launch_cfg.get("disaggregation_mode") or "").strip().lower()
        use_dp_pool = disagg_raw in ("dp_pool", "null", "none", "disabled", "symmetric")
        ib_devs = _detect_rdma_ib_devices()
        p_merged = {**boot_launch, **self.prefill_overrides}
        if reserve:
            original_prefill.update({k:v for k,v in self.prefill_overrides.items() if k in original_prefill})
            p_merged.update(chunked_prefill_size=self.resident_prefill_capacity, max_prefill_tokens=self.resident_prefill_capacity)
        d_merged = {**self.launch_cfg, **self.decode_overrides}
        if use_dp_pool:
            p_cfg = {k: v for k, v in p_merged.items() if not k.startswith("_") and not k.startswith("disagg")}
            d_cfg = {k: v for k, v in d_merged.items() if not k.startswith("_") and not k.startswith("disagg")}
        else:
            p_cfg = {k: v for k, v in p_merged.items() if not k.startswith("_") and k not in _DECODE_ONLY_KEYS}
            p_cfg.update({
                "disaggregation_mode": "prefill",
                "disaggregation_transfer_backend": "mooncake",
                "disaggregation_bootstrap_port": self.bootstrap_port,
                "disaggregation_ib_device": ib_devs,
            })
            d_cfg = {k: v for k, v in d_merged.items() if not k.startswith("_") and k not in _PREFILL_ONLY_KEYS}
            d_cfg.update({
                "disaggregation_mode": "decode",
                "disaggregation_transfer_backend": "mooncake",
                "disaggregation_ib_device": ib_devs,
            })

        # 1. Start Decode (`D`) remotely on `decode_host` with `close_fds=True` so SSH returns in <0.05s!
        d_argv = [*self._launch_module_args(), "--host", "0.0.0.0", "--port", str(self.decode_port), *self._dict_to_cli_flags(d_cfg)]
        d_log = self.run_dir / f"decode-{ts}.log"
        self._active_decode_log = d_log
        d_env_sub = {
            k: v
            for k, v in env.items()
            if k.startswith(("PYTHONPATH", "OPEN_RSI_", "SGLANG_", "FLASHINFER_", "NCCL_", "HF_", "TRANSFORMERS_", "TRITON_", "TORCH_", "NO_PROXY", "no_proxy", "LD_LIBRARY_PATH"))
        }
        spawner_py = (
            "import os, pathlib, subprocess\n"
            f"pathlib.Path({str(self.run_dir)!r}).mkdir(parents=True, exist_ok=True)\n"
            f"e = os.environ.copy(); e.update({d_env_sub!r})\n"
            f"lf = open({str(d_log)!r}, 'w', encoding='utf-8')\n"
            f"p = subprocess.Popen({d_argv!r}, cwd={str(self.engine_dir)!r}, env=e, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
            "lf.close()\n"
            f"pathlib.Path({str(self.run_dir / 'decode_worker.pid')!r}).write_text(str(p.pid))\n"
        )
        r_d = self._run_decode_ssh(f"{shlex.quote(self.python_bin)} -c {shlex.quote(spawner_py)}", timeout=20.0)
        if r_d.returncode != 0:
            raise RuntimeError(f"Failed launching Decode server on {self.decode_host}: {r_d.stderr or r_d.stdout}")

        # 2. Start Prefill (`P`) locally on `master` simultaneously!
        p_argv = [*self._launch_module_args(), "--host", "0.0.0.0", "--port", str(self.prefill_port), *self._dict_to_cli_flags(p_cfg)]
        p_log = self.run_dir / f"prefill-{ts}.log"
        self._active_log_paths = [p_log]
        p_log_f = p_log.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            p_argv, cwd=str(self.engine_dir), env=env, stdin=subprocess.DEVNULL, stdout=p_log_f, stderr=subprocess.STDOUT, start_new_session=True
        )
        p_log_f.close()

        # 3. Wait for both Prefill (`127.0.0.1:9988`) and Decode (`decode_host:9999`) to become healthy in parallel
        pd_boot_timeout_s = (
            max(180.0, min(360.0, self.baseline_startup_sec * 1.35 + 30.0))
            if self.baseline_startup_sec > 0.0
            else 900.0
        )
        deadline = time.monotonic() + pd_boot_timeout_s
        p_ready, d_ready = False, False
        while time.monotonic() < deadline and not (p_ready and d_ready):
            if self._stop_requested.is_set():raise InterruptedError('PD startup cancelled')
            if self.proc.poll() is not None:
                log_txt = p_log.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"Prefill server exited during startup: {log_txt[-450:].strip()}")
            if not p_ready:
                with contextlib.suppress(Exception):
                    _resolve_engine_hook('_http_json', _http_json)(self.prefill_port, "/health", timeout=3.0, host="127.0.0.1")
                    p_ready = True
            if not d_ready:
                with contextlib.suppress(Exception):
                    _resolve_engine_hook('_http_json', _http_json)(self.decode_port, "/health", timeout=3.0, host=self.decode_host)
                    d_ready = True
            if p_ready and d_ready and not getattr(self, "disable_hot_runtime", False):
                # /health can belong to a prior deployment still draining.
                # Both rank groups must acknowledge a command from this run directory.
                try:
                    ok_owned, owned_info = self._send_hook_cmd({"action": "ping"}, timeout=5.0)
                    if not ok_owned or owned_info.get("run_dir") != str(self.run_dir) or owned_info.get('generation')!=self._generation_id:
                        p_ready, d_ready = False, False
                except Exception:
                    p_ready, d_ready = False, False
            if not (p_ready and d_ready):
                time.sleep(2.5)

        if not (p_ready and d_ready):
            d_tail = self._run_decode_ssh(f"tail -n 25 {shlex.quote(str(d_log))} 2>/dev/null || true", timeout=10.0).stdout
            self.stop_server()
            raise RuntimeError(f"1P1D startup timed out (P={p_ready}, D={d_ready}). Decode log tail: {d_tail[-300:]}")
        # 4. Launch `sglang_router` on `master:self.port` uniting the 2 nodes (either Symmetric DP-Pool or 1P1D)
        r_help = ""
        with contextlib.suppress(Exception):
            r_help = subprocess.run([self.python_bin, "-m", "sglang_router.launch_router", "--help"], capture_output=True, text=True, timeout=8).stdout or ""
        retry_flags = ["--disable-retries"] if "--disable-retries" in r_help else (["--retry-max-retries", "0"] if "--retry-max-retries" in r_help else [])
        if use_dp_pool:
            router_argv = [
                self.python_bin, "-m", "sglang_router.launch_router",
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "--worker-urls", f"http://{self.master_ip}:{self.prefill_port}", f"http://{self.decode_host}:{self.decode_port}",
                "--policy", "power_of_two" if "power_of_two" in r_help else "round_robin",
                *retry_flags,
                "--log-level", "warn",
            ]
        else:
            router_argv = [
                self.python_bin, "-m", "sglang_router.launch_router",
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "--pd-disaggregation",
                "--policy", "round_robin",
                "--prefill-policy", "round_robin",
                "--decode-policy", "round_robin",
                "--prefill", f"http://{self.master_ip}:{self.prefill_port}", str(self.bootstrap_port),
                "--decode", f"http://{self.decode_host}:{self.decode_port}",
                *retry_flags,
                "--log-level", "warn",
            ]
        r_log = (self.run_dir / f"router-{ts}.log").open("w", encoding="utf-8")
        self.router_proc = subprocess.Popen(
            router_argv, cwd=str(self.engine_dir), env=env, stdin=subprocess.DEVNULL, stdout=r_log, stderr=subprocess.STDOUT, start_new_session=True
        )
        r_log.close()
        r_deadline = time.monotonic() + 60.0
        while time.monotonic() < r_deadline:
            if self._stop_requested.is_set():raise InterruptedError('Router startup cancelled')
            if self.router_proc.poll() is not None:
                raise RuntimeError("sglang_router exited unexpectedly")
            with contextlib.suppress(Exception):
                _resolve_engine_hook('_http_json', _http_json)(self.port, "/health", timeout=2.0)
                if getattr(self, "disable_hot_runtime", False):
                    self._hook_supported = False
                else:
                    ok_h, _ = self._send_hook_cmd({"action": "ping"}, timeout=8.0)
                    self._hook_supported = bool(ok_h)
                    if not ok_h:
                        raise RuntimeError('Router readiness requires both owned worker groups')
                restore_prefill_budget()
                self._server_dirty = False
                if self.baseline_startup_sec <= 0.0:
                    self.baseline_startup_sec = round(time.monotonic() - t_boot, 2)
                return
            time.sleep(0.3)
        self.stop_server()
        raise RuntimeError("sglang_router startup timed out")

    def stop_server(self, *, keep_weight_cache: bool = False) -> None:
        if not keep_weight_cache:
            self._stop_weight_cache_daemon()
        # Snapshot descendants before signaling their parents; worker process
        # titles may have erased the inherited environment marker.
        local_owned = owned_processes(self.run_dir)
        for attr in ("router_proc", "proc"):
            p: Optional[subprocess.Popen[Any]] = getattr(self, attr, None)
            if p is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGTERM)
                for _ in range(8):
                    if p.poll() is not None:
                        break
                    time.sleep(0.15)
                if p.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(p.pid, signal.SIGKILL)
                setattr(self, attr, None)

        terminate_owned(self.run_dir, identities=local_owned)
        # Reap orphaned /dev/shm segments (e.g. torch_*, psm_*, engram_*, vllm_*) left by killed EngineCore workers
        shm_root = pathlib.Path("/dev/shm")
        if shm_root.is_dir():
            open_shm = set()
            for fd_p in glob.glob("/proc/[0-9]*/fd/*"):
                with contextlib.suppress(OSError):
                    tgt = os.readlink(fd_p)
                    if tgt.startswith("/dev/shm/"):
                        open_shm.add(tgt)
            for item in shm_root.iterdir():
                if str(item) in open_shm:
                    continue
                if any(item.name.startswith(pfx) for pfx in ("torch_", "psm_", "engram", "vllm", "nccl", "hccl")):
                    with contextlib.suppress(OSError):
                        if item.is_dir():
                            shutil.rmtree(item, ignore_errors=True)
                        else:
                            item.unlink()

        remote_targets = list(self.peer_hosts) if self.peer_hosts else ([self.decode_host] if self.decode_host else [])
        if remote_targets:
            cleanup = (pathlib.Path(__file__).resolve().parents[1] / "process_ownership.py").read_text()
            cleanup += (
                f"\nterminate_owned({str(self.run_dir)!r})\n"
                "import glob, os, pathlib, shutil\n"
                "sr = pathlib.Path('/dev/shm')\n"
                "if sr.is_dir():\n"
                "    op = set()\n"
                "    for fp in glob.glob('/proc/[0-9]*/fd/*'):\n"
                "        try:\n"
                "            t = os.readlink(fp)\n"
                "            if t.startswith('/dev/shm/'): op.add(t)\n"
                "        except OSError: pass\n"
                "    for it in sr.iterdir():\n"
                "        if str(it) in op: continue\n"
                "        if any(it.name.startswith(px) for px in ('torch_', 'psm_', 'engram', 'vllm', 'nccl', 'hccl')):\n"
                "            try:\n"
                "                if it.is_dir(): shutil.rmtree(it, ignore_errors=True)\n"
                "                else: it.unlink()\n"
                "            except OSError: pass\n"
            )
            def _clean_peer(h: str) -> None:
                with contextlib.suppress(Exception):
                    self._run_peer_ssh(h, f"{shlex.quote(self.python_bin)} -c {shlex.quote(cleanup)}", timeout=15.0)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(remote_targets)) as pool:
                list(pool.map(_clean_peer, remote_targets))
        time.sleep(0.3)

    def diagnostic_files(self):
        files={p.name:str(p) for p in getattr(self,'_active_log_paths',[]) if p.is_file()}
        files.update({'hook_site/'+p.name:str(p) for p in self.hook_dir.glob('*.py')})
        return files

    def failure_diagnostics(self) -> Dict[str, Any]:
        """Current-generation errors and exact source, without stale-run log mixing."""
        logs = {}
        for p in getattr(self, "_active_log_paths", []):
            if p.is_file():
                logs[p.name] = summarize_log(p)
        if self.decode_host and getattr(self, "_active_decode_log", None):
            with contextlib.suppress(Exception):
                p = self._active_decode_log
                logs["decode:" + p.name] = self._run_decode_ssh(f"tail -c 10000 {shlex.quote(str(p))}", timeout=8).stdout
        frames = []
        for path, ln in re.findall(r'File "([^"]+\.py)", line (\d+)', "\n".join(logs.values())):
            fp = pathlib.Path(path).resolve()
            if self.engine_dir.resolve() not in fp.parents or not fp.is_file():
                continue
            lines = fp.read_text(errors="replace").splitlines()
            line = int(ln)
            frames.append({"path": str(fp.relative_to(self.engine_dir.resolve())), "line": line,
                           "source": "\n".join(lines[max(0, line-5):line+5])})
        resources = {}
        if self.accelerator_profile.get("vendor") == "nvidia":
            with contextlib.suppress(Exception):
                r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=3)
                resources["compute_processes"] = r.stdout[:3000]
        return {"logs": logs, "source_frames": frames[:6]+frames[-6:], "resources": resources,
                "diagnostic_files":self.diagnostic_files()}

    # ------------------------------------------------- Dual-Protocol Inference
