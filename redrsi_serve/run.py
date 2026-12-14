"""Unified Terminal-Only Entrypoint (`run.py`) for RedRSI-Serve Multi-Agent Infra-RSI System.

Zero external pip dependencies:
- `./redrsi-serve start --model ... [--decode-host ...]` starts the detached daemon & attaches the Terminal Kanban TUI (or runs headless with `--daemon`).
- `./redrsi-serve gui [--once]` renders the live Terminal ANSI Kanban dashboard.
- `./redrsi-serve add-agent --role ...` hot-plugs a new specialist agent via `control_inbox.jsonl`.
- `./redrsi-serve stop` gracefully shuts down the daemon and all local + peer worker processes.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.bootstrap import initialize_with_recovery
from redrsi_serve.engine import ResidentSGLangEngine, _resolve_serving_python
from redrsi_serve.gui import append_control_command, main as gui_main, resolve_board_file
from redrsi_serve.scheduler_and_agents import (
    AGENT_TEAM_SPECS,
    AgentTeamManager,
    CentralGPUScheduler,
    OpenAICompatibleLLMClient,
    load_dotenv_if_present,
)
from redrsi_serve.skills_kb import RoleSkillsAndKnowledgeBase, compute_scenario_id
from redrsi_serve.process_ownership import enable_child_subreaper, reap_zombie_children
from redrsi_serve.workflow_evolution import WorkflowAndFleetEvolver


def _update_latest_symlink(run_dir: pathlib.Path) -> None:
    for link_parent in (run_dir.parent, pathlib.Path(__file__).resolve().parents[1] / "runs"):
        try:
            link_parent.mkdir(parents=True, exist_ok=True)
            link_p = link_parent / "latest"
            if link_p.is_symlink() or link_p.exists():
                link_p.unlink()
            link_p.symlink_to(run_dir)
        except OSError:
            pass


def _run_controller_foreground(args: argparse.Namespace, run_dir: pathlib.Path) -> int:
    enable_child_subreaper()
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    load_dotenv_if_present([pathlib.Path.cwd(), repo_root])

    llm = OpenAICompatibleLLMClient()
    model_path = pathlib.Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    resuming = bool(args.resume_dir)
    # Lifetime ownership is an OS lease, not a stale PID file. All physical
    # accelerators on this pod are currently managed as one evaluation target.
    owner_lock = open("/tmp/redrsi-serve-accelerator.lock", "a+")
    os.set_inheritable(owner_lock.fileno(), False)
    try:
        fcntl.flock(owner_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        owner_lock.close()
        raise RuntimeError("Another RedRSI-Serve controller owns this pod's accelerators")
    run_dir.mkdir(parents=True, exist_ok=True)
    llm.audit_dir = run_dir / "llm_calls"
    (run_dir / "daemon.pid").write_text(str(os.getpid()), encoding="utf-8")
    _update_latest_symlink(run_dir)

    init_overrides: Dict[str, Any] = json.loads(args.launch_json) if args.launch_json else {}
    src_arg = pathlib.Path(args.engine_src) if args.engine_src and args.engine_src != "auto" else pathlib.Path("auto")
    is_non_rsi_control = args.agent_mode in ("direct", "serial")
    is_bare_direct = args.agent_mode == "direct"
    engine = ResidentSGLangEngine(
        run_dir=run_dir,
        model_path=model_path,
        source_engine_dir=src_arg,
        python_bin=args.python_bin,
        port=args.port,
        speed_requests=args.speed_requests,
        speed_concurrency=args.speed_concurrency,
        speed_input_len=args.speed_input_len,
        speed_output_len=args.speed_output_len,
        engine_kind=args.engine_kind,
        custom_launch_cmd=args.launch_cmd,
        initial_launch_overrides=init_overrides,
        decode_host=args.decode_host,
        peer_hosts=getattr(args, "peer_hosts", ""),
        ssh_port=args.ssh_port,
        reference_pack=args.reference_pack,
        resident_prefill_capacity=0 if is_non_rsi_control else args.resident_prefill_capacity,
        profile_python_stacks=False if is_bare_direct else args.profile_python_stacks,
        workload_mode=args.workload_mode,
        weight_resident_only=False if is_non_rsi_control else bool(getattr(args, "weight_resident_only", False)),
        minimal_baseline=bool(getattr(args, "minimal_baseline", False)),
        shared_prefix_tokens=int(getattr(args, "shared_prefix_tokens", 0)),
        input_len_buckets=str(getattr(args, "input_len_buckets", "")),
        agent_session_spec=str(getattr(args, "agent_session_spec", "") or ""),
        disable_hot_runtime=(
            is_non_rsi_control
            or (
                os.environ["REDRSI_FORCE_COLD_RESTART"].strip() == "1"
                if "REDRSI_FORCE_COLD_RESTART" in os.environ
                else os.path.exists("/dev/davinci_manager")
            )
        ),
        skip_runtime_profiling=is_bare_direct,
    )
    if args.engine_env_json:
        engine.env_overrides = {
            str(k): str(v) for k, v in json.loads(args.engine_env_json).items()
        }
    eff_tp = engine.total_accelerators
    board = SharedOptimizationBoard(
        run_dir=run_dir,
        model_name=model_path.name,
        gpu_name=engine.gpu_name,
        tp_size=eff_tp,
        sol_stop_ratio=args.sol_stop_ratio,
        max_consecutive_no_gain=args.max_no_gain,
    )
    board.topology_summary = engine.topology_summary
    board.engine_internal_only = bool(getattr(args, "engine_internal_only", False))
    restored = board.restore_from_existing() if resuming else False
    if getattr(args, "engine_internal_only", False):
        board.engine_internal_only = True

    scenario_id = compute_scenario_id(
        engine_kind=engine.engine_kind,
        model_name=model_path.name,
        accelerator_name=engine.topology_summary,
        tp_size=eff_tp,
    )
    skills_kb = RoleSkillsAndKnowledgeBase(
        repo_root=repo_root,
        run_dir=run_dir,
        scenario_id=scenario_id,
        enable_external_skills=False,
    )
    evolver = (
        None
        if (getattr(args, "disable_workflow_evolution", False) or args.agent_mode != "parallel")
        else WorkflowAndFleetEvolver(
            run_dir=run_dir,
            min_agents=int(getattr(args, "min_agents", 3)),
            max_agents=int(getattr(args, "max_agents", 8)),
            enable_turbo_fusion=(args.agent_mode == "parallel"),
        )
    )
    scheduler = CentralGPUScheduler(engine=engine, board=board, min_gain_pct=args.min_gain_pct, evolver=evolver)
    init_roles_list = [r.strip() for r in str(getattr(args, "initial_roles", "") or "").split(",") if r.strip()]
    team_mgr = AgentTeamManager(
        llm=llm,
        scheduler=scheduler,
        board=board,
        engine_dir=engine.engine_dir,
        skills_kb=skills_kb,
        min_specialists=int(getattr(args, "min_agents", 3)),
        max_specialists=int(getattr(args, "max_agents", 8)),
        evolver=evolver,
        agent_mode=args.agent_mode,
        initial_roles=init_roles_list,
        static_workflow_lock=bool(getattr(args, "disable_workflow_evolution", False)),
    )

    print(
        f"[RedRSI-Serve] Run dir: {run_dir} | scenario={scenario_id} | "
        f"engine={engine.engine_kind} | topology={engine.topology_summary}",
        flush=True,
    )
    print(f"[RedRSI-Serve] LLM Backend: {llm.model} @ {llm.api_base} | Terminal TUI: ./redrsi-serve tui", flush=True)

    def _graceful_shutdown(signum: int, _frame: object) -> None:
        board.request_manual_stop(f"Received signal {signum}")
        engine.request_stop()
        team_mgr.stop_all()
        scheduler.stop()
        # Let the in-flight transaction finish/rollback before stopping workers.

    signal.signal(signal.SIGTERM, _graceful_shutdown)
    signal.signal(signal.SIGINT, _graceful_shutdown)

    try:
        if restored:
            cli_schema = engine.resume_workspace_and_start(board.current_launch, saved_probe_ms=board.best_probe_ms)
            board.set_environment_metadata(
                cli_schema,
                engine.accelerator_profile,
                engine.model_introspection,
                weight_resident_only=bool(engine.weight_resident_only and not args.allow_cold_restart),
                profiler_report=engine.profiler_report,
            )
        else:
            if args.reference_pack:
                try:
                    init_info = engine.setup_workspace_and_start()
                except Exception as boot_exc:
                    print(f"[RedRSI-Serve] Initial launch failed ({boot_exc}); invoking autonomous bootstrap recovery...", flush=True)
                    init_info = initialize_with_recovery(engine, llm, board, resume_evidence=args.bootstrap_evidence)
            else:
                init_info = initialize_with_recovery(engine, llm, board, resume_evidence=args.bootstrap_evidence)
            (run_dir / "baseline_initialization.json").write_text(
                json.dumps(init_info, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            board.set_environment_metadata(
                init_info.get("cli_schema") or {},
                init_info.get("accelerator_profile") or engine.accelerator_profile,
                init_info.get("model_introspection") or engine.model_introspection,
                weight_resident_only=bool(engine.weight_resident_only and not args.allow_cold_restart),
                profiler_report=init_info.get("profiler_report") or engine.profiler_report,
            )
            board.set_baseline(
                commit_sha=init_info["commit"],
                latency_ms=init_info["baseline_ms"],
                output_tok_s=init_info["baseline_tok_s"],
                launch_cfg=init_info["launch"],
                roofline_info=init_info["roofline"],
                hotspots=init_info["hotspots"],
                probe_ms=float(init_info.get("probe_ms") or 0.0),
                topology_summary=engine.topology_summary,
            )
            print(
                f"[RedRSI-Serve] Baseline locked! {init_info['baseline_tok_s']} tok/s "
                f"(Full={init_info['baseline_ms']}ms, FastProbe={init_info.get('probe_ms')}ms) | "
                f"Introspected files={engine.model_introspection.get('entry_model_files')} | "
                f"Roofline SOL={init_info['roofline']['sol_max_output_tok_s']} tok/s",
                flush=True,
            )

        board.update_runtime_context(
            engine.accepted_runtime_launch,
            engine.baseline_startup_sec,
            getattr(engine, "resident_buffer_rows", {}),
            engine.accepted_runtime_capabilities,
        )
        if getattr(args, "bootstrap_only", False):
            print(f"[RedRSI-Serve] Bootstrap-only mode finished cleanly -> {run_dir / 'reference_pack.json'}", flush=True)
            return 0
        (run_dir / "search_protocol.json").write_text(json.dumps({
            "search_started_ts": time.time(), "agent_mode": args.agent_mode,
            "engine_internal_only": board.engine_internal_only,
            "reference_pack_sha256": engine.reference_pack_sha256,
            "workload": engine.slo_contract, "baseline_commit": board.base_commit,
            "search_budget_minutes": args.max_minutes,
            "quality_scope": "fixed-input numerical screening, not end-task qualification",
        }, indent=2))
        scheduler.start()
        if args.agent_mode in ("serial", "direct"):
            team_mgr.MAX_SPECIALISTS = 0
            spec = dict(next(s for s in AGENT_TEAM_SPECS if s["role"] == "global_coordinator"))
            spec["mission"] = "Single-agent serial six-step control: optimize the entire engine using real evidence and the same frozen gate. Do not spawn/remove agents."
            if args.agent_mode == "direct":
                spec.update(agent_id="agent_direct_goal", mode="direct", mission="Free direct-goal optimization without six-step policy")
            team_mgr.start_initial_team([spec])
        else:
            team_mgr.start_initial_team()

        search_t0_mono = time.monotonic()
        active_budget_min = float(args.max_minutes or 0.0)
        deadline = (search_t0_mono + active_budget_min * 60.0) if active_budget_min > 0 else None
        while True:
            stop_now, stop_why = board.should_stop()
            if stop_now:
                print(f"[RedRSI-Serve] Stopping criterion met: {stop_why}", flush=True)
                break
            if deadline and time.monotonic() >= deadline:
                # Allow live online extension of `search_budget_minutes` via `search_protocol.json` without restarting!
                try:
                    sp_fp = run_dir / "search_protocol.json"
                    if sp_fp.is_file():
                        disk_budget = float(json.loads(sp_fp.read_text(encoding="utf-8")).get("search_budget_minutes") or 0.0)
                        if disk_budget > active_budget_min:
                            active_budget_min = disk_budget
                            deadline = search_t0_mono + active_budget_min * 60.0
                except Exception:
                    pass
                if deadline and time.monotonic() >= deadline:
                    board.request_manual_stop(f"Reached max_minutes={active_budget_min}")
                    break
            time.sleep(2.0)
        return 0
    except Exception as exc:
        board.request_failure(f"Controller failed; inspect retained evidence: {type(exc).__name__}: {exc}")
        raise
    finally:
        # Budget/convergence shutdown must cancel readiness waits just like a
        # SIGTERM. A live launcher can outlast its failed workers for minutes.
        if not args.keep_server_alive:
            engine.request_stop()
        team_mgr.stop_all()
        scheduler.stop(wait=True)
        if not args.keep_server_alive:
            engine.stop_server()
            reap_zombie_children()
        if len(board.accepted_ledger) > 0:
            try:
                from redrsi_serve.deliverable import export_out_of_the_box_deliverable
                export_out_of_the_box_deliverable(engine, board)
            except Exception:
                pass
        board.finalize_shutdown()
        owner_lock.close()


def _spawn_detached_web_server(run_dir: pathlib.Path, runs_root: pathlib.Path, port: int, lang: str = "en") -> Optional[int]:
    if port <= 0:
        return None
    web_log = run_dir / "web.log"
    wf = web_log.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "redrsi_serve.web_dashboard",
            "--port",
            str(port),
            "--lang",
            lang,
            "--local-runs-root",
            str(runs_root.resolve()),
        ],
        stdin=subprocess.DEVNULL,
        stdout=wf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    wf.close()
    (run_dir / "web.pid").write_text(str(proc.pid), encoding="utf-8")
    return proc.pid


def _make_initial_board_snapshot(args: argparse.Namespace) -> Dict[str, Any]:
    now_ts = round(time.time(), 2)
    return {
        "version": "12.4.0",
        "status": "initializing",
        "stop_reason": "",
        "started_ts": now_ts,
        "wall_sec": 0.1,
        "model_name": pathlib.Path(args.model).name,
        "gpu_name": "Probing Accelerators...",
        "tp_size": 1,
        "topology_summary": "Probing Accelerators & Booting Engine...",
        "baseline_ms": 0.0,
        "baseline_tok_s": 0.0,
        "current_best_ms": 0.0,
        "current_best_tok_s": 0.0,
        "best_probe_ms": 0.0,
        "cumulative_speedup_pct": 0.0,
        "sol_ratio_pct": 0.0,
        "sol_stop_target_pct": round(float(args.sol_stop_ratio) * 100.0, 1),
        "consecutive_gpu_no_gain": 0,
        "roofline": {},
        "gpu_lock": {
            "locked": False,
            "holder": "",
            "stage": "initializing",
            "ready_queue_depth": 0,
            "gpu_busy_ratio_pct": 0.0,
        },
        "agents": [
            {
                "agent_id": "agent_bootstrap",
                "role": "global_coordinator",
                "state": "initializing",
                "detail": "Spawning detached RSI daemon & preparing engine workspace",
                "target": "bootstrap",
                "submissions": 0,
                "accepts": 0,
            }
        ],
        "accepted_ledger": [],
        "rejected_recent": [],
        "rejected_count": 0,
    }


def cmd_start(args: argparse.Namespace) -> int:
    ts = time.strftime("%Y%m%d-%H%M%S")
    base_runs = pathlib.Path(args.runs_root)
    if args.resume_dir:
        run_dir = pathlib.Path(args.resume_dir).resolve()
    elif args.run_dir:
        run_dir = pathlib.Path(args.run_dir).resolve()
    else:
        run_dir = (base_runs / f"redrsi-{ts}").resolve()

    if args._internal_worker or args.foreground:
        return _run_controller_foreground(args, run_dir)

    # Spawn detached background daemon so SSH disconnect or closing TUI never interrupts optimization
    run_dir.mkdir(parents=True, exist_ok=True)
    board_init_fp = run_dir / "shared_board.json"
    if not board_init_fp.is_file():
        init_board = _make_initial_board_snapshot(args)
        board_init_fp.write_text(json.dumps(init_board, ensure_ascii=False, indent=2), encoding="utf-8")
    _update_latest_symlink(run_dir)
    log_fp = run_dir / "daemon.log"
    child_argv = [sys.executable, "-u", "-m", "redrsi_serve.run", *sys.argv[1:]]
    if "--run-dir" not in child_argv and "--resume-dir" not in child_argv:
        child_argv.extend(["--run-dir", str(run_dir)])
    child_argv.append("--_internal-worker")

    log_f = log_fp.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        child_argv,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_f.close()
    (run_dir / "daemon.pid").write_text(str(proc.pid), encoding="utf-8")

    web_pid: Optional[int] = None
    if not getattr(args, "no_web", False) and int(getattr(args, "web_port", 8899)) > 0:
        web_pid = _spawn_detached_web_server(run_dir, base_runs, int(args.web_port), lang=args.lang)

    print(f"[RedRSI-Serve] Started detached RSI daemon (PID={proc.pid})", flush=True)
    print(f"  • Run directory   : {run_dir}", flush=True)
    print(f"  • Daemon log      : tail -f {log_fp}", flush=True)
    print(f"  • Engine boot log : tail -f {run_dir}/engine-*.log", flush=True)
    print(f"  • Terminal TUI    : ./redrsi-serve tui --lang {args.lang}   (press [L] to switch EN/中文)", flush=True)
    if web_pid is not None:
        print(f"  • Web Observatory : http://127.0.0.1:{args.web_port}   (PID={web_pid}, one-click EN/中文 toggle)", flush=True)

    if not args.daemon and sys.stdout.isatty():
        time.sleep(1.0)
        return gui_main(["--run-dir", str(run_dir), "--lang", args.lang])
    return 0


def cmd_add_agent(args: argparse.Namespace) -> int:
    board_fp = resolve_board_file(args.run_dir or None)
    payload: Dict[str, Any] = {"cmd": "add_agent"}
    if args.preset:
        payload["preset"] = args.preset
    else:
        payload.update({"role": args.role, "agent_id": args.agent_id, "mission": args.mission})
    append_control_command(board_fp.parent, payload)
    print(f"Queued online agent spawn request into {board_fp.parent / 'control_inbox.jsonl'}: {payload}")
    return 0


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_fp = pathlib.Path(f"/proc/{pid}/stat")
    if stat_fp.is_file():
        try:
            raw_stat = stat_fp.read_text(encoding="utf-8", errors="ignore")
            after_comm = raw_stat.rsplit(")", 1)
            if len(after_comm) == 2 and after_comm[1].split()[0] in ("Z", "X", "x"):
                return False
        except OSError:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def cmd_stop(args: argparse.Namespace) -> int:
    board_fp = resolve_board_file(args.run_dir or None)
    run_dir = board_fp.parent
    signaled: List[tuple[str, int, pathlib.Path]] = []
    for label, fname in (("daemon", "daemon.pid"), ("web observatory", "web.pid")):
        pid_fp = run_dir / fname
        if not pid_fp.is_file():
            continue
        raw = pid_fp.read_text(encoding="utf-8").strip()
        if not raw.isdigit():
            pid_fp.unlink(missing_ok=True)
            continue
        pid = int(raw)
        if not _pid_is_alive(pid):
            print(f"RedRSI-Serve {label} PID {pid} already exited (cleaned stale {fname})", flush=True)
            pid_fp.unlink(missing_ok=True)
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"Sent SIGTERM to RedRSI-Serve {label} PID {pid} ({run_dir})", flush=True)
            signaled.append((label, pid, pid_fp))
        except ProcessLookupError:
            print(f"RedRSI-Serve {label} PID {pid} already exited", flush=True)
            pid_fp.unlink(missing_ok=True)

    if signaled:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            still_alive = [(lbl, p, fp) for (lbl, p, fp) in signaled if _pid_is_alive(p)]
            for _, p, fp in signaled:
                if not _pid_is_alive(p):
                    fp.unlink(missing_ok=True)
            if not still_alive:
                break
            time.sleep(0.2)
        # Verify pod accelerator lock is released before returning so immediate restart never races
        lock_fp = pathlib.Path("/tmp/redrsi-serve-accelerator.lock")
        if lock_fp.is_file():
            lock_deadline = time.monotonic() + 15.0
            while time.monotonic() < lock_deadline:
                try:
                    with lock_fp.open("a+") as lf:
                        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                    break
                except BlockingIOError:
                    time.sleep(0.2)
        for _, p, fp in signaled:
            if not _pid_is_alive(p):
                fp.unlink(missing_ok=True)
        print(f"RedRSI-Serve shutdown complete ({run_dir}).", flush=True)
    return 0


def cmd_prepare_engine(args: argparse.Namespace) -> int:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    slug_map = {
        "sglang": "sglang-hotswap",
        "vllm": "vllm-hotswap",
        "vllm-ascend": "vllm-ascend-hotswap",
    }
    slug = slug_map[args.backend]
    installer = repo_root / "engines" / "hotswap-runtime" / slug / "install_hotswap_engine.sh"
    if not installer.is_file():
        raise FileNotFoundError(f"Hot-swap installer not found: {installer}")
    target = pathlib.Path(args.target or f"./workspace/{slug}").resolve()
    env = os.environ.copy()
    env["TARGET_ENGINE_DIR"] = str(target)
    if args.source_repo:
        env["SOURCE_ENGINE_REPO"] = str(pathlib.Path(args.source_repo).resolve())
    env["PYTHON_BIN"] = _resolve_serving_python(args.python_bin)
    res = subprocess.run(["bash", str(installer), str(target)], env=env, check=False)
    return int(res.returncode)


def cmd_demo(args: argparse.Namespace) -> int:
    from redrsi_serve.demo import create_demo_run

    runs_root = pathlib.Path(args.runs_root)
    demo_dir = create_demo_run(runs_root)
    print(f"[RedRSI-Serve Demo] Generated 0-GPU showcase run -> {demo_dir}", flush=True)
    if args.web:
        wpid = _spawn_detached_web_server(demo_dir, runs_root, int(args.web_port), lang=args.lang)
        print(f"[RedRSI-Serve Demo] Web Observatory running at http://127.0.0.1:{args.web_port} (PID={wpid})", flush=True)
    gui_argv = ["--run-dir", str(demo_dir), "--lang", args.lang]
    if args.once or not sys.stdout.isatty():
        gui_argv.append("--once")
    return gui_main(gui_argv)


def cmd_tui(args: argparse.Namespace) -> int:
    gui_argv = ["--lang", args.lang]
    if args.run_dir:
        gui_argv += ["--run-dir", args.run_dir]
    if args.once:
        gui_argv.append("--once")
    gui_argv += ["--interval", str(args.interval)]
    return gui_main(gui_argv)


def cmd_web(args: argparse.Namespace) -> int:
    from redrsi_serve.web_dashboard import main as web_main

    web_argv = [
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--lang",
        args.lang,
        "--local-runs-root",
        args.local_runs_root,
    ]
    if args.clusters_json:
        web_argv += ["--clusters-json", args.clusters_json]
    return web_main(web_argv)


def cmd_evolve(args: argparse.Namespace) -> int:
    from redrsi_serve.outer_evolution import main as ev_main

    ev_argv = ["--run-dir", args.run_dir]
    if args.llm_audit:
        ev_argv.append("--llm-audit")
    return ev_main(ev_argv)


def cmd_doctor(args: argparse.Namespace) -> int:
    from redrsi_serve.doctor import main as doctor_main

    doc_argv = ["--engine-kind", args.engine_kind, "--lang", args.lang]
    if args.model:
        doc_argv += ["--model", args.model]
    if args.python_bin:
        doc_argv += ["--python-bin", args.python_bin]
    if args.check_api:
        doc_argv.append("--check-api")
    if args.json:
        doc_argv.append("--json")
    return doctor_main(doc_argv)


_COMMAND_DISPATCH = {
    "start": cmd_start,
    "add-agent": cmd_add_agent,
    "tui": cmd_tui,
    "gui": cmd_tui,
    "web": cmd_web,
    "prepare-engine": cmd_prepare_engine,
    "demo": cmd_demo,
    "evolve": cmd_evolve,
    "stop": cmd_stop,
    "doctor": cmd_doctor,
}


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="redrsi-serve", description="RedRSI-Serve Unified Multi-Agent Serving Optimization CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="One-click start or resume RSI optimization + Terminal TUI + Web Observatory")
    p_start.add_argument("--model", required=True, help="Local model checkpoint directory path")
    p_start.add_argument("--engine-src", default="auto", help="Base-engine git repo path or 'auto' to snapshot active installed package")
    p_start.add_argument("--engine-kind", default="auto", choices=["auto", "sglang", "vllm", "openai"], help="Serving engine backend ('auto' detects from source or installed package)")
    p_start.add_argument("--decode-host", default="", help="Optional peer Decode node IP for disaggregated prefill-decode serving")
    p_start.add_argument("--peer-hosts", default="", help="Optional comma-separated peer node IPs for multi-node cluster orchestration (e.g. 4x4=16xAscend 950DT)")
    p_start.add_argument("--ssh-port", type=int, default=2345, help="SSH port for peer nodes")
    p_start.add_argument("--launch-cmd", default="", help="Optional custom launch command")
    p_start.add_argument("--launch-json", default="", help="Optional JSON dict of initial deployment overrides")
    p_start.add_argument("--runs-root", default="./runs", help="Parent directory for run artifacts (default: ./runs)")
    p_start.add_argument("--run-dir", default="", help="Explicit run directory path (default: ./runs/redrsi-<timestamp>)")
    p_start.add_argument("--resume-dir", default="", help="Existing run directory to resume from accepted commit & ledger")
    p_start.add_argument("--python-bin", default="", help="Serving Python interpreter path (default: auto-detect active sglang/vllm Python)")
    p_start.add_argument("--port", type=int, default=30000, help="Local HTTP port for the candidate serving engine (default: 30000)")
    p_start.add_argument("--speed-requests", type=int, default=48, help="Number of requests in each full-batch throughput measurement (default: 48)")
    p_start.add_argument("--speed-concurrency", type=int, default=48, help="Concurrent in-flight requests during full-batch measurement (default: 48)")
    p_start.add_argument("--speed-input-len", type=int, default=3840, help="Target prompt token length for benchmark requests (default: 3840)")
    p_start.add_argument("--speed-output-len", type=int, default=192, help="Generated output tokens per benchmark request (default: 192)")
    p_start.add_argument("--workload-mode", choices=["online", "offline"], default="online", help="Evaluation scenario: 'offline' dispatches entire static batch at t=0 (stream=False) to maximize batch drain throughput")
    p_start.add_argument("--minimal-baseline", action="store_true", help="Boot with minimal viable TP_min and stock engine defaults without pre-tuned scheduling/graph overrides")
    p_start.add_argument("--bootstrap-only", action="store_true", help="Lock baseline_initialization.json and reference_pack.json then exit immediately for multi-arm fair reuse")
    p_start.add_argument("--shared-prefix-tokens", type=int, default=0, help="Construct RAG/Agent shared-prefix workload where 60%%+ requests share a common system prompt prefix")
    p_start.add_argument("--input-len-buckets", default="", help="Comma-separated input token length buckets for heterogeneous online traffic (e.g. '1024,2048,3072,4096')")
    p_start.add_argument("--agent-session-spec", default="", help="Optional multi-turn multimodal agent_session benchmark spec ('multimodal_agent' preset or JSON path) optimizing Agent TTFT P90 with locally cached images")
    p_start.add_argument("--weight-resident-only", action="store_true", help="Explicitly lock search to weight-resident hot swaps only")
    p_start.add_argument("--min-gain-pct", type=float, default=0.35, help="Minimum end-to-end throughput gain percentage required to promote a candidate (default: 0.35)")
    p_start.add_argument("--reference-pack", default="", help="Reuse frozen exact inputs and numerical tolerances; never recalibrate against candidate")
    p_start.add_argument("--engine-env-json", default="", help="Explicit initial native-engine environment overrides")
    p_start.add_argument("--bootstrap-evidence", default="", help="Continue matching failed startup investigation from a prior bootstrap attempt directory")
    p_start.add_argument("--resident-prefill-capacity", type=int, default=0, help="Experimental native startup capacity envelope; restore active prefill budget before measurement")
    p_start.add_argument("--profile-python-stacks", action="store_true", help="Opt-in SGLang CPU stack attribution; hardware profiling remains enabled by default")
    p_start.add_argument("--agent-mode", choices=["parallel", "serial", "direct"], default="parallel", help="Parallel workflow, serial workflow, or same-LLM free direct-goal control; identical evaluator")
    p_start.add_argument("--min-agents", type=int, default=3, help="Minimum parallel specialist floor for dynamic fleet autoscaling")
    p_start.add_argument("--max-agents", type=int, default=8, help="Maximum parallel specialist cap for dynamic fleet autoscaling")
    p_start.add_argument("--disable-workflow-evolution", action="store_true", help="Disable online workflow self-evolution and dynamic fleet autoscaling")
    p_start.add_argument("--initial-roles", default="", help="Optional comma-separated initial specialist roles for controlled Static vs Dynamic Workflow ablation")
    p_start.add_argument("--sol-stop-ratio", type=float, default=0.95, help="Hardware Roofline Speed-of-Light ratio threshold for early convergence (default: 0.95; 0 disables SOL stop)")
    p_start.add_argument("--max-no-gain", type=int, default=0, help="Stop after N consecutive no-gain GPU evals (0 = unlimited, stop only on Roofline/max-minutes/manual)")
    p_start.add_argument("--max-minutes", type=float, default=0.0, help="Wall-clock optimization budget in minutes after baseline lock (0 = unlimited)")
    p_start.add_argument("--allow-cold-restart", action="store_true", help="Allow slow cold-restart CLI flags even when model startup >35s")
    p_start.add_argument("--engine-internal-only", action="store_true", help="Strictly lock optimizations inside inference engine source/kernels (forbid external CLI launch/env flags) for 100%% resident fast eval & out-of-the-box engine.patch delivery")
    p_start.add_argument("--lang", choices=["en", "zh"], default="en", help="UI language: 'en' (default) or 'zh'")
    p_start.add_argument("--web-port", type=int, default=8899, help="Port for auto-started Web Observatory (0 to disable)")
    p_start.add_argument("--no-web", action="store_true", help="Do not auto-start the local Web Observatory")
    p_start.add_argument("--daemon", action="store_true", help="Run detached in background without attaching TUI")
    p_start.add_argument("--foreground", action="store_true", help="Run controller in foreground")
    p_start.add_argument("--keep-server-alive", action="store_true", help="Keep optimized serving workers running on --port after optimization finishes")
    p_start.add_argument("--_internal-worker", action="store_true", help=argparse.SUPPRESS)

    p_add = sub.add_parser("add-agent", help="Online hot-plug a specialist Agent via local file queue")
    p_add.add_argument("--preset", default="", help="Optional built-in specialist preset name")
    p_add.add_argument("--role", default="comm_compile", help="Specialist write-ACL role (e.g. schedule, kernel_attn, kernel_moe, comm_compile, spec_graph)")
    p_add.add_argument("--agent-id", default="", help="Custom agent identifier (auto-assigned if omitted)")
    p_add.add_argument("--mission", default="", help="Focused optimization directive for the newly spawned specialist")
    p_add.add_argument("--run-dir", default="", help="Target active run directory (default: runs/latest)")

    for tui_cmd in ("tui", "gui"):
        p_gui = sub.add_parser(tui_cmd, help="Attach live Bilingual Terminal Kanban TUI (EN default, [L] toggles Chinese)")
        p_gui.add_argument("--run-dir", default="", help="Run directory containing shared_board.json (default: runs/latest)")
        p_gui.add_argument("--lang", choices=["en", "zh"], default="en", help="Display language: 'en' (default) or 'zh'")
        p_gui.add_argument("--once", action="store_true", help="Render one ANSI snapshot frame and exit")
        p_gui.add_argument("--interval", type=float, default=1.2, help="Refresh interval in seconds (default: 1.2)")

    p_web = sub.add_parser("web", help="Launch Bilingual Web Observatory (EN default, one-click Chinese switch)")
    p_web.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1; use 0.0.0.0 for remote browser access)")
    p_web.add_argument("--port", type=int, default=8899, help="HTTP listen port (default: 8899)")
    p_web.add_argument("--lang", choices=["en", "zh"], default="en", help="Default Web UI language: 'en' or 'zh'")
    p_web.add_argument("--local-runs-root", default="./runs", help="Local runs root directory to monitor (default: ./runs)")
    p_web.add_argument("--clusters-json", default="", help="Optional multi-cluster SSH inventory JSON (see examples/clusters.example.json)")

    p_prep = sub.add_parser("prepare-engine", help="One-click clone & patch an RSI-adapted Hot-Swap Base Engine (sglang / vllm / vllm-ascend)")
    p_prep.add_argument("--backend", choices=["sglang", "vllm", "vllm-ascend"], default="sglang", help="Public base engine backend to prepare")
    p_prep.add_argument("--target", default="", help="Target isolated worktree path (default: ./workspace/<backend>-hotswap)")
    p_prep.add_argument("--source-repo", default="", help="Optional local upstream git checkout to clone from instead of GitHub (offline pods auto-snapshot installed package)")
    p_prep.add_argument("--python-bin", default="", help="Optional Python interpreter path")

    p_demo = sub.add_parser("demo", help="Run 0-GPU interactive demo showcasing Bilingual Terminal TUI & Web Observatory")
    p_demo.add_argument("--runs-root", default="./runs", help="Directory where the 0-GPU demo run is written (default: ./runs)")
    p_demo.add_argument("--lang", choices=["en", "zh"], default="en", help="Display language: 'en' or 'zh'")
    p_demo.add_argument("--web", action="store_true", help="Also launch background Web Observatory on --web-port")
    p_demo.add_argument("--web-port", type=int, default=8899, help="Port for demo Web Observatory (default: 8899)")
    p_demo.add_argument("--once", action="store_true", help="Print one TUI frame and exit")

    p_ev = sub.add_parser("evolve", help="Run Outer-Loop Trajectory Audit & Hardware-Scoped Markdown KB Distillation")
    p_ev.add_argument("--run-dir", default="runs/latest", help="Completed or active run directory to audit (default: runs/latest)")
    p_ev.add_argument("--llm-audit", action="store_true", help="Invoke configured Auditor LLM API to synthesize meta-workflow upgrade proposals")

    p_stop = sub.add_parser("stop", help="Gracefully stop active RSI daemon, Web Observatory, & engine workers")
    p_stop.add_argument("--run-dir", default="", help="Target run directory to stop (default: runs/latest)")

    p_doc = sub.add_parser("doctor", help="Preflight environment & readiness check (supports --json for AI agents)")
    p_doc.add_argument("--model", default="", help="Optional local model directory path to validate")
    p_doc.add_argument("--engine-kind", default="auto", choices=["auto", "sglang", "vllm", "openai"], help="Target serving engine backend")
    p_doc.add_argument("--python-bin", default="", help="Optional serving Python interpreter path")
    p_doc.add_argument("--check-api", action="store_true", help="Actively probe configured LLM API endpoint reachability")
    p_doc.add_argument("--lang", choices=["en", "zh"], default="en", help="Display language: 'en' or 'zh'")
    p_doc.add_argument("--json", action="store_true", help="Output machine-readable JSON for scripts & AI agents")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    handler = _COMMAND_DISPATCH.get(args.cmd)
    return handler(args) if handler is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
