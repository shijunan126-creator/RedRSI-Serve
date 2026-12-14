"""Preserve the native launcher and add one authenticated local control route.

Unlike the native convenience RPC, all DP engine acknowledgements are retained.
This module deliberately does not enable the unrestricted developer API.
"""


import asyncio
import hmac
import json
import os
import sys
from typing import Any, Dict


_COLLECTIVE_RPC_ACTIONS = frozenset(
    {
        "ping",
        "operator_probe",
        "hot_code",
        "revert",
        "reset_stats",
        "freeze_stats",
        "get_stats",
        "commit",
    }
)


def attach_control(app: Any) -> Any:
    """Register the token-authenticated `/orsi/control` RPC route on a vLLM FastAPI app."""
    from fastapi import HTTPException, Request

    token = os.environ.get("OPEN_RSI_CONTROL_TOKEN", "")
    if not token:
        raise RuntimeError("Resident control requires a generation-specific token")

    async def control(request: Request) -> Dict[str, Any]:
        auth_header = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth_header, f"Bearer {token}"):
            raise HTTPException(status_code=401, detail="Invalid experiment control token")

        command = await request.json()
        action = command.get("action")
        client = request.app.state.engine_client
        core = client.engine_core

        if action in _COLLECTIVE_RPC_ACTIONS:
            command["run_dir"] = os.environ["OPEN_RSI_V12_CMD_DIR"]
            command["generation"] = os.environ["OPEN_RSI_ENGINE_GENERATION"]
            result = await asyncio.wait_for(
                core.call_utility_all_async(
                    "collective_rpc", "orsi_control", 60, (json.dumps(command),), {}
                ),
                timeout=65,
            )
            return {"results": [worker for group in result for worker in group]}

        if action == "flush_cache":
            results = await asyncio.wait_for(
                core.call_utility_all_async("reset_prefix_cache"),
                timeout=25,
            )
            return {"results": results}

        if action == "profile_start":
            await client.start_profile(profile_prefix=command.get("profile_prefix"))
            return {"ok": True}

        if action == "profile_stop":
            await client.stop_profile()
            detach = {
                "action": "profile_detach",
                "run_dir": os.environ["OPEN_RSI_V12_CMD_DIR"],
                "generation": os.environ["OPEN_RSI_ENGINE_GENERATION"],
            }
            groups = await core.call_utility_all_async(
                "collective_rpc", "orsi_control", 20, (json.dumps(detach),), {}
            )
            return {"ok": all(worker.get("ok") for group in groups for worker in group)}

        raise HTTPException(status_code=400, detail="Unsupported control action")

    app.add_api_route("/orsi/control", control, methods=["POST"])
    return app


def _run_headless_worker() -> None:
    from vllm.entrypoints.cli.serve import run_headless
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
    from vllm.logger import configure_logging_from_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cli_env_setup()
    parser = make_arg_parser(FlexibleArgumentParser(description="vLLM Headless DP/TP Worker"))
    args = parser.parse_args()
    if getattr(args, "api_server_count", None) is None:
        args.api_server_count = 0
    configure_logging_from_args(args)
    validate_parsed_serve_args(args)
    run_headless(args)


def main() -> None:
    if "--headless" in sys.argv[1:]:
        _run_headless_worker()
        return

    from vllm.entrypoints.launchers.api_server import entry

    original_build_app = entry.build_app

    def build_with_control(*args: Any, **kwargs: Any) -> Any:
        return attach_control(original_build_app(*args, **kwargs))

    entry.build_app = build_with_control
    entry.main()


if __name__ == "__main__":
    main()
