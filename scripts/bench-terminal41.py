#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["harbor==0.30.0", "litellm==1.114.2"]
# ///
"""Run a fixed CPU subset of Terminal-Bench 4.1.1 on a separate Docker host.

Use a disposable Linux machine with uv, Docker and Compose v2. The current
user must be able to run Docker. The tasks can use the network. Keep the
host isolated from secrets and from management services. Harbor downloads
public tasks and images. Only the host-side Terminus 2 agent needs the LLM.

    export TB_BASE_URL=http://192.168.207.151:8910/v1  # replace with head
    # For an authenticated server, set TB_API_KEY on this host.
    ./scripts/bench-terminal41.py --dry-run cpu10  # Hub metadata only
    ./scripts/bench-terminal41.py check            # Docker, API, Harbor
    ./scripts/bench-terminal41.py smoke            # one real task
    ./scripts/bench-terminal41.py cpu10            # includes smoke

For a repeatable comparison, keep the same tasks, agent and limits.
Results are local subset scores, not official Claude Code leaderboard scores.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


# Harbor Hub revision 6 = 4.1.1. Use the immutable revision, not "latest".
DATASET = "terminal-bench/terminal-bench@6"
MODEL = "DeepSeek-V4.1-Flash-1214-DERISKED-FP8"
JOBS = Path(__file__).resolve().parents[1] / "results" / "terminal-bench-4.1"
CPU10 = (
    "session-window-debug",
    "wal-recovery-ordering",
    "mvcc-lsm-compaction",
    "vf2-speedup-networkx",
    "ks-solver-cpp",
    "risk-scorer-replay",
    "sound-change-cascade",
    "cargo-flight-dispatch",
    "fin-saccr-rwa",
    "music-harmony",
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def check_host(base, model, key):
    for cmd in (["docker", "info"], ["docker", "compose", "version"]):
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=30)
    request = Request(base + "/models", headers={"Authorization": f"Bearer {key}"})
    with build_opener(NoRedirect).open(request, timeout=15) as response:
        ids = [entry["id"] for entry in json.load(response)["data"]]
    if model not in ids:
        raise SystemExit(f"Model {model!r} not listed by {base}/models. Check --model.")
    print(f"Docker, Compose and model listing OK: {model}", flush=True)


def harbor_command(args, tasks, job, dry):
    # Run the CLI from the script's uv environment, even with another Harbor on PATH.
    harbor = Path(sys.executable).with_name("harbor")
    if not harbor.is_file():
        raise SystemExit("Run with uv run --script scripts/bench-terminal41.py ...")
    cmd = [
        str(harbor), "run", "--dataset", DATASET, "--env", "docker",
        "--agent", "terminus-2", "--model", "openai/" + args.model,
        "--base-url", args.base_url, "--api-format", "openai_chat_completions",
        "--api-key-name", "TB_API_KEY", "--n-samples", str(args.samples),
        "--n-concurrent", str(args.concurrency), "--max-retries", "0",
        "--jobs-dir", str(JOBS), "--job-name", job,
    ]
    settings = {
        "temperature": 0,
        "model_info": {
            "max_input_tokens": 1048576 - 32768,
            "max_output_tokens": 32768,
            "input_cost_per_token": 0,
            "output_cost_per_token": 0,
            "cache_read_input_token_cost": 0,
            "cache_creation_input_token_cost": 0,
            "litellm_provider": "openai",
            "mode": "chat",
        },
        "llm_call_kwargs": {
            "max_tokens": 32768,
            "extra_body": {"chat_template_kwargs": {"thinking": True}},
        },
    }
    for name, value in settings.items():
        cmd.extend(["--agent-kwarg", name + "=" + json.dumps(value, separators=(",", ":"))])
    for name in tasks:
        cmd.extend(["--include-task-name", "terminal-bench/" + name])
    if dry:
        cmd.append("--dry-run")
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("suite", choices=("check", "smoke", "cpu10", *CPU10), nargs="?", default="check")
    parser.add_argument("--base-url", default=os.getenv("TB_BASE_URL"), help="Head API URL ending in /v1")
    parser.add_argument("--model", default=os.getenv("TB_MODEL", MODEL), help="Served model ID")
    parser.add_argument("--samples", type=int, default=1, help="Attempts per task")
    parser.add_argument("--concurrency", type=int, default=1, help="Concurrent Docker trials")
    parser.add_argument("--dry-run", action="store_true", help="Validate Harbor config and task names only")
    args = parser.parse_args()
    if not args.base_url:
        parser.error("Set TB_BASE_URL or --base-url to the inference head's /v1 endpoint.")
    args.base_url = args.base_url.rstrip("/")
    url = urlsplit(args.base_url)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment or not url.path.endswith("/v1")):
        parser.error("Use an HTTP(S) /v1 URL without credentials, query or fragment.")
    if not args.model or min(args.samples, args.concurrency) < 1:
        parser.error("Specify a model and positive sample and concurrency counts.")
    tasks = CPU10
    if args.suite not in ("check", "cpu10"):
        tasks = (CPU10[0] if args.suite == "smoke" else args.suite,)
    dry = args.dry_run or args.suite == "check"
    os.umask(0o077)
    job = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ-") + args.suite
    cmd = harbor_command(args, tasks, job, dry)
    env = os.environ.copy()
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "ANTHROPIC_API_KEY"):
        env.pop(name, None)
    key = env.get("TB_API_KEY") or "local-no-auth"
    # Harbor prints a partially masked credential during a dry run.
    env.update(TB_API_KEY="dry-run-placeholder" if dry else key,
               HARBOR_TELEMETRY="0", LITELLM_LOCAL_MODEL_COST_MAP="True")
    if not args.dry_run:
        if not shutil.which("docker"):
            raise SystemExit("Docker CLI not found. Install Docker with Compose v2 on the benchmark host.")
        check_host(args.base_url, args.model, key)
    JOBS.mkdir(parents=True, exist_ok=True)
    print(f"{DATASET} · {len(tasks)} task(s) × {args.samples} · {args.base_url}", flush=True)
    if not dry:
        print(f"Results: {JOBS / job}", flush=True)
    subprocess.run(cmd, cwd=JOBS, env=env, check=True)
    if not dry:
        result = JOBS / job / "result.json"
        stats = json.loads(result.read_text())["stats"]
        graded = sum(v["n_trials"] for v in stats["evals"].values())
        expected = len(tasks) * args.samples
        print(f"Graded {graded}/{expected}, errors {stats['n_errored_trials']}. See {result}")
        if stats["n_errored_trials"] or graded != expected or stats["n_completed_trials"] != expected:
            raise SystemExit("Incomplete evaluation. Inspect the trial logs before comparing scores.")
        for evaluation in stats["evals"].values():
            print("Harbor metrics:", json.dumps(evaluation["metrics"]))


if __name__ == "__main__":
    try:
        main()
    except HTTPError as exc:
        sys.exit(f"Model listing failed (HTTP {exc.code}). Check TB_BASE_URL and TB_API_KEY.")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"Terminal-Bench failed: {exc}")
