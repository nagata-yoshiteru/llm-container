#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["harbor==0.30.0", "litellm==1.114.2"]
# ///
"""Run Terminal-Bench 4.1.1 (CPU subset or full 66-task suite including GPU tasks) on a Docker host.

Use a Linux machine with uv, Docker and Compose v2 (plus NVIDIA Container
Toolkit for GPU tasks). The current user must be able to run Docker. The tasks
can use the network. Keep the host isolated from secrets and from management
services. Harbor downloads public tasks and images. Only the host-side
Terminus 2 agent needs the LLM.

    export TB_BASE_URL=http://192.168.207.151:8910/v1  # replace with head
    # For an authenticated server, set TB_API_KEY on this host.
    ./scripts/bench-terminal41.py --dry-run all    # Hub metadata only (66 tasks)
    ./scripts/bench-terminal41.py check            # Docker, API, Harbor
    ./scripts/bench-terminal41.py smoke            # one real task
    ./scripts/bench-terminal41.py cpu10            # 10 CPU-only tasks
    ./scripts/bench-terminal41.py all              # all 66 tasks (incl. GPU)
    ./scripts/bench-terminal41.py --resume <job>   # resume an interrupted job

For a repeatable comparison, keep the same tasks, agent and limits.
Results are local scores, not official Claude Code leaderboard scores.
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


def harbor_bin():
    # Run the CLI from the script's uv environment, even with another Harbor on PATH.
    harbor = Path(sys.executable).with_name("harbor")
    if not harbor.is_file():
        raise SystemExit("Run with uv run --script scripts/bench-terminal41.py ...")
    return str(harbor)


def harbor_command(args, tasks, job, dry):
    cmd = [
        harbor_bin(), "run", "--dataset", DATASET, "--env", "docker",
        "--agent", "terminus-2", "--model", "openai/" + args.model,
        "--base-url", args.base_url, "--api-format", "openai_chat_completions",
        "--api-key-name", "TB_API_KEY", "--n-samples", str(args.samples),
        "--n-concurrent", str(args.concurrency), "--max-retries", str(args.max_retries),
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
    if tasks is not None:
        for name in tasks:
            task_ref = name if "/" in name else "terminal-bench/" + name
            cmd.extend(["--include-task-name", task_ref])
    if dry:
        cmd.append("--dry-run")
    return cmd


def harbor_resume_command(job_dir, filter_error_types):
    cmd = [harbor_bin(), "jobs", "resume", "-p", str(job_dir)]
    for err_type in filter_error_types:
        cmd.extend(["--filter-error-type", err_type])
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "suite", nargs="?", default="check",
        help="check, smoke, cpu10, all (all 66 tasks incl. GPU), or a single task name",
    )
    parser.add_argument("--base-url", default=os.getenv("TB_BASE_URL"), help="Head API URL ending in /v1")
    parser.add_argument("--model", default=os.getenv("TB_MODEL", MODEL), help="Served model ID")
    parser.add_argument("--samples", type=int, default=1, help="Attempts per task")
    parser.add_argument("--concurrency", type=int, default=1, help="Concurrent Docker trials")
    parser.add_argument("--max-retries", type=int, default=0, help="Harbor trial retry limit")
    parser.add_argument("--job-name", help="Custom Harbor job directory name under results/terminal-bench-4.1/")
    parser.add_argument("--resume", help="Resume an existing job directory (path or job name)")
    parser.add_argument(
        "--filter-error-type", action="append", default=[],
        help="With --resume, remove trials matching this error type before resuming (repeatable)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate Harbor config and task names only")
    args = parser.parse_args()
    if not args.base_url:
        parser.error("Set TB_BASE_URL or --base-url to the inference head's /v1 endpoint.")
    args.base_url = args.base_url.rstrip("/")
    url = urlsplit(args.base_url)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment or not url.path.endswith("/v1")):
        parser.error("Use an HTTP(S) /v1 URL without credentials, query or fragment.")
    if not args.model or min(args.samples, args.concurrency) < 1 or args.max_retries < 0:
        parser.error("Specify a model, positive sample/concurrency counts, and non-negative max-retries.")
    if args.resume and args.dry_run:
        parser.error("--resume cannot be combined with --dry-run.")
    if args.filter_error_type and not args.resume:
        parser.error("--filter-error-type requires --resume.")

    os.umask(0o077)
    env = os.environ.copy()
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "ANTHROPIC_API_KEY"):
        env.pop(name, None)
    key = env.get("TB_API_KEY") or "local-no-auth"

    if args.resume:
        dry = False
        tasks = None
        resume_path = Path(args.resume)
        job_dir = resume_path if resume_path.is_dir() else JOBS / args.resume
        if not (job_dir / "config.json").is_file():
            raise SystemExit(f"Job config not found in {job_dir}")
        cmd = harbor_resume_command(job_dir, args.filter_error_type)
    else:
        if args.suite in ("check", "all", "full"):
            tasks = None
        elif args.suite == "cpu10":
            tasks = CPU10
        elif args.suite == "smoke":
            tasks = (CPU10[0],)
        else:
            tasks = (args.suite,)
        dry = args.dry_run or args.suite == "check"
        job = args.job_name or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ-") + args.suite)
        job_dir = JOBS / job
        cmd = harbor_command(args, tasks, job, dry)

    # Harbor prints a partially masked credential during a dry run.
    env.update(TB_API_KEY="dry-run-placeholder" if dry else key,
               HARBOR_TELEMETRY="0", LITELLM_LOCAL_MODEL_COST_MAP="True")
    if not args.dry_run:
        if not shutil.which("docker"):
            raise SystemExit("Docker CLI not found. Install Docker with Compose v2 on the benchmark host.")
        check_host(args.base_url, args.model, key)
    JOBS.mkdir(parents=True, exist_ok=True)
    if args.resume:
        print(f"Resuming {job_dir} · {args.base_url}", flush=True)
    else:
        task_label = "all" if tasks is None else f"{len(tasks)}"
        print(f"{DATASET} · {task_label} task(s) × {args.samples} · concurrency={args.concurrency} · {args.base_url}", flush=True)
        if not dry:
            print(f"Results: {job_dir}", flush=True)
    subprocess.run(cmd, cwd=JOBS, env=env, check=True)
    if not dry:
        result = job_dir / "result.json"
        data = json.loads(result.read_text())
        stats = data["stats"]
        graded = sum(v["n_trials"] for v in stats["evals"].values())
        expected = len(tasks) * args.samples if tasks is not None else data["n_total_trials"]
        print(f"Graded {graded}/{expected}, errors {stats['n_errored_trials']}. See {result}")
        for evaluation in stats["evals"].values():
            print("Harbor metrics:", json.dumps(evaluation["metrics"]))
        if stats["n_errored_trials"] or graded != expected or stats["n_completed_trials"] != expected:
            raise SystemExit("Incomplete evaluation. Inspect the trial logs before comparing scores.")


if __name__ == "__main__":
    try:
        main()
    except HTTPError as exc:
        sys.exit(f"Model listing failed (HTTP {exc.code}). Check TB_BASE_URL and TB_API_KEY.")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"Terminal-Bench failed: {exc}")
