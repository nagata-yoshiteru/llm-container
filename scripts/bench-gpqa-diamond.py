#!/usr/bin/env python3
"""GPQA Diamond on a private OpenAI-compatible head. Python 3.9+, no Docker.

    export TB_BASE_URL=http://192.168.207.151:8910/v1  # replace with head
    # Optional: TB_MODEL, TB_API_KEY
    ./scripts/bench-gpqa-diamond.py check  # verify model and data, no generation
    ./scripts/bench-gpqa-diamond.py smoke  # first question
    ./scripts/bench-gpqa-diamond.py full --concurrency 4
    ./scripts/bench-gpqa-diamond.py full --concurrency 4 --resume results/gpqa-diamond/<run>

GPQA (c) Irving David Rein, CC BY 4.0, https://github.com/idavidrein/gpqa
https://creativecommons.org/licenses/by/4.0/ . Keep examples private. The
authors' archive is fetched into memory unless --csv is given. Only questions
and shuffled options go to the head. Do not publish prompts or generations.

Local zero-shot, closed-book accuracy, one attempt per question. Inspired by
https://github.com/openai/simple-evals/blob/main/gpqa_eval.py . Score only
the final answer line. Truncation and format errors count as misses. API
errors leave the run incomplete. Resume retries only missing or failed calls.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen
import zipfile


MODEL = "DeepSeek-V4.1-Flash-1214-DERISKED-FP8"
RUNS = Path(__file__).resolve().parents[1] / "results" / "gpqa-diamond"
REV = "56686c06f5e19865c153de0fdb11be3890014df7"
ARCHIVE = f"https://raw.githubusercontent.com/idavidrein/gpqa/{REV}/dataset.zip"
ARCHIVE_SHA256 = "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc"
CSV_SHA256 = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
DOMAINS = {"Chemistry": 93, "Physics": 86, "Biology": 19}
LETTERS = "ABCD"


def load_questions(path, seed):
    if path:
        data = path.read_bytes()
    else:
        with urlopen(ARCHIVE, timeout=60) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Unexpected GPQA archive checksum")
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            # Public download instructions in the authors' README.
            data = bundle.read("dataset/gpqa_diamond.csv", pwd=b"deserted-untie-orchid")
    if hashlib.sha256(data).hexdigest() != CSV_SHA256:
        raise ValueError("Expected the original gpqa_diamond.csv from " + REV)
    rng = random.Random(seed)
    questions = []
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        options = [row["Correct Answer"]] + [row[f"Incorrect Answer {i}"] for i in range(1, 4)]
        order = rng.sample(range(4), 4)
        choices = "\n".join(f"{letter}) {options[i]}" for letter, i in zip(LETTERS, order))
        prompt = (
            "Answer the following multiple choice question. Think step by step before answering. "
            "On the last line write 'Answer: X' without quotes, replacing X with A, B, C or D.\n\n"
            f"{row['Question']}\n\n{choices}"
        )
        questions.append((row["High-level domain"], prompt, LETTERS[order.index(0)]))
    if Counter(q[0] for q in questions) != DOMAINS:
        raise ValueError("Unexpected GPQA Diamond domain counts")
    return questions


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def api(base, route, body=None):
    headers = {"Content-Type": "application/json"}
    if os.getenv("TB_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["TB_API_KEY"]
    payload = json.dumps(body).encode() if body else None
    request = Request(base + route, data=payload, headers=headers)
    with build_opener(NoRedirect).open(request, timeout=3600 if body else 20) as response:
        return json.load(response)


def extract(content):
    # Ignore reasoning fields and earlier mentions of individual options.
    line = (content or "").strip().split("\n")[-1].replace("**", "")
    match = re.fullmatch(r"Answer\s*:\s*\$?([A-D])\$?\.?", line, re.I)
    return match[1].upper() if match else None


def evaluate(base, settings, question):
    domain, prompt, gold = question
    start = time.monotonic()
    result = {"domain": domain, "status": "error"}
    try:
        body = dict(settings, messages=[{"role": "user", "content": prompt}])
        reply = api(base, "/chat/completions", body)
        choice = reply["choices"][0]
        finish = choice["finish_reason"]
        if finish == "length":
            result["status"] = "truncated"
        elif finish == "stop":
            answer = extract(choice["message"]["content"])
            result["status"] = "invalid" if not answer else ("correct" if answer == gold else "wrong")
        else:
            result["error"] = "unexpected finish_reason"
        usage = reply.get("usage") or {}
        for name in ("prompt_tokens", "completion_tokens"):
            if isinstance(usage.get(name), int):
                result[name] = usage[name]
    except HTTPError as exc:
        result["error"] = f"HTTP {exc.code}"
    except (HTTPException, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        result["error"] = type(exc).__name__
    result["seconds"] = round(time.monotonic() - start, 2)
    return result


def summary(rows, total):
    counts = Counter(r["status"] for r in rows)
    done = len(rows) - counts["error"]
    return {
        "correct": counts["correct"], "total": total, "completed": done,
        "accuracy_pct": round(100 * counts["correct"] / total, 2) if done == total else None,
        "invalid": counts["invalid"], "truncated": counts["truncated"], "errors": counts["error"],
    }


def run(args, questions):
    settings = dict(model=args.model, max_tokens=args.max_tokens, temperature=0,
                    stream=False, chat_template_kwargs={"thinking": True})
    config = dict(protocol=1, dataset_sha256=CSV_SHA256, seed=args.seed, suite=args.suite,
                  base_url=args.base_url, concurrency=args.concurrency, settings=settings)
    job = args.resume or RUNS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ-") + args.suite)
    path = job / "result.json"
    rows = {}
    if args.resume:
        saved = json.loads(path.read_text())
        if saved["config"] != config:
            raise SystemExit("Resume requires the same suite, endpoint, model, seed, concurrency and token limit.")
        rows = saved["items"]
    else:
        job.mkdir(parents=True, exist_ok=False)
    print(f"Results: {path}", flush=True)
    totals = Counter(q[0] for q in questions)

    def save():
        overall = summary(rows.values(), len(questions))
        domains = {d: summary([r for r in rows.values() if r["domain"] == d], n)
                   for d, n in totals.items()}
        report = dict(config=config, overall=overall, domains=domains, items=rows)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(path)
        return overall, domains

    overall, domains = save()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        jobs = {}
        for i, question in enumerate(questions, 1):
            key = str(i)
            if key not in rows or rows[key]["status"] == "error":
                jobs[pool.submit(evaluate, args.base_url, settings, question)] = key
        try:
            for completed, future in enumerate(as_completed(jobs), 1):
                key = jobs[future]
                row = rows[key] = future.result()
                overall, domains = save()
                print(f"[{completed}/{len(jobs)}] #{key} {row['domain']} "
                      f"{row['status']} {row.get('error', '')} {row['seconds']}s", flush=True)
        finally:
            for future in jobs:
                future.cancel()
    for label, stats in [("Overall", overall), *domains.items()]:
        print(label, json.dumps(stats))
    if overall["completed"] != len(questions):
        raise SystemExit(f"Incomplete run. Fix the API and rerun with --resume {job}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=("check", "smoke", "full"), nargs="?", default="check")
    parser.add_argument("--base-url", default=os.getenv("TB_BASE_URL"))
    parser.add_argument("--model", default=os.getenv("TB_MODEL", MODEL))
    parser.add_argument("--csv", type=Path, help="Local unmodified gpqa_diamond.csv for offline use")
    parser.add_argument("--seed", type=int, default=0, help="Choice permutation seed (default 0)")
    parser.add_argument("--concurrency", type=int, default=1, help="Simultaneous requests (default 1)")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--resume", type=Path, help="Run directory containing result.json")
    args = parser.parse_args()
    args.base_url = (args.base_url or "").rstrip("/")
    url = urlsplit(args.base_url)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment or not url.path.endswith("/v1")):
        parser.error("Set TB_BASE_URL or --base-url to the private head's HTTP(S) /v1 URL.")
    if not args.model or min(args.concurrency, args.max_tokens) < 1:
        parser.error("Specify a model and positive concurrency and token limits.")
    if args.resume and args.suite == "check":
        parser.error("--resume needs smoke or full")
    os.umask(0o077)
    if args.model not in [entry["id"] for entry in api(args.base_url, "/models")["data"]]:
        parser.error("Model missing from /models. Check TB_MODEL or --model.")
    questions = load_questions(args.csv, args.seed)
    print(f"GPQA Diamond: {len(questions)} questions verified, model: {args.model}", flush=True)
    if args.suite != "check":
        run(args, questions[:1] if args.suite == "smoke" else questions)


if __name__ == "__main__":
    try:
        main()
    except HTTPError as exc:
        sys.exit(f"GPQA setup failed: HTTP {exc.code} from {urlsplit(exc.url).hostname}")
    except (HTTPException, OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(f"GPQA setup or result file error: {exc}")
