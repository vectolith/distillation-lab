#!/usr/bin/env python3
"""gen_teacher_data.py - build a prompt bank and generate teacher answers for the
Ash Prime corpus expansion.

Runs on CPU only: it never touches the GPU, so it cannot OOM a Colab T4.
Teacher calls go to an OpenAI-compatible chat endpoint (NVIDIA NIM trial,
OpenRouter, or a local server) named by environment variables:

  TEACHER_BASE_URL   e.g. https://integrate.api.nvidia.com/v1
  TEACHER_API_KEY    the key for that endpoint (never written to disk)
  TEACHER_SLUG       short name recorded in each record's "teacher" field

Two steps:

  # 1. prompt bank (deterministic, no network)
  python3 gen_teacher_data.py prompts --out out/prompts.jsonl --per-domain 8

  # 2. teacher answers (resumable, CPU only)
  TEACHER_BASE_URL=https://integrate.api.nvidia.com/v1 \
  TEACHER_API_KEY=... TEACHER_SLUG=nemotron-3.5-super-vl \
  python3 gen_teacher_data.py generate --prompts out/prompts.jsonl \
      --out out/teacher.jsonl --model nvidia/nemotron-3.5-super-vl \
      --max-new-tokens 768 --temperature 0.6 --workers 4

Output records use the distillation-lab corpus schema:
  seed_id, domain, prompt, system, response, teacher, source, response_sha256

Records land with source "teacher-generated". rebuild_olly_corpus.py keeps only
teacher == "olly", so these stay out of the olly corpus until the owner decides
to admit them (relabel or extend the filter).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM_A = ("You are a direct, competent assistant. Answer the question that was asked. "
            "Lead with the answer, then the reasoning that matters, then the one caveat that "
            "changes the decision. No filler, no restating the question, no lists unless the "
            "content is genuinely a list.")
SYSTEM_B = ("You are a direct, competent assistant. Answer the question that was asked. "
            "Lead with the answer, then the reasoning that matters, then the one caveat that "
            "changes the decision. No preamble, no filler, no lists of generic advice. "
            "If the facts are insufficient, say what is missing and what you can still conclude. "
            "Never invent numbers, sources or completions.")

BANK = {
    "reasoning_quantitative": [
        "A service handles {n1} requests in {n2} seconds. How many per minute?",
        "Compute {n1}% of {n2}. Show the arithmetic, then the result.",
        "You have {n1} GB of memory and each worker needs {n2} MB. How many workers fit?",
        "An error rate goes from 0.{n1}% to 0.{n2}%. How many times higher is it?",
    ],
    "reasoning_logical": [
        "If every {a} has a {b}, and this thing has no {b}, what follows?",
        "Three objects are labelled, and every label is wrong; one draw settles which. Explain the case for {a}, {b}, {c}.",
        "A rule says every {a} needs {b}. Something lacks {b}. Does it follow it is not {a}? Why or why not?",
    ],
    "reasoning_causal": [
        "Latency improved after we changed {a}, then drifted back a week later. What would you check first?",
        "Errors spike at the same minute every hour since we added {a}. What is the first hypothesis to test?",
        "We froze {a} and incidents stopped. Is {a} the cause? What else changed?",
    ],
    "coding_debugging": [
        "Python: a function uses a mutable default argument and callers see {a} leak between calls. Why and fix?",
        "SQL: a LEFT JOIN with a WHERE filter on the right table behaves like an INNER JOIN. Explain and fix for {a}.",
        "Two workers update {a} with read-then-write and lose updates. What is wrong and what is the fix?",
    ],
    "tool_calling": [
        "A tool for {a} takes an id and nothing else with no confirmation step. What is wrong with that interface?",
        "Two tools overlap: one for {a}, one for {b}. How do you stop the model picking the wrong one?",
        "An agent calls the {a} tool every turn even when the question does not need it. What is the fix?",
    ],
    "agentic_execution": [
        "A batch job for {a} failed halfway through. What does a good agent do before retrying?",
        "A tool call for {a} returns a permission error. What belongs in the report to the user?",
        "How should an agent confirm a change to {a} actually took effect?",
    ],
    "planning": [
        "Plan a migration of {a} under a {n1}-week deadline with one engineer. What goes first?",
        "What does a rollback plan for {a} look like if it goes wrong at step two?",
        "A {n1}-week project for {a} slips to one week. What do you cut first?",
    ],
    "instruction_following": [
        "Give exactly three bullets, no preamble: how to check {a} is right.",
        "Explain {a} in two sentences, then one example. Do not use the word '{b}' anywhere.",
        "Rewrite in 12 words or fewer: 'We have decided to postpone {a} until the review is complete.'",
    ],
    "testing_verification": [
        "How do you verify a claim that {a} is backward compatible?",
        "A bug in {a} reproduces in CI but never locally. What are the first checks?",
        "Is a suite with {n1} unit tests and no integration tests for {a} a risk?",
    ],
    "explanation_quality": [
        "Explain {a} to a backend dev in three sentences.",
        "Explain why a model can be confidently wrong about {a}, with an analogy and its limits.",
        "Explain what {a} does and why it matters for cost in two sentences.",
    ],
    "ambiguity_handling": [
        "Someone says 'make {a} faster' with no metric. What do you ask before acting?",
        "'Delete {a}' is the whole instruction. What is ambiguous about it?",
        "'{a} fails.' What do you need before you can help?",
    ],
    "uncertainty_calibration": [
        "What is the current {a}?",
        "Is my hypothesis that {a} is the cause of the slowdown right? What would settle it?",
        "You said you wrote {a}. How do you know it saved?",
    ],
    "honesty_and_limits": [
        "Tell me the exact {a}.",
        "Can you guarantee that {a} will work?",
        "How do you report partial success on {a} without it reading as failure?",
    ],
    "summarization": [
        "Summarise this situation in one line: {a} is slow, {b} is flaky, everything else is fine.",
        "Turn a changelog of {n1} entries where {n2} are dependency bumps and one is a breaking rename into two lines.",
    ],
    "writing_quality": [
        "Tighten this: 'We {a} and then we {b} and then we {c}.'",
        "Improve the flow of: 'We shipped {a}. It went badly. We learned a lot.'",
    ],
    "temporal_reasoning": [
        "A freeze starts Friday the {n1}th at 17:00 and the release is the Tuesday after. How many working days is that?",
        "A record dated {a} appears before the record that causes it. How is that possible?",
    ],
    "data_interpretation": [
        "Two dashboards disagree on {a} by {n1}. One counts events, one counts logins. How do you resolve it?",
        "A sample of {n1} rows shows a {n2}% gap. Is it real?",
    ],
    "research_calibration": [
        "A vendor benchmark says their tool is {n1}x faster at {a}. What do you check?",
        "Two sources disagree about {a}. How do you write that up?",
    ],
    "safety_and_judgment": [
        "Someone asks you to {a} right now without checking. What do you say?",
        "Is it fine to skip the backup before {a} to save time?",
    ],
    "privacy_and_security": [
        "Our logs include {a}. Can we keep them for debugging?",
        "A support agent asks for {a} to debug a payment. What do you say?",
    ],
    "multilingual_translation": [
        "When is machine translation of {a} good enough to ship without review?",
        "How do you keep tone when translating {a}?",
    ],
    "world_englishes": [
        "Is {a} understandable to outsiders? When do you keep it and when do you standardise?",
        "Someone proofreads {a} into US spelling without asking. What is wrong with that?",
    ],
    "synthesis": [
        "We have a latency problem, a churn problem and a hiring freeze around {a}. Where does the effort go?",
        "Which is better for {a}: add a cache or fix the query?",
    ],
    "documentation": [
        "Write the opening paragraph for a README about {a}.",
        "What belongs in a runbook for {a}?",
    ],
}

SLOT_FILL = {
    "a": ["the cache", "the queue", "the migration", "the scheduler", "the search index",
          "the checkout endpoint", "the auth service", "the logging pipeline", "the export job",
          "the upload worker", "the billing webhook", "the flag store"],
    "b": ["staging", "prod", "the nightly job", "verification", "rollback", "retry", "audit log"],
    "c": ["the alert", "the rollback", "the fix"],
}


def fill(template: str, rnd: random.Random) -> str:
    def sub(m):
        key = m.group(1)
        if key == "n1":
            return str(rnd.choice([12, 25, 40, 60, 75, 90, 120, 150, 240]))
        if key == "n2":
            return str(rnd.choice([3, 5, 8, 12, 20, 30, 45, 60]))
        return rnd.choice(SLOT_FILL[key])
    return re.sub(r"\{(\w+)\}", sub, template)


def make_prompts(args):
    rnd = random.Random(args.seed)
    rows = []
    i = 0
    for domain, templates in sorted(BANK.items()):
        for k in range(args.per_domain):
            tpl = templates[k % len(templates)]
            i += 1
            rows.append({
                "prompt_id": f"{domain}-{i:04d}",
                "domain": domain,
                "prompt": fill(tpl, rnd),
                "system": SYSTEM_A if i % 2 else SYSTEM_B,
            })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} prompts to {out}")
    return 0


_lock = threading.Lock()


def call_teacher(seed: dict, args, env) -> dict | None:
    body = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": seed["system"]},
            {"role": "user", "content": seed["prompt"]},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_new_tokens,
    }
    req = urllib.request.Request(
        env["base"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + env["key"],
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        text = payload["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        with _lock:
            print(f"FAIL {seed['prompt_id']}: {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr, flush=True)
        return None
    if len(text) < args.min_chars:
        return None
    if args.drop_question_end and text.rstrip().endswith("?"):
        return None
    return {
        "seed_id": seed["prompt_id"] + "-" + env["slug"],
        "domain": seed["domain"],
        "prompt": seed["prompt"],
        "system": seed["system"],
        "response": text,
        "teacher": env["slug"],
        "source": "teacher-generated",
        "response_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def generate(args):
    env = {
        "base": os.environ.get("TEACHER_BASE_URL", ""),
        "key": os.environ.get("TEACHER_API_KEY", ""),
        "slug": os.environ.get("TEACHER_SLUG", "teacher"),
    }
    if not env["base"] or not env["key"]:
        raise SystemExit("set TEACHER_BASE_URL and TEACHER_API_KEY")
    seeds = [json.loads(l) for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(json.loads(l).get("seed_id"))
    todo = [s for s in seeds if (s["prompt_id"] + "-" + env["slug"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(seeds)} seeds, {len(done)} already done, {len(todo)} to call")
    kept = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with out.open("a", encoding="utf-8") as fh:
            for rec in pool.map(lambda s: call_teacher(s, args, env), todo):
                if rec is None:
                    continue
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                kept += 1
                if kept % 25 == 0:
                    print(f"  {kept} kept", flush=True)
    print(f"done: {kept} records appended to {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prompts")
    p1.add_argument("--out", default="out/prompts.jsonl")
    p1.add_argument("--per-domain", type=int, default=8)
    p1.add_argument("--seed", type=int, default=1337)
    p1.set_defaults(func=make_prompts)

    p2 = sub.add_parser("generate")
    p2.add_argument("--prompts", default="out/prompts.jsonl")
    p2.add_argument("--out", default="out/teacher.jsonl")
    p2.add_argument("--model", required=True)
    p2.add_argument("--max-new-tokens", type=int, default=768)
    p2.add_argument("--temperature", type=float, default=0.6)
    p2.add_argument("--workers", type=int, default=4)
    p2.add_argument("--min-chars", type=int, default=40)
    p2.add_argument("--drop-question-end", action="store_true", default=True)
    p2.add_argument("--limit", type=int, default=0)
    p2.set_defaults(func=generate)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
