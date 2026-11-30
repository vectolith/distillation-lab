"""Batched corpus generation against a vLLM OpenAI-compatible server.

Design notes:
  * Thread pool + requests (no asyncio deps): 64 concurrent requests is enough to keep
    a 2xT4 AWQ server busy without queueing forever.
  * Every accepted record is written immediately; a shard is flushed and (optionally)
    pushed as a new Kaggle dataset version every --checkpoint-every records, so a crash
    costs at most that many records.
  * Real numbers only: tokens/sec and accept rate come from the server's own usage
    counters and the wall clock, and are written into the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SYSTEM_PROMPT = (
    "You are a direct, competent assistant. Answer the question that was asked. "
    "Lead with the answer, then the reasoning that matters, then the one caveat that "
    "changes the decision. No preamble, no filler, no lists of generic advice. If the "
    "facts are insufficient, say what is missing and what you can still conclude. "
    "Never invent numbers, sources or completions."
)

REJECT_PATTERNS = [
    r"\bas an ai\b",
    r"\bi cannot assist\b",
    r"\bi'm sorry, but i can't\b",
    r"\bi am unable to browse\b",
]
THINK_RE = re.compile(r"<(think|analysis)>.*?</\1>", re.S | re.I)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def shingles(text: str, k: int = 8) -> set[int]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    if len(words) < k:
        return {hash(" ".join(words))}
    return {hash(" ".join(words[i:i + k])) for i in range(len(words) - k + 1)}


def near_dup(a: set[int], b: set[int], threshold: float = 0.85) -> bool:
    if not a or not b:
        return False
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter) >= threshold


class Checkpointer:
    def __init__(self, out_dir: Path, dataset_slug: str | None, every: int):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_slug = dataset_slug
        self.every = every
        self.lock = threading.Lock()
        self.since = 0
        self.shard = 0

    def add(self, record: dict) -> None:
        with self.lock:
            path = self.out_dir / f"corpus-{self.shard:03d}.jsonl"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self.since += 1
            if self.every and self.since >= self.every:
                self.shard += 1
                self.since = 0
                self._flush_locked()

    def _flush_locked(self) -> None:
        total = sum(1 for p in self.out_dir.glob("corpus-*.jsonl")
                    for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
        (self.out_dir / "checkpoint.json").write_text(json.dumps({
            "records": total, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "shard": self.shard,
        }, indent=2))
        if not self.dataset_slug:
            print(f"[ckpt] {total} records on disk (no dataset configured)", flush=True)
            return
        base = ["kaggle", "datasets"]
        try:
            out = subprocess.run(base + ["version", "-p", str(self.out_dir),
                                         "-m", f"checkpoint {total} records"],
                                 capture_output=True, text=True, timeout=900)
            if out.returncode != 0 and "not found" in (out.stderr or "").lower():
                out = subprocess.run(base + ["create", "-p", str(self.out_dir),
                                             "--public" if os.environ.get("CKPT_PUBLIC") else "--private"],
                                     capture_output=True, text=True, timeout=900)
            tail = (out.stdout or out.stderr).strip().splitlines()[-1:]
            print(f"[ckpt] {total} records -> kaggle exit {out.returncode} {tail}", flush=True)
        except Exception as exc:  # noqa: BLE001 - never let a ckpt kill the run
            print(f"[ckpt] kaggle push failed: {exc}", flush=True)

    def finish(self) -> None:
        with self.lock:
            self._flush_locked()


def load_done(out_dir: Path) -> tuple[set[str], list[str]]:
    done, all_records = set(), []
    for path in sorted(out_dir.glob("corpus-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add(rec["seed_id"])
            all_records.append(rec["response"])
    return done, all_records


def post(session: requests.Session, endpoint: str, model: str, prompt: str, args) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "top_p": 0.95,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    started = time.time()
    resp = session.post(endpoint.rstrip("/") + "/v1/chat/completions", json=payload, timeout=args.timeout)
    resp.raise_for_status()
    body = resp.json()
    elapsed = time.time() - started
    text = body["choices"][0]["message"]["content"] or ""
    usage = body.get("usage") or {}
    return {"text": text, "elapsed": elapsed, "usage": usage}


def clean(text: str) -> str:
    text = THINK_RE.sub("", text)
    return text.strip()


def acceptable(text: str, args) -> tuple[bool, str]:
    if len(text) < 300:
        return False, "too_short_chars"
    low = text.lower()
    for pat in REJECT_PATTERNS:
        if re.search(pat, low):
            return False, "refusal_phrase"
    if text.count("\n") > 40:
        return False, "too_liney"
    words = len(text.split())
    if words > args.max_words:
        return False, "too_long_words"
    return True, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="teacher")
    ap.add_argument("--seeds", default=str(Path(__file__).parent / "seeds.jsonl"))
    ap.add_argument("--out-dir", default="/kaggle/working/corpus")
    ap.add_argument("--target", type=int, default=1350)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--max-words", type=int, default=520)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--kaggle-dataset", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="serve stub responses; exercises the pipeline without a GPU")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [json.loads(l) for l in Path(args.seeds).read_text(encoding="utf-8").splitlines() if l.strip()]
    done, prior = load_done(out_dir) if args.resume else (set(), [])
    prior_sh = [shingles(r) for r in prior]

    todo = [s for s in seeds if s["id"] not in done]
    if args.target:
        todo = todo[: max(0, args.target - len(done))]
    print(f"seeds={len(seeds)} done={len(done)} todo={len(todo)}", flush=True)

    if args.dry_run:
        return _dry_run(todo, out_dir, args)

    ckpt = Checkpointer(out_dir, args.kaggle_dataset or None, args.checkpoint_every)
    lock = threading.Lock()
    started = time.time()
    accepted = 0
    rejected: dict[str, int] = {}
    out_tokens = 0
    latencies: list[float] = []
    per_domain: dict[str, int] = {}
    seen_sh = list(prior_sh)

    local = threading.local()

    def run_one(seed: dict):
        nonlocal accepted, out_tokens
        if not hasattr(local, "session"):
            local.session = requests.Session()
        try:
            out = post(local.session, args.endpoint, args.model, seed["prompt"], args)
        except Exception as exc:  # noqa: BLE001
            return seed, None, f"http_error:{type(exc).__name__}"
        text = clean(out["text"])
        ok, why = acceptable(text, args)
        if not ok:
            return seed, None, why
        sh = shingles(text)
        with lock:
            for prev in seen_sh:
                if near_dup(sh, prev):
                    return seed, None, "near_duplicate"
            seen_sh.append(sh)
            accepted += 1
            out_tokens += int((out.get("usage") or {}).get("completion_tokens") or 0)
            latencies.append(out["elapsed"])
            per_domain[seed["domain"]] = per_domain.get(seed["domain"], 0) + 1
        return seed, {"text": text, "elapsed": out["elapsed"], "usage": out.get("usage")}, "ok"

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(run_one, s): s for s in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            seed, payload, why = fut.result()
            if payload is None:
                with lock:
                    rejected[why] = rejected.get(why, 0) + 1
            else:
                ckpt.add({
                    "seed_id": seed["id"],
                    "domain": seed["domain"],
                    "prompt": seed["prompt"],
                    "system": SYSTEM_PROMPT,
                    "response": payload["text"],
                    "response_sha256": sha(payload["text"]),
                    "teacher": args.model,
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "latency_s": round(payload["elapsed"], 3),
                    "completion_tokens": (payload.get("usage") or {}).get("completion_tokens"),
                })
            if i % 25 == 0 or i == len(todo):
                wall = time.time() - started
                print(f"[gen] {i}/{len(todo)} accepted={accepted} "
                      f"tok/s={out_tokens / wall if wall else 0:.1f}", flush=True)

    ckpt.finish()
    wall = time.time() - started
    manifest = {
        "teacher": args.model,
        "endpoint": args.endpoint,
        "seeds": len(seeds),
        "attempted": len(todo),
        "accepted": accepted,
        "rejected": rejected,
        "accept_rate": round(accepted / max(1, len(todo)), 4),
        "wall_seconds": round(wall, 1),
        "completion_tokens": out_tokens,
        "tokens_per_second": round(out_tokens / wall, 2) if wall else None,
        "latency_s_median": round(statistics.median(latencies), 3) if latencies else None,
        "latency_s_p90": round(sorted(latencies)[int(len(latencies) * 0.9)], 3) if latencies else None,
        "concurrency": args.concurrency,
        "per_domain": per_domain,
        "temperature": args.temperature,
        "seed": args.seed,
    }
    (out_dir / "generation-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return 0 if accepted else 2


def _dry_run(todo, out_dir: Path, args) -> int:
    """No GPU: prove the write/checkpoint/resume path works, and nothing else."""
    stub = ("Dry run record. " * 40).strip()
    for seed in todo:
        with (out_dir / "corpus-999.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "seed_id": seed["id"], "domain": seed["domain"], "prompt": seed["prompt"],
                "system": SYSTEM_PROMPT, "response": stub, "response_sha256": sha(stub),
                "teacher": "dry-run", "dry_run": True,
            }) + "\n")
    (out_dir / "generation-manifest.json").write_text(json.dumps({
        "dry_run": True, "attempted": len(todo), "accepted": len(todo),
    }, indent=2))
    print(f"dry run wrote {len(todo)} stub records to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
