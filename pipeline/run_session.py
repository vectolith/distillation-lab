"""End-to-end Kaggle session driver.

    probe teachers -> generate corpus -> train ash-prime -> train fyr-prima
    -> eval both -> pack artifacts

Every step is a subprocess so GPU memory is released between phases, and every
number printed here is measured in this session, not estimated.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent

CANDIDATES = [
    {
        "name": "Qwen3-30B-A3B-Instruct-2507-AWQ",
        "model": "cpatonn/Qwen3-30B-A3B-Instruct-2507-AWQ",
        "tp": 2, "quant": "awq", "max_len": 6144,
    },
    {
        "name": "Qwen3-14B-AWQ",
        "model": "Qwen/Qwen3-14B-AWQ",
        "tp": 1, "quant": "awq", "max_len": 6144,
    },
    {
        "name": "Qwen3-4B-Instruct-2507",
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "tp": 1, "quant": None, "max_len": 6144,
    },
]

STUDENTS = [
    {"student": "ash-prime", "model_id": "Qwen/Qwen3-4B-Instruct-2507", "lr": 1.5e-4, "seed": 11},
    {"student": "fyr-prima", "model_id": "Qwen/Qwen3-1.7B", "lr": 2e-4, "seed": 29},
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_health(port: int, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=5)
            if r.status_code == 200:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    return False


def benchmark(port: int, model: str, n: int = 20, max_tokens: int = 256) -> float:
    from concurrent.futures import ThreadPoolExecutor
    prompts = [f"Explain the trade-off in sentence {i} about caching in a small service, concretely." for i in range(n)]

    def one(p):
        r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": max_tokens, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=900)
        r.raise_for_status()
        return (r.json().get("usage") or {}).get("completion_tokens") or 0

    started = time.time()
    with ThreadPoolExecutor(max_workers=n) as pool:
        tokens = sum(pool.map(one, prompts))
    return tokens / (time.time() - started)


def probe(cand: dict, log_dir: Path) -> dict | None:
    for v1 in ("1", "0"):
        port = 8000
        cmd = ["vllm", "serve", cand["model"], "--served-model-name", "teacher",
               "--tensor-parallel-size", str(cand["tp"]),
               "--dtype", "float16", "--gpu-memory-utilization", "0.88",
               "--max-model-len", str(cand["max_len"]),
               "--max-num-seqs", "32" if cand["tp"] > 1 else "12",
               "--port", str(port), "--enforce-eager", "--disable-log-requests"]
        if cand["quant"]:
            cmd += ["--quantization", cand["quant"]]
        env = dict(os.environ, VLLM_USE_V1=v1)
        logf = log_dir / f"vllm-{cand['name']}-v1{v1}.log"
        log(f"probe {cand['name']} (VLLM_USE_V1={v1}) -> {logf.name}")
        with logf.open("w") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
            try:
                if not wait_health(port, 1800):
                    raise RuntimeError("server never became healthy")
                tps = benchmark(port, "teacher")
                log(f"  {cand['name']} healthy, {tps:.1f} tok/s at 20 concurrent")
                return {"candidate": cand, "tokens_per_second": round(tps, 2),
                        "vllm_use_v1": v1, "log": str(logf)}
            except Exception as exc:  # noqa: BLE001
                log(f"  failed: {exc}")
                tail = logf.read_text(errors="ignore").strip().splitlines()[-15:]
                for line in tail:
                    log("   | " + line)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                time.sleep(8)
    return None


def start_server(cand: dict, log_dir: Path, v1: str = "1") -> subprocess.Popen:
    cmd = ["vllm", "serve", cand["model"], "--served-model-name", "teacher",
           "--tensor-parallel-size", str(cand["tp"]),
           "--dtype", "float16", "--gpu-memory-utilization", "0.88",
           "--max-model-len", str(cand["max_len"]),
           "--max-num-seqs", "64" if cand["tp"] > 1 else "20",
           "--port", "8000", "--enforce-eager", "--disable-log-requests"]
    if cand["quant"]:
        cmd += ["--quantization", cand["quant"]]
    fh = (log_dir / "vllm-serve.log").open("w")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                            env=dict(os.environ, VLLM_USE_V1=v1))


def run(cmd: list[str]) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--seeds", default=str(HERE / "seeds.jsonl"))
    ap.add_argument("--target", type=int, default=1350)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--only", default="", help="comma list: probe,generate,train,eval")
    ap.add_argument("--kaggle-dataset", default=os.environ.get("CORPUS_DATASET", ""))
    ap.add_argument("--checkpoint-every", type=int, default=250,
                    help="Corpus checkpoint interval in records. Colab uses 100.")
    ap.add_argument("--force", action="store_true",
                    help="Re-train students that already finished and re-run finished evals.")
    ap.add_argument("--single-gpu", action="store_true",
                    help="Single T4 (Colab free): drop the 2-GPU teacher, tp=1 only, lower concurrency.")
    args = ap.parse_args()

    if args.single_gpu:
        # 16 GB total: the 30B-AWQ teacher needs tp=2 and cannot fit. Probe tp=1 teachers only.
        global CANDIDATES
        CANDIDATES = [c for c in CANDIDATES if c["tp"] == 1]
        args.concurrency = min(args.concurrency, 16)
        log(f"single-gpu mode: teachers={[c['name'] for c in CANDIDATES]} concurrency={args.concurrency}")

    work = Path(args.work)
    log_dir = work / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    corpus = work / "corpus"
    students = work / "students"
    steps = [s.strip() for s in args.only.split(",") if s.strip()] or ["probe", "generate", "train", "eval"]

    chosen = None
    if "probe" in steps:
        for cand in CANDIDATES:
            res = probe(cand, log_dir)
            if res:
                chosen = res
                break
        (work / "teacher-probe.json").write_text(json.dumps(chosen, indent=2, default=str))
        if not chosen:
            log("no teacher candidate served; stopping")
            return 3
        log(f"chosen teacher: {chosen['candidate']['name']} @ {chosen['tokens_per_second']} tok/s")

    if "generate" in steps:
        if chosen is None:
            chosen = json.loads((work / "teacher-probe.json").read_text())
        proc = start_server(chosen["candidate"], log_dir, chosen.get("vllm_use_v1", "1"))
        try:
            if not wait_health(8000, 1800):
                raise RuntimeError("teacher did not come back up for generation")
            run([sys.executable, str(HERE / "generate_corpus_vllm.py"),
                 "--endpoint", "http://127.0.0.1:8000", "--model", "teacher",
                 "--seeds", args.seeds, "--out-dir", str(corpus), "--target", str(args.target),
                 "--concurrency", str(args.concurrency), "--resume",
                 "--checkpoint-every", str(args.checkpoint_every),
                 "--kaggle-dataset", args.kaggle_dataset or ""])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(10)  # vLLM releases both GPUs when the process exits

    if "train" in steps:
        for s in STUDENTS:
            out_dir = students / s["student"]
            done = (out_dir / "metrics.json").exists() and (out_dir / "adapter" / "adapter_model.safetensors").exists()
            if done and not args.force:
                log(f"{s['student']}: already trained, skipping (use --force to redo)")
                continue
            resume = (out_dir / "checkpoints").is_dir() and any(
                p.name.startswith("checkpoint-") for p in (out_dir / "checkpoints").iterdir())
            cmd = [sys.executable, str(HERE / "train_student.py"),
                   "--student", s["student"], "--model-id", s["model_id"],
                   "--corpus-dir", str(corpus), "--out-dir", str(students),
                   "--lr", str(s["lr"]), "--seed", str(s["seed"])]
            if resume:
                log(f"{s['student']}: found checkpoints, resuming")
                cmd.append("--resume")
            run(cmd)

    if "eval" in steps:
        for s in STUDENTS:
            if (students / s["student"] / "eval.json").exists() and not args.force:
                log(f"{s['student']}: eval.json already present, skipping (use --force to redo)")
                continue
            run([sys.executable, str(HERE / ".." / "eval" / "run_eval_student.py"),
                 "--student", s["student"], "--model-id", s["model_id"],
                 "--adapter", str(students / s["student"] / "adapter"),
                 "--out", str(students / s["student"] / "eval.json")])

    # pack every artifact a human will need, and a summary built from real files
    summary = {"packed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for name in ("teacher-probe.json", "corpus/generation-manifest.json"):
        p = work / name
        if p.exists():
            summary[name] = json.loads(p.read_text())
    for s in STUDENTS:
        m = students / s["student"] / "metrics.json"
        e = students / s["student"] / "eval.json"
        summary[s["student"]] = {
            "metrics": json.loads(m.read_text()) if m.exists() else None,
            "eval_flags": (json.loads(e.read_text()).get("flag_counts") if e.exists() else None),
        }
    (work / "run-summary.json").write_text(json.dumps(summary, indent=2, default=str))

    for s in STUDENTS:
        src = students / s["student"]
        if not src.exists():
            continue
        zpath = work / f"{s['student']}-adapter.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in (src / "adapter").rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(src))
            for extra in ("metrics.json", "eval.json"):
                if (src / extra).exists():
                    zf.write(src / extra, extra)

    log(json.dumps({k: v for k, v in summary.items() if k != "packed_at"}, indent=2, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
