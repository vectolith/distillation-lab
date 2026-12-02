"""Single-T4 Colab driver: corpus -> ash-prime -> fyr-prima -> push adapters.

No vLLM (it cannot install against Colab's torchvision). Generation runs through
pipeline/generate_corpus_hf.py with batching, training through
pipeline/train_student.py, and the finished adapters are pushed straight into the
two model repos so a dead session never costs the weights.

    python pipeline/colab_run.py --work /content/work --teacher Qwen/Qwen3-14B \
        --load-4bit --batch-size 8 --target 1350

Every phase is a subprocess, so GPU memory is released between them. Every skip
decision is made from files on disk, so re-running resumes instead of redoing.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# beta 3.0.0: both students re-based on the 8B Qwen3 target. 4-bit NF4 + QLoRA r=16 is
# what makes 8B fit a single 16 GB T4; max-len is decided by probe_8b.py, not assumed.
STUDENTS = [
        {"student": "ash-prime-8b", "repo": "ash-prime", "model_id": "Qwen/Qwen3-8B", "lr": 1.5e-4, "seed": 11},
        {"student": "fyr-prima-8b", "repo": "fyr-prima", "model_id": "Qwen/Qwen3-8B", "lr": 2e-4, "seed": 29},
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> int:
    log("$ " + " ".join(cmd))
    return subprocess.call(cmd, cwd=str(cwd) if cwd else None, env=env)


def count_records(corpus: Path) -> int:
    n = 0
    for p in sorted(corpus.glob("corpus-*.jsonl")):
        with p.open(encoding="utf-8") as fh:
            n += sum(1 for line in fh if line.strip())
    return n


def push_adapter(repo: str, student_dir: Path, work: Path) -> bool:
    token = os.environ.get("GH_TOKEN", "")
    if not token:
        log(f"{repo}: no GH_TOKEN, skipping push")
        return False
    clone = Path("/tmp") / f"push-{repo}"
    shutil.rmtree(clone, ignore_errors=True)
    url = f"https://x-access-token:{token}@github.com/vectolith/{repo}.git"
    if sh(["git", "clone", "--depth", "1", url, str(clone)]) != 0:
        log(f"{repo}: clone failed")
        return False
    adapter = student_dir / "adapter"
    if not adapter.is_dir():
        log(f"{repo}: no adapter dir")
        return False
    dst = clone / "adapter"
    dst.mkdir(parents=True, exist_ok=True)
    for f in adapter.rglob("*"):
        if f.is_file():
            target = dst / f.relative_to(adapter)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
    ev = clone / "eval"
    ev.mkdir(exist_ok=True)
    for extra in ("metrics.json", "eval.json"):
        p = student_dir / extra
        if p.exists():
            shutil.copy2(p, ev / extra)
    env = dict(os.environ, GIT_AUTHOR_NAME="vectolith", GIT_AUTHOR_EMAIL="vectolith@users.noreply.github.com",
               GIT_COMMITTER_NAME="vectolith", GIT_COMMITTER_EMAIL="vectolith@users.noreply.github.com")
    # -f: adapter weights must land even if a .gitignore or global rule excludes them
    sh(["git", "add", "-f", "-A"], cwd=clone, env=env)
    rc = sh(["git", "commit", "-q", "-m", f"adapter: trained on {count_records(work / 'corpus')} distilled records"], cwd=clone, env=env)
    if rc != 0:
        log(f"{repo}: nothing to commit")
        return False
    ok = sh(["git", "push", "-q", "origin", "HEAD:main"], cwd=clone, env=env) == 0
    log(f"{repo}: push {'ok' if ok else 'FAILED'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/content/work")
    ap.add_argument("--teacher", default="Qwen/Qwen3-14B")
    ap.add_argument("--target", type=int, default=1350)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--drive", default="/content/drive/MyDrive/distillation-lab-work")
    ap.add_argument("--only", default="", help="comma list: generate,train,push")
    args = ap.parse_args()

    work = Path(args.work)
    corpus = work / "corpus"
    students = work / "students"
    logs = work / "logs"
    for d in (corpus, students, logs):
        d.mkdir(parents=True, exist_ok=True)
    drive = Path(args.drive) if Path(args.drive).is_dir() else None
    if drive:
        (drive / "corpus").mkdir(parents=True, exist_ok=True)
        (drive / "students").mkdir(parents=True, exist_ok=True)
        (drive / "logs").mkdir(parents=True, exist_ok=True)
    steps = [s.strip() for s in args.only.split(",") if s.strip()] or ["generate", "train", "push"]

    if "generate" in steps:
        have = count_records(corpus)
        log(f"corpus on disk: {have}/{args.target}")
        if have < args.target:
            cmd = [sys.executable, str(HERE / "generate_corpus_hf.py"),
                   "--model", args.teacher, "--out-dir", str(corpus),
                   "--checkpoint-every", str(args.checkpoint_every),
                   "--batch-size", str(args.batch_size)]
            if args.load_4bit:
                cmd.append("--load-4bit")
            if drive:
                cmd += ["--copy-to", str(drive / "corpus")]
            if sh(cmd) != 0:
                log("generation failed; keeping what is on disk")
        else:
            log("corpus complete, skipping generation")

    if "train" in steps:
        for s in STUDENTS:
            out_dir = students / s["student"]
            done = (out_dir / "metrics.json").exists() and (out_dir / "adapter" / "adapter_model.safetensors").exists()
            if done:
                log(f"{s['student']}: already trained, skipping")
            else:
                cmd = [sys.executable, str(HERE / "train_student.py"),
                       "--student", s["student"], "--model-id", s["model_id"],
                       "--corpus-dir", str(corpus), "--out-dir", str(students),
                       "--lr", str(s["lr"]), "--seed", str(s["seed"])]
                ckpts = sorted((out_dir / "checkpoints").glob("checkpoint-*")) \
                    if (out_dir / "checkpoints").is_dir() else []
                if ckpts:
                    log("%s: resuming from %s" % (s["student"], ckpts[-1].name))
                    cmd.append("--resume")
                if sh(cmd) != 0:
                    log(f"{s['student']}: training failed")
            if drive and out_dir.is_dir():
                shutil.copytree(out_dir, drive / "students" / s["student"], dirs_exist_ok=True)

    summary = {"packed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "corpus_records": count_records(corpus), "teacher": args.teacher}
    for s in STUDENTS:
        m = students / s["student"] / "metrics.json"
        e = students / s["student"] / "eval.json"
        summary[s["student"]] = {
            "metrics": json.loads(m.read_text()) if m.exists() else None,
            "eval": json.loads(e.read_text()) if e.exists() else None,
        }
    (work / "run-summary.json").write_text(json.dumps(summary, indent=2, default=str))

    for s in STUDENTS:
        src = students / s["student"]
        if not (src / "adapter").is_dir():
            continue
        zpath = work / f"{s['student']}-adapter.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in (src / "adapter").rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(src))
            for extra in ("metrics.json", "eval.json"):
                if (src / extra).exists():
                    zf.write(src / extra, extra)
        if drive:
            shutil.copy2(zpath, drive / zpath.name)
        log(f"packed {zpath.name} ({zpath.stat().st_size / 1e6:.1f} MB)")
        if "push" in steps:
            push_adapter(s["repo"], src, work)

    if drive:
        shutil.copy2(work / "run-summary.json", drive / "run-summary.json")
    log(json.dumps(summary, indent=2, default=str)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
