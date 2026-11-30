"""Create or version the Kaggle datasets for a run, from files that already exist."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path


def push(path: Path, slug: str, message: str, public: bool = False) -> int:
    base = ["kaggle", "datasets"]
    out = subprocess.run(base + ["version", "-p", str(path), "-m", message],
                         capture_output=True, text=True)
    if out.returncode != 0 and "not found" in ((out.stderr or "") + (out.stdout or "")).lower():
        args = base + ["create", "-p", str(path), "--public" if public else "--private"]
        out = subprocess.run(args, capture_output=True, text=True)
    print(f"[kaggle] {slug}: exit {out.returncode}")
    for line in ((out.stdout or "") + (out.stderr or "")).strip().splitlines()[-4:]:
        print("   " + line)
    return out.returncode


def stage(src: Path, dest: Path, keep: list[str]) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for name in keep:
        s = src / name
        if s.is_file():
            shutil.copy2(s, dest / name)
        elif s.is_dir():
            shutil.copytree(s, dest / name, dirs_exist_ok=True)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--corpus-slug", default="vectolith/ash-prime-corpus-v2")
    ap.add_argument("--ash-slug", default="vectolith/ash-prime-adapter-v2")
    ap.add_argument("--fyr-slug", default="vectolith/fyr-prima-adapter-v2")
    ap.add_argument("--skip-corpus", action="store_true")
    args = ap.parse_args()

    work = Path(args.work)
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    rc = 0
    if not args.skip_corpus and (work / "corpus").exists():
        cdir = work / "corpus"
        (cdir / "README.md").write_text(
            f"Corpus shards from the vLLM teacher run, last checkpoint {stamp}.\n"
            "Each line: seed_id, domain, prompt, system, response, sha256, teacher, usage.\n")
        rc |= push(cdir, args.corpus_slug, f"corpus checkpoint {stamp}")

    for student, slug in (("ash-prime", args.ash_slug), ("fyr-prima", args.fyr_slug)):
        src = work / "students" / student
        if not src.exists():
            continue
        dest = work / "publish" / student
        stage(src, dest, ["adapter", "metrics.json", "eval.json", "holdout.jsonl"])
        (dest / "README.md").write_text(
            f"{student} adapter, trained {stamp}.\n"
            f"Base: {json.loads((src/'metrics.json').read_text())['base_model'] if (src/'metrics.json').exists() else 'see metrics.json'}\n"
            "Weights are LoRA deltas only; load with peft on the base model named in metrics.json.\n")
        rc |= push(dest, slug, f"{student} adapter {stamp}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
