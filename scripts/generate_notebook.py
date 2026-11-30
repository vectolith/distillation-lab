"""Generate the Kaggle notebook + kernel metadata from a single source of truth."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "notebooks"
OUT.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text: str):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(True)}


cells = [
    md("""# ASH PRIME / FYR PRIMA - real vLLM distillation run (2x T4, free tier)

One unattended session does all of it:

1. probes teacher candidates on the actual hardware and measures tok/s (Qwen3-30B-A3B AWQ tp=2, then Qwen3-14B AWQ, then Qwen3-4B-Instruct),
2. generates 1350 corpus records with batched vLLM requests, checkpointing a Kaggle dataset version every 250 accepted records,
3. trains ash-prime (Qwen3-4B-Instruct-2507) and fyr-prima (Qwen3-1.7B) QLoRA, 2 epochs, save_steps=25,
4. runs the 30-item eval and writes the transcripts,
5. versions the corpus + both adapters as Kaggle datasets.

Accelerator: GPU T4 x2. Internet: on. Nothing paid, no API keys, no cards.
If a cell dies, rerun it: the driver is idempotent (probe re-runs, generation resumes,
training resumes from the latest checkpoint).
"""),
    code("""# 1. deps + hardware truth
import os, sys, subprocess, json, pathlib
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "vllm"], check=True)
import vllm, torch, transformers, peft
print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
WORK = pathlib.Path("/kaggle/working" if pathlib.Path("/kaggle/working").exists() else "~/work/kaggle-out").expanduser()
WORK.mkdir(parents=True, exist_ok=True)
print("WORK =", WORK)"""),
    code("""# 2. code + seeds
# The pipeline repo is private. Add a read-only GitHub token as a Kaggle Secret named
# GITHUB_TOKEN (Add-ons -> Secrets, attached to this notebook) OR make the repo public.
import os, subprocess, sys, hashlib, json, pathlib
REPO = pathlib.Path("/kaggle/working/distillation-lab")
url = "https://github.com/vectolith/distillation-lab.git"
token = os.environ.get("GITHUB_TOKEN")
clone_url = f"https://{token}@github.com/vectolith/distillation-lab.git" if token else url
if not REPO.exists():
    subprocess.run(["git", "clone", "--depth", "1", clone_url, str(REPO)], check=True)
manifest = json.loads((REPO / "pipeline/seeds.manifest.json").read_text())
digest = hashlib.sha256((REPO / "pipeline/seeds.jsonl").read_bytes()).hexdigest()
assert digest == manifest["sha256"], f"seed bank sha mismatch: {digest} vs {manifest['sha256']}"
print("seeds", manifest["seeds"], "origins", manifest["origins"])"""),
    code("""# 3. probe teachers and measure tok/s (this is the only place a teacher is chosen)
%cd /kaggle/working/distillation-lab
!python pipeline/run_session.py --work /kaggle/working --only probe 2>&1 | tail -60
print(open('/kaggle/working/teacher-probe.json').read())"""),
    code("""# 4. generate 1350 records (resumable; checkpoints every 250 to a Kaggle dataset)
# Set CORPUS_DATASET to an existing dataset slug for crash-safe uploads, e.g.
# os.environ['CORPUS_DATASET'] = 'vectolith/ash-prime-corpus-v2'
%cd /kaggle/working/distillation-lab
!python pipeline/run_session.py --work /kaggle/working --only generate 2>&1 | tail -80"""),
    code("""# 5. train both students (2 epochs, save_steps=25, loss on assistant tokens only)
%cd /kaggle/working/distillation-lab
!python pipeline/run_session.py --work /kaggle/working --only train 2>&1 | tail -80"""),
    code("""# 6. eval: 30-item transcript + deterministic defect flags (no judge model)
%cd /kaggle/working/distillation-lab
!python pipeline/run_session.py --work /kaggle/working --only eval 2>&1 | tail -60"""),
    code("""# 7. pack + version datasets (corpus, ash-prime adapter, fyr-prima adapter)
%cd /kaggle/working/distillation-lab
!python pipeline/publish_kaggle.py --work /kaggle/working 2>&1 | tail -40
print(open('/kaggle/working/run-summary.json').read()[:6000])"""),
    md("""## What to send back

Download /kaggle/working/run-summary.json, /kaggle/working/students/STUDENT/eval.json and
/kaggle/working/teacher-probe.json (or open the versioned datasets). The assistant grades the
30 responses from those files directly - no local judge model.

If a step failed, the vLLM log is at /kaggle/working/logs/vllm-*.log and the last 15 lines
are already printed by the probe step.
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(OUT / "kaggle_real_run.ipynb").write_text(json.dumps(nb, indent=1))

meta = {
    "id": "vectolith/ash-prime-real-run",
    "title": "Ash Prime real run (vLLM teacher + QLoRA)",
    "code_file": "kaggle_real_run.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "true",
    "machine_shape": "NvidiaTeslaT4x2",
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", OUT / "kaggle_real_run.ipynb")
