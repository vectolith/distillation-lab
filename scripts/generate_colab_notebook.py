"""Generate the Colab fallback notebook (single T4).

Same pipeline, single-GPU mode: the 2x T4 teacher is dropped, generation runs at
lower concurrency, and the students train one after another. Kept in sync with
pipeline/run_session.py rather than hand-edited.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "colab"
OUT.mkdir(parents=True, exist_ok=True)

CODE_DATASET = "vectolith/distillation-lab-code"


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.strip("\n").splitlines(True)}


cells = [
    md("""
# distillation-lab - single T4 fallback (Colab free)

This is **plan B**. Kaggle's 2x T4 gets the 30B-AWQ teacher; a single 16 GB T4 cannot,
so this notebook probes tp=1 teachers only (Qwen3-14B-AWQ first, then
Qwen3-4B-Instruct-2507) and generates at lower concurrency.

Honest limits of this path:
- one GPU, so the teacher panel is smaller and weaker than the Kaggle run
- Colab free has no headless API: the tab must stay open, 90 min idle disconnect, 12 h cap
- the corpus checkpoints every 250 records, so a disconnect costs at most the records in flight

Every number printed below is measured in this session.
"""),
    md("## 1. Confirm the GPU"),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch
print("cuda:", torch.cuda.is_available(), "devices:", torch.cuda.device_count())
assert torch.cuda.device_count() == 1, "this notebook is the single-GPU path; use the Kaggle kernel for 2x T4"
"""),
    md("## 2. Kaggle credentials (only used to fetch the code bundle)"),
    code("""
import getpass, pathlib, os
tok = getpass.getpass("Kaggle API token (KGAT_...): ")
p = pathlib.Path.home() / ".kaggle"
p.mkdir(exist_ok=True)
(p / "access_token").write_text(tok.strip())
os.chmod(p / "access_token", 0o600)
print("token stored on this Colab runtime only")
"""),
    md("## 3. Fetch the pipeline"),
    code("""
!pip -q install kaggle
!rm -rf /content/code && mkdir -p /content/code
!kaggle datasets download -d """ + CODE_DATASET + """ -p /content/code --unzip
!ls /content/code/distillation-lab
"""),
    md("## 4. Install vLLM and the training stack"),
    code("""
!pip -q install -r /content/code/distillation-lab/pipeline/requirements.txt
import vllm, transformers, peft
print("vllm", vllm.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
"""),
    md("""
## 5. Run

The flag --single-gpu drops the 30B teacher and caps concurrency. Corpus checkpoints every
250 records, so re-running this cell after a disconnect resumes where it stopped.
"""),
    code("""
%cd /content/code/distillation-lab/pipeline
!python run_session.py --single-gpu --work /content/work --target 1350 --concurrency 16
"""),
    md("## 6. Inspect the measured results"),
    code("""
import json, pathlib
w = pathlib.Path("/content/work")
probe = json.loads((w/"teacher-probe.json").read_text())
print(json.dumps(probe["candidate"], indent=2))
print("tokens/sec:", probe["tokens_per_second"])
for s in ("ash-prime", "fyr-prima"):
    m = w/"students"/s/"metrics.json"
    print(s, json.loads(m.read_text()) if m.exists() else "missing")
"""),
    md("## 7. Package artifacts for the repos"),
    code("""
!cd /content && zip -qr /content/artifacts.zip work -x 'work/corpus/*.jsonl'
from google.colab import files
files.download("/content/artifacts.zip")
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

path = OUT / "single_t4_colab.ipynb"
path.write_text(json.dumps(nb, indent=1))
print("wrote", path, "cells:", len(cells))
