"""Generate the Colab fallback notebook (single T4), built to survive disconnects.

Rules:
  * every artifact lives on Google Drive, so a dead runtime loses nothing
  * the run is idempotent: corpus resumes from its last checkpoint, finished students are
    skipped, half-trained students resume from their newest checkpoint
  * training is detached with a log tail, so a cell timeout cannot kill it
  * keep-alive plus auto-reconnect JS is injected at the end

Generated, not hand-edited: this stays in sync with pipeline/run_session.py.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "colab"
OUT.mkdir(parents=True, exist_ok=True)
CODE_DATASET = "vectolith/distillation-lab-code"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.strip("\n").splitlines(True)}


INTRO = """
# distillation-lab - single T4 fallback (Colab free)

Plan B. Kaggle's 2x T4 gets the 30B-AWQ teacher; one 16 GB T4 cannot, so this probes tp=1
teachers only (Qwen3-14B-AWQ first, then Qwen3-4B-Instruct-2507) at lower concurrency.

Built to survive a dead session:
- all state lives on Google Drive, so a runtime reset loses nothing
- resumable: corpus from its last checkpoint, students from their newest checkpoint
- training runs detached with a log tail, so a cell timeout cannot stop it
- keep-alive plus auto-reconnect JS injected at the end

Honest limits: free Colab has a 12 h ceiling and no headless API. If it disconnects, re-run
cells 5 and 6 - the pipeline continues from where it stopped instead of starting over.
"""

GPU = """
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch
print("cuda:", torch.cuda.is_available(), "devices:", torch.cuda.device_count())
assert torch.cuda.device_count() >= 1, "no GPU: Runtime > Change runtime type > T4 GPU"
"""

DRIVE = """
from google.colab import drive
drive.mount("/content/drive")

import pathlib
WORK = pathlib.Path("/content/drive/MyDrive/distillation-lab-work")
WORK.mkdir(parents=True, exist_ok=True)
for sub in ("corpus", "students", "logs"):
    (WORK / sub).mkdir(exist_ok=True)
print("work dir:", WORK)
print("already on disk:", sorted(p.name for p in WORK.iterdir()))
"""

TOKEN = """
import getpass, pathlib, os
kdir = pathlib.Path.home() / ".kaggle"
kdir.mkdir(exist_ok=True)
tokfile = kdir / "access_token"
cache = pathlib.Path("/content/drive/MyDrive/distillation-lab-work/.kaggle_token")
if tokfile.exists():
    print("token already loaded in this runtime")
elif cache.exists():
    tokfile.write_text(cache.read_text().strip())
    print("token restored from Drive")
else:
    tok = getpass.getpass("Kaggle API token starting with KGAT_: ").strip()
    tokfile.write_text(tok)
    cache.write_text(tok)
    print("token saved to Drive for next time")
os.chmod(tokfile, 0o600)
"""

FETCH = """
!pip -q install kaggle
!rm -rf /content/code && mkdir -p /content/code
!kaggle datasets download -d DATASET_NAME -p /content/code --unzip
!ls /content/code/distillation-lab
""".replace("DATASET_NAME", CODE_DATASET)

DEPS = """
!pip -q install -r /content/code/distillation-lab/pipeline/requirements.txt
import vllm, transformers, peft, torch
print("vllm", vllm.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
print("gpus:", torch.cuda.device_count())
"""

START = """
import os, subprocess, pathlib
WORK = pathlib.Path("/content/drive/MyDrive/distillation-lab-work")
code = pathlib.Path("/content/code/distillation-lab")
log = WORK / "logs" / "session.log"
env = dict(os.environ, PYTHONUNBUFFERED="1")

p = subprocess.Popen(
    ["python", str(code / "pipeline" / "run_session.py"),
     "--single-gpu", "--work", str(WORK),
     "--target", "1350", "--concurrency", "16",
     "--checkpoint-every", "100"],
    cwd=str(code / "pipeline"), env=env,
    stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
(WORK / "session.pid").write_text(str(p.pid))
print("started pid", p.pid, "logging to", log)
print("this cell returns at once; the next cell tails the log")
"""

TAIL = """
import os, pathlib, subprocess, time
WORK = pathlib.Path("/content/drive/MyDrive/distillation-lab-work")
log = WORK / "logs" / "session.log"
pid = int((WORK / "session.pid").read_text()) if (WORK / "session.pid").exists() else None

for _ in range(120):
    alive = False
    if pid:
        try:
            os.kill(pid, 0)
            alive = True
        except Exception:
            alive = False
    print("=" * 60, "alive:", alive, time.strftime("%H:%M:%S"))
    print(subprocess.run(["tail", "-n", "25", str(log)], capture_output=True, text=True).stdout)
    if not alive:
        print("session process is gone - the log above says why")
        break
    time.sleep(30)
"""

RESULTS = """
import json, pathlib
W = pathlib.Path("/content/drive/MyDrive/distillation-lab-work")
probe = W / "teacher-probe.json"
print("teacher:", json.loads(probe.read_text())["candidate"]["name"] if probe.exists() else "not probed yet")
for s in ("ash-prime", "fyr-prima"):
    d = W / "students" / s
    print(s,
          "metrics:", "yes" if (d / "metrics.json").exists() else "no",
          "| adapter:", "yes" if (d / "adapter" / "adapter_model.safetensors").exists() else "no",
          "| eval:", "yes" if (d / "eval.json").exists() else "no")
print("corpus lines:", sum(1 for p in (W / "corpus").glob("*.jsonl") for _ in p.open()))
"""

ZIP = """
import shutil, pathlib
W = pathlib.Path("/content/drive/MyDrive/distillation-lab-work")
out = pathlib.Path("/content/artifacts.zip")
if out.exists():
    out.unlink()
shutil.make_archive("/content/artifacts", "zip", root_dir=str(W))
print("zip bytes:", out.stat().st_size, out)
"""

KEEPALIVE = '''
from IPython.display import display, Javascript
display(Javascript("""
function bludKeepAlive() {
  console.log("keep-alive", new Date().toISOString());
  const btn = document.querySelector("colab-connect-button");
  const root = btn && btn.shadowRoot;
  const label = root && root.querySelector("#connect");
  if (label && /reconnect/i.test(label.innerText || "")) { label.click(); }
}
setInterval(bludKeepAlive, 45000);
"""))
print("keep-alive installed: this tab nudges itself every 45s. Keep it open.")
'''

cells = [
    md(INTRO),
    md("## 1. Confirm the GPU"),
    code(GPU),
    md("## 2. Mount Drive - the work dir survives anything"),
    code(DRIVE),
    md("## 3. Kaggle credentials, cached on Drive so a reconnect does not ask twice"),
    code(TOKEN),
    md("## 4. Fetch the pipeline and install the stack"),
    code(FETCH),
    code(DEPS),
    md("""
## 5. Start the run detached, then tail it

Everything lands in distillation-lab-work on Drive. Corpus checkpoints every 100 records.
If this cell is interrupted nothing is lost - re-run it.
"""),
    code(START),
    md("## 6. Watch it - safe to re-run any time, it only tails"),
    code(TAIL),
    md("## 7. What is actually on disk"),
    code(RESULTS),
    md("## 8. Zip the artifacts for the repos"),
    code(ZIP),
    md("## 9. Keep the session alive"),
    code(KEEPALIVE),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

path = OUT / "single_t4_colab.ipynb"
path.write_text(json.dumps(nb, indent=1))
print("wrote", path, "cells:", len(cells))
