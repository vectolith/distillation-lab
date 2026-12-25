"""ASH PRIME v9 - single adapter, 2xT4 DDP, 4-bit QLoRA.

Dataset sources (private, attached to this kernel):
  ash-prime-v9-data    train.jsonl / val.jsonl in chat-messages format
  ash-prime-v9-config  model.env holding MODEL_ID

Behaviour required by the spec:
  * one adapter only (ASH PRIME)
  * DDP across every visible GPU
  * 3 epochs, LoRA r=32 / alpha=64 / dropout=0.05 on all seven projections
  * MAX_LEN 1024, per-device batch 1, no silent fallback to a shorter length
  * per-epoch evaluation, per-epoch checkpoint, per-epoch push
  * loud VRAM reporting
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import torch

# ---------------------------------------------------------------- bootstrap
# The Kaggle image ships a bitsandbytes that is too old for the transformers
# version it also ships: 4-bit loading dies with "requires bitsandbytes>=0.46.1".
# Fix the environment in the launching process only, so both DDP workers inherit
# the corrected install and nothing re-installs per rank.
from importlib.metadata import version as _dist_version


def bnb_status() -> tuple[bool, str]:
    try:
        v = _dist_version("bitsandbytes")
    except Exception as exc:  # noqa: BLE001
        return False, f"missing ({exc.__class__.__name__})"
    parts = [int(x) for x in v.split(".")[:3] if x.isdigit()]
    return tuple(parts) >= (0, 46, 1), v


# Checked in every process (the torchrun workers inherit the env but not the
# certainty), so an old image copy can never slip through to from_pretrained.
_ok, _v = bnb_status()
if not _ok:
    print(f"[bootstrap] bitsandbytes {_v} unusable - installing >=0.46.1", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
                    "--upgrade", "bitsandbytes>=0.46.1"], check=True)
    _ok, _v = bnb_status()
    if not _ok:
        raise SystemExit(f"[bootstrap] bitsandbytes still unusable: {_v}")
print(f"[bootstrap] bitsandbytes ok: {_v}", flush=True)

# peft refuses the torchao the image pins; removing it restores the plain path.
import importlib.util as _ilu

if _ilu.find_spec("torchao") is not None:
    print("[bootstrap] removing incompatible torchao", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)

WORK = Path("/ash-prime/kaggle/working")
ADAPTER = WORK / "adapters" / "ash-prime"
LOGS = WORK / "logs"
INPUT = Path("/ash-prime/kaggle/input")

MAX_LEN = 1024
EPOCHS = 3
LR = 1e-4
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
PER_DEVICE_BATCH = 1
GRAD_ACCUM = 16
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
HF_REPO = "vectolith/ash-prime"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_file(name: str) -> Path:
    """Locate an attached file without depending on the mount folder name."""
    if not INPUT.is_dir():
        raise SystemExit("/ash-prime/kaggle/input missing")
    hits = sorted(p for p in INPUT.rglob(name) if p.is_file())
    if not hits:
        listing = [str(p) for p in INPUT.rglob("*")][:40]
        raise SystemExit(f"{name} not found under /ash-prime/kaggle/input; saw: {listing}")
    return hits[0]


# ---------------------------------------------------------------- distributed
if os.environ.get("V9_LAUNCHED") != "1":
    n = torch.cuda.device_count()
    log(f"pre-launch: {n} GPU(s) visible")
    if n == 0:
        raise SystemExit("no GPU visible - refusing to start a CPU-only run")
    if n > 1:
        env = dict(os.environ, V9_LAUNCHED="1")
        cmd = [sys.executable, "-m", "torch.distributed.run",
               "--nproc_per_node", str(n), "--standalone", os.path.abspath(__file__)]
        log(f"re-launching under torchrun with {n} workers")
        sys.exit(subprocess.call(cmd, env=env))
    os.environ["V9_LAUNCHED"] = "1"

LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
IS_MAIN = int(os.environ.get("RANK", "0")) == 0
torch.cuda.set_device(LOCAL_RANK)

from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments, set_seed)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset

# ---------------------------------------------------------------- model id
cfg_file = find_file("model.env")
cfg_dir = cfg_file.parent
model_id = None
for line in cfg_file.read_text().splitlines():
    if line.startswith("MODEL_ID="):
        model_id = line.split("=", 1)[1].strip().strip('"')
if not model_id:
    raise SystemExit("MODEL_ID missing from the attached config dataset")

data_dir = find_file("train.jsonl").parent
log(f"config: {cfg_file} | data: {data_dir}")

# ---------------------------------------------------------------- vram report
def vram(tag: str) -> None:
    if not torch.cuda.is_available():
        return
    parts = []
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1e9
        res = torch.cuda.memory_reserved(i) / 1e9
        total = torch.cuda.get_device_properties(i).total_memory / 1e9
        parts.append(f"gpu{i} {alloc:.2f}/{res:.2f}/{total:.1f}GB")
    log(f"VRAM {tag}: " + " | ".join(parts))


vram("start")

tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb,
    device_map={"": LOCAL_RANK},
    torch_dtype=torch.float16,
    attn_implementation="sdpa",
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(
    r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
    bias="none", task_type="CAUSAL_LM", target_modules=TARGET_MODULES,
))
if IS_MAIN:
    model.print_trainable_parameters()
vram("after model")

# ---------------------------------------------------------------- data
ds = load_dataset("json", data_files={
    "train": str(data_dir / "train.jsonl"),
    "validation": str(data_dir / "val.jsonl"),
})

def encode(rec):
    msgs = rec["messages"]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ids = tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]

    # mask the prompt: labels are -100 up to the end of the last user turn
    prompt_msgs = msgs[:-1]
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt_text, truncation=False, add_special_tokens=False)["input_ids"]
    cut = min(len(prompt_ids), len(ids))
    labels = [-100] * cut + ids[cut:]

    if len(ids) > MAX_LEN:
        ids, labels = ids[:MAX_LEN], labels[:MAX_LEN]
    return {"input_ids": ids, "labels": labels, "length": len(ids)}

if IS_MAIN:
    log(f"tokenising {len(ds['train'])} train / {len(ds['validation'])} val rows")
train_ds = ds["train"].map(encode, remove_columns=ds["train"].column_names)
val_ds = ds["validation"].map(encode, remove_columns=ds["validation"].column_names)

if IS_MAIN:
    lens = train_ds["length"]
    over = sum(1 for l in lens if l >= MAX_LEN)
    log(f"MAX_LEN={MAX_LEN} (fixed, no fallback) | longest={max(lens)} | "
        f"truncated={over}/{len(lens)} | mean={sum(lens)/len(lens):.0f}")

def collate(batch):
    width = max(len(b["input_ids"]) for b in batch)
    pad = tokenizer.pad_token_id
    input_ids, labels, mask = [], [], []
    for b in batch:
        k = width - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad] * k)
        labels.append(b["labels"] + [-100] * k)
        mask.append([1] * len(b["input_ids"]) + [0] * k)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
    }

# ---------------------------------------------------------------- push hook
def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    # token can ride along in the private config dataset as hf.env
    for name in ("hf.env", ".hf_token"):
        p = cfg_dir / name
        if p.is_file():
            raw = p.read_text().strip()
            if "=" in raw:
                for line in raw.splitlines():
                    if line.startswith("HF_TOKEN="):
                        return line.split("=", 1)[1].strip().strip('"')
            elif raw:
                return raw
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None

class PushEveryEpoch:
    """Save the adapter locally and push it to the hub at the end of every epoch."""

    def __init__(self, token: str | None, repo: str):
        self.token = token
        self.repo = repo

    def __getattr__(self, item):
        if item.startswith("on_"):
            return lambda *a, **k: None
        raise AttributeError(item)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if not IS_MAIN:
            return
        epoch = int(round(state.epoch or 0))
        out = ADAPTER / f"epoch-{epoch}"
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        log(f"epoch {epoch}: adapter saved to {out}")
        if not self.token:
            log(f"epoch {epoch}: no HF token on this kernel, skipping hub push")
            return
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=self.token)
            api.create_repo(self.repo, repo_type="model", exist_ok=True, private=True)
            api.upload_folder(
                folder_path=str(out),
                repo_id=self.repo,
                repo_type="model",
                commit_message=f"ASH PRIME epoch {epoch}",
                path_in_repo=f"epoch-{epoch}",
            )
            log(f"epoch {epoch}: pushed to {self.repo}")
        except Exception as exc:  # loud, never silent
            log(f"epoch {epoch}: HUB PUSH FAILED: {exc!r}")

# ---------------------------------------------------------------- train
ADAPTER.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

args = TrainingArguments(
    output_dir=str(ADAPTER / "checkpoints"),
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=3,
    fp16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    ddp_find_unused_parameters=False,
    report_to=[],
    seed=13,
    dataloader_num_workers=2,
    optim="paged_adamw_8bit",
)

set_seed(13)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collate,
)
trainer.add_callback(PushEveryEpoch(hf_token(), HF_REPO))

vram("before train")
log(f"world_size={WORLD} epochs={EPOCHS} lr={LR} r={LORA_R}/alpha={LORA_ALPHA}/dropout={LORA_DROPOUT}")
started = time.time()
trainer.train()
log(f"training finished in {(time.time()-started)/60:.1f} min")
vram("after train")

if IS_MAIN:
    final = ADAPTER / "final"
    final.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(final)
    tokenizer.save_pretrained(final)

    metrics = {}
    for name, res in (("train", trainer.state.log_history),):
        metrics[name] = res
    (LOGS / "history.json").write_text(json.dumps(metrics, indent=2))

    manifest = {
        "adapter": "ASH PRIME",
        "version": "v9",
        "epochs": EPOCHS,
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "targets": TARGET_MODULES},
        "max_len": MAX_LEN,
        "per_device_batch_size": PER_DEVICE_BATCH,
        "grad_accum": GRAD_ACCUM,
        "world_size": WORLD,
        "hf_repo": HF_REPO,
        "train_records": len(train_ds),
        "val_records": len(val_ds),
        "final_eval": trainer.evaluate(),
    }
    (LOGS / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # final push of the finished adapter (weights included, not just config)
    tok = hf_token()
    if tok:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=tok)
            api.create_repo(HF_REPO, repo_type="model", exist_ok=True, private=True)
            api.upload_folder(folder_path=str(final), repo_id=HF_REPO, repo_type="model",
                              commit_message="ASH PRIME v9 final", path_in_repo="final")
            api.upload_folder(folder_path=str(ADAPTER / "epoch-3"), repo_id=HF_REPO,
                              repo_type="model", commit_message="ASH PRIME v9 epoch 3",
                              path_in_repo="epoch-3") if (ADAPTER / "epoch-3").is_dir() else None
            log(f"final adapter pushed to {HF_REPO}")
        except Exception as exc:
            log(f"FINAL HUB PUSH FAILED: {exc!r}")
    else:
        log("no HF token available - adapter stays local, push later")

    zip_path = WORK / "ash-prime-v9-adapters.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ADAPTER.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(ADAPTER))
    log(f"archive written: {zip_path} ({zip_path.stat().st_size/1e6:.1f} MB)")
    log("manifest: " + json.dumps(manifest["final_eval"]))
