---
license: apache-2.0
language:
  - en
task_categories:
  - text-generation
tags:
  - ash-prime
  - sft
  - dpo
  - preference
  - instruction-tuning
  - assistant
  - conversational
size_categories:
  - 100K<n<1M
configs:
  - config_name: default
    default: true
    data_files:
      - split: train
        path: ash-prime/1.1/dataset-1.1-train.jsonl
      - split: validation
        path: ash-prime/1.1/dataset-1.1-val.jsonl
      - split: targeted
        path: ash-prime/1.2/dataset-1.2-targeted.jsonl
      - split: dpo
        path: ash-prime/1.2/dpo-pairs.jsonl
    features:
      - name: category
        dtype: string
      - name: messages
        list:
          - name: role
            dtype: string
          - name: content
            dtype: string
      - name: prompt
        dtype: string
      - name: chosen
        dtype: string
      - name: rejected
        dtype: string
---
<p align="center"><img src="https://raw.githubusercontent.com/vectolith/ash-prime/main/assets/logo/mark-512.png" width="180" alt="ASH PRIME"></p>

# distillation-lab

Datasets and tuning files for the **ASH PRIME** models by Vectolith.

## Total

**111,944 rows** across the ASH PRIME 1.1 and 1.2 training datasets:

| Dataset | Rows | File |
|---|---:|---|
| ASH PRIME 1.1 train | 40,000 | `ash-prime/1.1/dataset-1.1-train.jsonl` |
| ASH PRIME 1.1 validation | 2,000 | `ash-prime/1.1/dataset-1.1-val.jsonl` |
| ASH PRIME 1.2 targeted SFT | 54,000 | `ash-prime/1.2/dataset-1.2-targeted.jsonl` |
| ASH PRIME 1.2 DPO pairs | 15,944 | `ash-prime/1.2/dpo-pairs.jsonl` |
| **Total** | **111,944** | |

Not double-counted in the total: `ash-prime/1.1/dataset-1.1-new.jsonl`
(34,000 newly built rows, a source subset of the 1.1 train/validation
files) and the original corpus shards under `ash-prime/corpus/`.

The **default config** is the full 111,944-row dataset, exposed in the
dataset viewer as four splits: `train` (40,000), `validation` (2,000),
`targeted` (54,000), and `dpo` (15,944). The SFT splits carry
`category` + `messages`; the `dpo` split carries `prompt` + `chosen` +
`rejected` + `category`. The default config declares one unified feature
set (`category`, `messages`, `prompt`, `chosen`, `rejected`), so fields
that do not apply to a split are null there. This is the only viewer
config, so the viewer's row count is exactly 111,944 with no
double-counting. The other files in the repo — the 1.1-new subset,
the original corpus shards, and the eval JSON item banks (nested
structure, not row tables) — are documented in this card and loadable
directly by file path, but are not separate viewer configs.

## ASH PRIME 1.2 dataset

The improvement dataset built after ASH PRIME 1.1 shipped, targeting
what 1.1 still lacked — intelligence-weighted, with direct preference
optimization (DPO) on top of targeted supervised fine-tuning (SFT).
Training continued from the shipped ASH PRIME 1.1 adapter: Stage 1 SFT
on 60,000 rows (the 54,000 targeted rows plus 6,000 replay rows from
the 1.1 train file, 7,500 steps), then Stage 2 DPO on the 15,944
preference pairs (1,993 steps). ASH PRIME 1.2 was eval-gated against
the shipped 1.1 score (54/56 legacy, 115/120 total, zero fabrication
and zero hallucinated-tool fails). It completed but did **not** beat
1.1 — SFT scored 53/56 legacy and 113/120 total, DPO scored 52/56
and 110/120, both with zero fabrication and zero hallucinated-tool
flags — so 1.2 was stopped and **not shipped**. ASH PRIME 1.1
remains the shipped model. Old intermediate training artifacts
have been pruned.

- Model: https://huggingface.co/vectolith/ash-prime
- GGUF: https://huggingface.co/vectolith/ash-prime-GGUF
- Base: **Qwen/Qwen3.5-9B** (Apache-2.0)

### Targeted SFT — 54,000 rows

`ash-prime/1.2/dataset-1.2-targeted.jsonl`, same chat record format as
1.1 (`category` + `messages`, assistant turn last):

| Slice | Rows |
|---|---:|
| reasoning | 8,200 |
| coding | 7,700 |
| arithmetic | 6,500 |
| planning | 5,500 |
| knowledge-grounding | 5,400 |
| multi-turn | 4,900 |
| debugging | 2,000 |
| writing | 1,800 |
| summarization | 1,800 |
| tool | 1,500 |
| tool-chains | 1,500 |
| format | 1,500 |
| voice | 1,000 |
| adaptability | 1,000 |
| tool-recovery | 900 |
| self-check-correction | 900 |
| ambiguity-clarification | 700 |
| safety-calibration | 700 |
| no-fabrication | 500 |

### DPO pairs — 15,944 pairs

`ash-prime/1.2/dpo-pairs.jsonl`. Each record is a preference pair:

```json
{"prompt": "...", "chosen": "...", "rejected": "...", "category": "reasoning"}
```

`chosen` is the response the model should prefer; `rejected` is a
plausible but worse response (wrong answer, stiff voice, fabricated
detail, broken format, wrong identity). Largest slices: reasoning
2,700, coding 2,300, arithmetic 1,744, knowledge-grounding 1,600,
planning 1,600, voice 1,300, format 1,000, plus multi-turn,
summarization, writing, tool use and tool chains, no-fabrication,
adaptability, identity, tool recovery, ambiguity clarification,
safety calibration, and self-check correction.

### Quality controls (1.2)

- Schema asserted on every row; SFT transcripts end with the assistant
  turn; every DPO pair has `chosen` ≠ `rejected`
- DPO prompts deduplicated: 16,000 built → **15,944 unique prompts**
- Arithmetic and code answers machine-computed, not hand-typed
- **0 eval-verbatim prompts** — no contamination of the 120-item eval
- Place-generalized: no single home place; any place the user asks
  about or selects, ask when unknown
- Audited and improved after build: answer depth widened, varied system
  prompts on roughly a quarter of targeted rows, categories merged
  into the 19 slices above

## ASH PRIME 1.1 dataset

The corpus that trained **ASH PRIME 1.1**, shipped 2026-12-31:

- Model (adapter + merged + eval results): https://huggingface.co/vectolith/ash-prime
- GGUF (Q4_K_M / Q5_K_M / Q8_0, smoke-tested): https://huggingface.co/vectolith/ash-prime-GGUF
- Base: **Qwen/Qwen3.5-9B** (Apache-2.0), fresh QLoRA run

| File | Rows | Purpose |
|---|---:|---|
| `ash-prime/1.1/dataset-1.1-train.jsonl` | 40,000 | Training |
| `ash-prime/1.1/dataset-1.1-val.jsonl` | 2,000 | Held-out validation |
| `ash-prime/1.1/dataset-1.1-new.jsonl` | 34,000 | Newly built rows (source subset of the above) |
| `ash-prime/1.1/eval-100.json` + `eval-hard-20.json` | 120 items | Evaluation |
| `ash-prime/1.1/eval-harness.py` | — | Eval scoring harness |
| `ash-prime/1.1/README-1.1.md` | — | Full plan, audit, training package |
| `ash-prime/1.1/ash-prime-1.1-kaggle.ipynb` | — | Kaggle training notebook |

### Slices

Built for mastery across:

| Slice | Focus |
|---|---|
| Multi-turn | Conversation memory, follow-ups, repair |
| Tool use | JSON tool calls, tool chains, destructive-action care |
| Adaptability | Roles, role-switching, user-set personality |
| Voice evolution | Upbeat, warm, own personality — core persists, adapts in conversation |
| Arithmetic | Machine-verified rate/percentage/speed/memory problems |
| Coding | Debugging, multi-language, concrete steps |
| No-fabrication | Missing context, uncertainty, faithful summarization |
| Reasoning/planning | Structure, trade-offs, agentic planning |
| Writing | Forms, long-form, directness |
| Identity | Ash Prime identity without system-prompt dependence |

### Quality controls (1.1)

- Eval contamination removed: **0 overlap** with eval prompts (26 leaked rows removed)
- **0 duplicate prompts**, train/val overlap **0**
- Place-generalized: no single home place; any place the user asks about or selects, ask when unknown (44 single-place rows purged/replaced)
- Template artifacts stripped from 14,532 messages
- **24,238 rows** intelligently rewritten for voice and clarity across the full corpus
- Arithmetic answers machine-verified

### Record format (SFT)

```json
{"category": "tool-use", "messages": [
  {"role": "system", "content": "You are Ash Prime..."},
  {"role": "user", "content": "What's the weather in Paris?"},
  {"role": "assistant", "content": "{\"tool\": \"weather\", \"args\": {\"city\": \"Paris\"}}"}
]}
```

`category` names the slice; `messages` is a chat transcript ending with the assistant turn. System prompts appear on a minority of rows and vary.

### Training recipe (1.1, summary)

QLoRA 4-bit nf4, LoRA rank 32 / alpha 64, language-model projections only, lr 1e-4 cosine, 2 epochs, effective batch 8, **10,000 steps**, seq 512 dynamic padding, dual T4. Full detail in `ash-prime/1.1/README-1.1.md`.

### Eval results (shipped 1.1 model)

120-item eval (56 legacy + 44 new + 20 hard), greedy decoding:

| Adapter | Legacy /56 | Total /120 | Fabrication | Tool fails |
|---|---:|---:|---:|---:|
| **Selected (shipped)** | **54** | **115** | 0 | 0 |
| Later gate | 52 | 114 | 0 | 0 |
| Final | 51 | 111 | 0 | 0 |
| Previous ASH PRIME | 44 | — | — | — |

Ship gate was 50+/56 with zero fabrication and zero hallucinated-tool fails — cleared. Scores are provisional: needs-human items counted passing unless flagged; responses and reports are in the model repo under `ash-prime-1.1/eval-results/`.

## Usage

```python
from datasets import load_dataset

# Default config: all 111,944 rows in four splits
# (train 40,000 / validation 2,000 / targeted 54,000 / dpo 15,944)
ds = load_dataset("vectolith/distillation-lab")
print(ds)
print(ds["train"][0])
print(ds["dpo"][0])

```

## Layout

    ash-prime/1.1/        ASH PRIME 1.1 dataset, eval, training notebook, README-1.1.md
    ash-prime/1.2/        ASH PRIME 1.2 targeted SFT (54,000) + DPO pairs (15,944)
    ash-prime/corpus/     original corpus shards (corpus-000.jsonl … corpus-030.jsonl)

## Original corpus record

    seed_id, domain, prompt, system, response, teacher, source, response_sha256

Teacher `vectolith`. Source `handwritten`, `ash-sft` (imported released SFT records) or `self-distilled` (self-improvement loop winners).

## Sync

GitHub is the source of truth. Every push to `ash-prime/**` mirrors to Hugging Face automatically and verifies file-for-file identical. This root card is maintained in both places.

## Limitations

- Template-generated slices have finite phrasing variety; knowledge/replay rows are shallow by design (licence-clean).
- English only.
- Eval is 120 items — directional, not a standard benchmark suite.
- ASH PRIME 1.2 completed but did not beat shipped 1.1 (SFT 53/56, 113/120; DPO 52/56, 110/120) and was stopped, not shipped.

## Links

- GitHub: https://github.com/vectolith/distillation-lab
- Dataset: https://huggingface.co/datasets/vectolith/distillation-lab
- Model: https://huggingface.co/vectolith/ash-prime
- GGUF: https://huggingface.co/vectolith/ash-prime-GGUF

Licence: Apache-2.0, Copyright 2026 Vectolith.
