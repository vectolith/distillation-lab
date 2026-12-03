# beta 3.0.0 - single T4 Colab run

Notebook: colab/single_t4_train_8b.ipynb

## What it trains
Qwen/Qwen3-8B, QLoRA r=16 alpha=32 dropout=0.05, 4-bit nf4 double-quant, fp16 compute
(T4 has no bf16, train_student asserts this), gradient checkpointing, cosine schedule.

Corpus: 2744 records in 48 shards, 24 domains, per domain 114 to 117, teachers
Qwen3-14B 1350 + olly 1094. Split 5% holdout at seed 11, so 2200 train / 244 holdout.

## Config actually used
- epochs 2.0 (profiles.py default for the 8B profiles)
- batch 1, grad-accum 16, effective batch 16
- save-steps 100, checkpoints to Drive/checkpoints/<student>
- eval on the holdout at every checkpoint
- max_len: decided by the VRAM probe in cell 6, not assumed. Candidates 1280, 1024, 896, 768;
  the first one whose 5-step peak reserved stays under 0.92 of device memory wins.

Step maths: 2200 / 16 = 137 optimizer steps per epoch, 275 total, 3 checkpoints.

## Order
1. cell 1 GPU check (exactly one T4)
2. cell 2 mount Drive
3. cell 3 unpack the bundle from Drive/distillation-lab-work, sha256 checked against
   38720b0b96ef4244 (upload fallback if it is not on Drive)
4. cell 4 install pipeline/requirements.txt
5. cell 5 loader check - must print total 2744, domains 24
6. cell 6 VRAM probe, writes students/<student>/vram-probe.json
7. cell 7 detached training, refuses to start if the probe did not pass
8. cell 8 tail, cell 9 zip artifacts, cell 10 keep-alive

## After it finishes
Adapter, metrics.json, eval.json and vram-probe.json land in
Drive/distillation-lab-work/students/<student>/. Bring the zip back here for grading
against the fixed rubric; nothing gets a version tag until that grading is quoted.
