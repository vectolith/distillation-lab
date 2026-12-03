# RUNBOOK - one unattended Kaggle session

RETIRED. This is the old Kaggle 2x T4 path and it is not used any more: no Kaggle
kernels, all training happens on Colab free, one T4 at a time. For the live path see
docs/beta-3.0.0-colab-runbook.md (8B) and colab/single_t4_colab.ipynb (4B). Kept for
the file structure and the resume notes only.

## What you need

- Kaggle account, phone-verified (that is what unlocks the free GPU quota).
- Nothing else. No card, no API key, no paid tier.

## Path A - the UI (fastest)

1. https://www.kaggle.com/code -> "New Notebook".
2. File -> Import Notebook -> upload notebooks/kaggle_real_run.ipynb.
3. Right sidebar -> Session options:
   - Accelerator: GPU T4 x2
   - Internet: On
   - Persistence: Files (keeps /kaggle/working between sessions, useful for resume)
4. Add-ons -> Secrets: none needed.
5. Run All. Cell 1 prints the real GPU lines and the installed vllm/torch versions.
6. Watch cell 3: it prints each teacher candidate's load result and measured tok/s.
   If Qwen3-30B-A3B AWQ fails to load, the log tail tells you why and the driver moves on
   to Qwen3-14B-AWQ by itself.
7. Cell 4 generates the corpus. With CORPUS_DATASET set (see the comment in the cell) every
   250 accepted records become a new version of that Kaggle dataset.
8. Cell 5 trains both students, cell 6 evals, cell 7 versions the datasets.
9. Download /kaggle/working/run-summary.json + students/*/eval.json, or just open the
   datasets that cell 7 created.

Expected wall clock on 2x T4, measured pieces not guesses: probe 10-25 min (weight download
included), generation 40-75 min for 1350 records at 48 concurrent, training 35-60 min for
both students, eval 5-10 min. One session, comfortably inside 12 h.

## Path B - API (no clicks)

    cd notebooks
    kaggle kernels push -p .

That uses notebooks/kernel-metadata.json (id vectolith/ash-prime-real-run, GPU, internet on,
2x T4). Then:

    kaggle kernels status vectolith/ash-prime-real-run
    kaggle kernels output vectolith/ash-prime-real-run -p ./out

If the API rejects machine_shape, create the kernel once in the UI with GPU T4 x2 and push
updates to it (`kaggle kernels push -p .` updates the same id).

## Resume after a crash

Rerun the cell that died.

- generation: the driver passes --resume and skips seed ids already on disk
- training: train_student.py writes to out/checkpoints with save_steps=25; rerun with
  --resume added to continue from the latest checkpoint

## What "done" looks like

- teacher-probe.json has a candidate name and a tokens_per_second number
- corpus/generation-manifest.json has accepted, accept_rate, tokens_per_second, per_domain
- students/*/metrics.json has train_loss, global_step, train_seconds
- students/*/eval.json has 30 responses + flag_counts
- run-summary.json collects all four

Send those files (or the dataset links) to the assistant for grading. Do not trust a score
that is not in one of those files.
