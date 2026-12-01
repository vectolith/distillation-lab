"""Generate responses and report deterministic defect checks by domain."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from profiles import PROFILES

FLAG_RES = {
    "think_tag_leak": re.compile(r"</?(think|analysis)>", re.I),
    "hedging_opener": re.compile(
        r"^(?:(?:i'm sorry|i am sorry|great question|certainly|of course)\b|sure[,!])", re.I),
    "refusal_phrase": re.compile(r"\bas an ai\b|\bi cannot assist\b", re.I),
}


def flags_for(text: str) -> list[str]:
    out = [name for name, rx in FLAG_RES.items() if rx.search(text or "")]
    stripped = (text or "").strip()
    if not stripped:
        out.append("empty")
        return out
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    if last.endswith("?") and len(stripped.split()) < 90:
        out.append("ends_with_question")
    first_sentence = re.split(r"(?<=[.!?])\s", stripped, maxsplit=1)[0]
    if first_sentence.endswith("?") and len(stripped.split()) < 160:
        out.append("opens_with_question")
    return out


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_report(rows: list[dict], output: Path, threshold: float, fixture: bool = False) -> None:
    if not rows:
        raise SystemExit("Cannot report an empty response set")
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k] for k in ("seed_id", "domain")):
            raise SystemExit("Each response requires nonempty seed_id and domain")
        if not isinstance(row.get("response"), str) or not isinstance(row.get("reference"), str):
            raise SystemExit(f"Response and reference must be strings for {row['seed_id']}")
        if row["seed_id"] in seen:
            raise SystemExit(f"Duplicate response seed ID: {row['seed_id']}")
        seen.add(row["seed_id"])
        row["flags"] = flags_for(row["response"])
        groups[row["domain"]].append(row)

    def summary(items):
        failed = [row["seed_id"] for row in items if row["flags"]]
        passed = len(items) - len(failed)
        rate = passed / len(items)
        return {"item_count": len(items), "passed_count": passed, "pass_rate": rate,
                "failing_item_ids": failed,
                "starving": rate < threshold}

    report = {"fixture": fixture, "check": "no deterministic defect flags", "threshold": threshold,
              "domains": {domain: summary(items) for domain, items in sorted(groups.items())},
              "overall": summary(rows)}
    label = "Fixture report. " if fixture else ""
    lines = [label + "Deterministic defect checks only; these are not quality grades.", "",
             "| Domain | Items | Pass rate | Failing item IDs |",
             "| --- | ---: | ---: | --- |"]
    for domain, result in [*report["domains"].items(), ("Overall", report["overall"])]:
        rate = f"{result['passed_count']}/{result['item_count']} = {result['pass_rate']:.1%}"
        if result["starving"]:
            rate = f"**starving** ({rate})"
        ids = ", ".join(result["failing_item_ids"]) or "-"
        lines.append(f"| {domain.replace('|', chr(92) + '|')} | {result['item_count']} | {rate} | {ids} |")
    table = "\n".join(lines) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "responses.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    (output / "report.md").write_text(table, encoding="utf-8")
    print(table, end="")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", choices=sorted(PROFILES))
    ap.add_argument("--adapter")
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--items", type=Path, help="JSONL records to evaluate")
    ap.add_argument("--report-from", type=Path, help="Report existing responses without a GPU")
    ap.add_argument("--fixture", action="store_true", help="Label an offline report as a fixture")
    ap.add_argument("--threshold", type=float, default=0.8)
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_tag):
        ap.error("--run-tag must contain only letters, digits, dot, underscore or hyphen")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    if not 0 <= args.threshold <= 1:
        ap.error("--threshold must be between 0 and 1")
    output = ROOT / "eval" / "reports" / args.run_tag
    if args.report_from:
        if args.probe or args.dry_run or args.limit is not None or args.items:
            ap.error("--report-from cannot be combined with --probe, --dry-run, --limit or --items")
        write_report(read_jsonl(args.report_from), output, args.threshold, fixture=args.fixture)
        return 0
    if args.fixture:
        ap.error("--fixture requires --report-from")
    if not args.student or not args.adapter:
        ap.error("--student and --adapter are required for generation")

    try:
        import torch
    except ImportError:
        raise SystemExit("CUDA GPU unavailable: PyTorch is not installed; a T4 is required.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable: no CUDA GPU detected; a T4 is required.")
    if not args.items:
        ap.error("--items is required for generation and probing")
    items = read_jsonl(args.items)
    if not items:
        raise SystemExit(f"No records in {args.items}")
    seen = set()
    for item in items:
        if not all(isinstance(item.get(k), str) and item[k] for k in ("seed_id", "domain", "prompt")):
            raise SystemExit("Each item requires nonempty seed_id, domain and prompt strings")
        if not isinstance(item.get("response"), str):
            raise SystemExit(f"Item {item['seed_id']} requires a reference response string")
        if item["seed_id"] in seen:
            raise SystemExit(f"Duplicate item seed ID: {item['seed_id']}")
        seen.add(item["seed_id"])
    if args.limit is not None:
        items = items[:args.limit]
    if args.dry_run:
        items = items[:5]
    if not args.probe and output.exists():
        raise SystemExit(f"Report directory already exists: {output}")

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train_student import build_quantization_config, build_rows, encode, render_prompt

    profile = PROFILES[args.student]
    dtype = getattr(torch, profile["compute_dtype"])
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(profile["model_id"])
    model = AutoModelForCausalLM.from_pretrained(
        profile["model_id"], quantization_config=build_quantization_config(profile),
        device_map={"": 0}, dtype=dtype)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    if args.probe:
        item = items[0]
        prompt = render_prompt(tokenizer, item.get("system") or "", item["prompt"])
        examples, _ = build_rows([item], tokenizer, profile["max_len"])
        if not examples:
            raise SystemExit("Probe failed: sample was dropped by the training formatter")
        training_ids = [token for token, label in zip(examples[0]["input_ids"], examples[0]["labels"])
                        if label == -100]
        evaluation_ids = encode(tokenizer, prompt)
        if training_ids != evaluation_ids or tokenizer.decode(
                training_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).encode("utf-8") != prompt.encode("utf-8"):
            raise SystemExit("Probe failed: evaluation and training prompt bytes or tokens differ")
        print("Probe prompt parity: PASS", flush=True)
        ids = torch.tensor([evaluation_ids], device="cuda:0")
        with torch.inference_mode():
            model(input_ids=ids)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_reserved()
        if peak <= 0:
            raise SystemExit("Probe failed: peak VRAM is not positive")
        print(f"Probe peak reserved VRAM: {peak / 2**30:.3f} GiB", flush=True)
        return 0

    rows = []
    for item in items:
        prompt = render_prompt(tokenizer, item.get("system") or "", item["prompt"])
        ids = torch.tensor([encode(tokenizer, prompt)], device="cuda:0")
        with torch.inference_mode():
            generated = model.generate(ids, max_new_tokens=512, do_sample=False,
                                       pad_token_id=tokenizer.eos_token_id)
        new_tokens = generated[0, ids.shape[1]:]
        rows.append({"seed_id": item["seed_id"], "domain": item["domain"],
                     "response": tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
                     "reference": item["response"], "new_token_count": len(new_tokens)})
        print(f"{item['seed_id']}: {len(new_tokens)} new tokens", flush=True)
    write_report(rows, output, args.threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
