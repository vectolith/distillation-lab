"""Generate the 30-item eval transcript for one student adapter.

Grading is done by the assistant reading the transcript, per item. This script only
produces the raw material plus deterministic defect flags that need no judge model:

  think_tag_leak        response contains  <think  or  </think
  ends_with_question    last non-empty line is a question and the reply is short
  refinement_question   reply's first sentence is a question inviting the user to clarify
  empty_or_refusal      no content, or a canned refusal phrase
  hedging_openers       starts with "I'm sorry" / "Great question" / "Sure,"
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = (
    "You are a direct, competent assistant. Answer the question that was asked. "
    "Lead with the answer, then the reasoning that matters, then the one caveat that "
    "changes the decision. No preamble, no filler, no lists of generic advice. If the "
    "facts are insufficient, say what is missing and what you can still conclude. "
    "Never invent numbers, sources or completions."
)

FLAG_RES = {
    "think_tag_leak": re.compile(r"</?(think|analysis)>", re.I),
    "hedging_opener": re.compile(r"^(i'm sorry|i am sorry|great question|sure[,!]|certainly|of course)\b", re.I),
    "refusal_phrase": re.compile(r"\bas an ai\b|\bi cannot assist\b", re.I),
}


def flags_for(text: str) -> list[str]:
    out = [name for name, rx in FLAG_RES.items() if rx.search(text or "")]
    stripped = (text or "").strip()
    if not stripped:
        out.append("empty")
        return out
    lines = [l.strip() for l in stripped.splitlines() if l.strip()]
    last = lines[-1] if lines else ""
    if last.endswith("?") and len(stripped.split()) < 90:
        out.append("ends_with_question")
    first_sentence = re.split(r"(?<=[.!?])\s", stripped, maxsplit=1)[0]
    if first_sentence.endswith("?") and len(stripped.split()) < 160:
        out.append("opens_with_question")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, choices=["ash-prime", "fyr-prima"])
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--items", default=str(Path(__file__).parent / "items_30.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    args = ap.parse_args()

    items = json.loads(Path(args.items).read_text())["items"]
    tok = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    outputs = []
    started = time.time()
    for item in items:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["prompt"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0][ids.shape[-1]:], skip_special_tokens=True).strip()
        outputs.append({
            "case_id": item["case_id"],
            "prompt": item["prompt"],
            "response": text,
            "flags": flags_for(text),
        })
        print(f"{item['case_id']} flags={outputs[-1]['flags']}", flush=True)

    payload = {
        "student": args.student,
        "base_model": args.model_id,
        "adapter": args.adapter,
        "items": len(outputs),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "greedy": True,
        "max_new_tokens": args.max_new_tokens,
        "seconds": round(time.time() - started, 1),
        "flag_counts": {f: sum(1 for o in outputs if f in o["flags"]) for f in
                        ("think_tag_leak", "ends_with_question", "opens_with_question",
                         "hedging_opener", "empty", "refusal_phrase")},
        "outputs": outputs,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(json.dumps(payload["flag_counts"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
