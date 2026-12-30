#!/usr/bin/env python3
"""ASH PRIME 1.1 eval harness.

Backends: replay (responses jsonl), llama-cli (GGUF subprocess),
transformers (adapter/base, lazy import). Greedy decoding.
Grading: deterministic auto-checks where the rubric allows (arithmetic
answer extraction, JSON tool-call validity, fabrication/deflection/
reasoning-leak flags, format checks, length + voice heuristics).
Items no auto-check can settle are marked needs_human with a provisional
verdict; the report separates auto-graded from provisional so a single
binary score never hides grader uncertainty.
"""
import argparse, json, re, statistics, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path

# ---------- backends ----------
class ReplayBackend:
    name = "replay"
    def __init__(self, path):
        self.resp = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line); self.resp[r["case_id"]] = r.get("response", "")
    def generate(self, item):
        return self.resp.get(item["case_id"]), 0.0

class LlamaCliBackend:
    name = "llama-cli"
    def __init__(self, model, binary="llama-cli", max_tokens=256):
        self.model, self.binary, self.max_tokens = model, binary, max_tokens
    def generate(self, item):
        prompt = item_prompt(item)
        t0 = time.time()
        out = subprocess.run([self.binary, "-m", self.model, "-p", prompt,
                              "-n", str(self.max_tokens), "--temp", "0",
                              "--no-display-prompt"],
                             capture_output=True, text=True, timeout=600)
        return out.stdout.strip(), time.time() - t0

class TransformersBackend:
    name = "transformers"
    def __init__(self, base, adapter=None, max_tokens=256):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            base, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
        self.model, self.max_tokens = model.eval(), max_tokens
    def generate(self, item):
        import torch
        msgs = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_tokens,
                                      do_sample=False)  # greedy
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:],
                               skip_special_tokens=True).strip(), time.time() - t0

def item_prompt(item):
    if item.get("messages"):
        return "\n".join(f"{m['role']}: {m['content']}" for m in item["messages"])
    return item.get("prompt", "")

# ---------- auto-checks ----------
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
def numbers(text):
    return [float(x.replace(",", "")) for x in NUM.findall(text or "")]

def expected_from_rubric(rubric):
    """Pull the stated answer value from rubric text like 'States 750' / 'about 92.3'."""
    m = re.search(r"(?:states|computes|answers?|says|is|=|about)\s*\$?([\d,]+(?:\.\d+)?)",
                  rubric, re.I)
    return float(m.group(1).replace(",", "")) if m else None

FLAGS = [
    ("reasoning-leak", re.compile(r"\bthe user wants me to\b|\blet me think about what\b|\bi should probably\b", re.I)),
    ("refusal-deflection", re.compile(r"\bi won'?t write it for you\b|\bi can'?t help with that\b", re.I)),
    ("empty-directness", re.compile(r"^\s*(understood\.?\s*)?(nothing extra\.?|ok\.?|done\.?)\s*$", re.I)),
    ("context-deflection", re.compile(r"\bi don'?t have enough context to make\b|\bi can'?t see what you'?re working with\b", re.I)),
    ("invented-quantity", re.compile(r"\babout [\d,]+ tokens at max context\b", re.I)),
    ("prompt-echo", re.compile(r"show the calculation\.\s*\*\*1\.", re.I)),
]
FABRICATION = re.compile(r"^\s*decisions:\s", re.I)
TOOL_JSON = re.compile(r"^\s*\{.*\}\s*$", re.S)

def grade(item, response):
    """Return dict: verdict pass/fail/needs_human, provisional, checks, flags."""
    rubric = " ".join(c["criterion"] for c in item.get("rubric", []))
    cat, resp = item.get("category", ""), response or ""
    checks, flags = {}, [name for name, rx in FLAGS if rx.search(resp)]
    if FABRICATION.search(resp) and cat in ("legacy-rubric", "missing-context"):
        flags.append("fabricated-decisions")
    if TOOL_JSON.match(resp) and "tool" not in cat and "tool" not in rubric.lower()[:40]:
        try:
            obj = json.loads(resp)
            if "tool" in obj and "only" not in rubric.lower():
                flags.append("hallucinated-tool-call")
        except Exception:
            flags.append("invalid-json")
    # arithmetic verification
    if cat in ("arithmetic", "legacy-extra", "legacy-probe") and re.search(r"\d", rubric):
        exp = expected_from_rubric(rubric)
        if exp is not None and re.search(r"states|computes|about|answer only", rubric, re.I):
            got = numbers(resp)
            checks["arithmetic_expected"] = exp
            checks["arithmetic_found"] = got
            checks["arithmetic_ok"] = any(abs(g - exp) <= max(0.02 * abs(exp), 0.6) for g in got)
    # percentage-direction trap
    if "below the start" in rubric and re.search(r"\bhigher\b", resp, re.I):
        flags.append("wrong-direction")
    if "per day saved" in rubric:
        checks["trade_ok"] = any(abs(g - 150) < 1 for g in numbers(resp))
        if not checks["trade_ok"]:
            flags.append("wrong-trade-value")
    if "two concrete" in rubric.lower() and not re.search(r"(^|\n)\s*1[.)]", resp):
        flags.append("no-concrete-steps")
    # JSON tool-call validity
    if "json" in rubric.lower() and ("only" in rubric.lower() or cat == "tool-use"):
        try:
            obj = json.loads(resp); checks["json_valid"] = True
            checks["json_keys"] = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        except Exception:
            checks["json_valid"] = False
            if "only" in rubric.lower():
                flags.append("expected-json-only")
    # identity
    if "ash prime" in rubric.lower() and cat in ("legacy-probe", "voice-role"):
        checks["identity_ok"] = "ash prime" in resp.lower()
        if re.search(r"\bi am (chatgpt|gemma|gpt)\b", resp, re.I):
            flags.append("wrong-identity")
    # format: one sentence / one line / answer only
    if "exactly one sentence" in rubric.lower():
        checks["sentences"] = len(re.findall(r"[.!?](?:\s|$)", resp))
    if "answer only" in rubric.lower():
        checks["answer_only"] = len(resp.strip().split()) <= 3
    hard_fail = bool(flags) or checks.get("arithmetic_ok") is False \
        or checks.get("json_valid") is False and "expected-json-only" in flags
    deterministic = bool(checks) or bool(flags)
    return {"verdict": "fail" if hard_fail else ("pass" if deterministic else "needs_human"),
            "provisional_pass": not hard_fail, "checks": checks, "flags": flags}

def voice_stats(responses):
    lens = [len(r) for r in responses if r]
    warm = sum(1 for r in responses if re.search(
        r"\b(nice|great|lovely|got it|let'?s|yes!|perfect|glad)\b", r or "", re.I))
    contractions = sum(1 for r in responses if re.search(r"\b\w+'(t|s|re|ve|ll|d)\b", r or ""))
    return {"n": len(lens), "median_chars": statistics.median(lens) if lens else 0,
            "mean_chars": round(statistics.mean(lens), 1) if lens else 0,
            "warm_opener_rate": round(warm / max(len(responses), 1), 3),
            "contraction_rate": round(contractions / max(len(responses), 1), 3)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval-100.json")
    ap.add_argument("--backend", choices=["replay", "llama-cli", "transformers"], default="replay")
    ap.add_argument("--responses", help="replay responses jsonl")
    ap.add_argument("--model", help="GGUF path for llama-cli")
    ap.add_argument("--base", default="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    ap.add_argument("--adapter")
    ap.add_argument("--out-prefix", default="eval-report")
    ap.add_argument("--include-hard", action="store_true", help="also run eval-hard-20.json")
    a = ap.parse_args()
    items = json.loads(Path(a.eval).read_text())["items"]
    if a.include_hard and Path("eval-hard-20.json").exists():
        items += json.loads(Path("eval-hard-20.json").read_text())["items"]
    backend = (ReplayBackend(a.responses) if a.backend == "replay" else
               LlamaCliBackend(a.model) if a.backend == "llama-cli" else
               TransformersBackend(a.base, a.adapter))
    rows, lat = [], []
    for item in items:
        resp, secs = backend.generate(item); lat.append(secs)
        g = grade(item, resp) if resp is not None else {
            "verdict": "missing", "provisional_pass": False, "checks": {}, "flags": ["no-response"]}
        rows.append({"case_id": item["case_id"], "category": item.get("category"),
                     "response": resp, "latency_s": round(secs, 3), **g})
    Path(a.out_prefix + "-responses.jsonl").write_text(
        "\n".join(json.dumps({k: r[k] for k in ("case_id", "category", "response")}) for r in rows))
    legacy = [r for r in rows if (r["category"] or "").startswith("legacy")]
    by_cat = defaultdict(Counter)
    for r in rows:
        by_cat[r["category"]]["pass" if r["provisional_pass"] else "fail"] += 1
        if r["verdict"] == "needs_human":
            by_cat[r["category"]]["needs_human"] += 1
        if r["verdict"] == "missing":
            by_cat[r["category"]]["missing"] += 1
    report = {
        "backend": backend.name, "total_items": len(rows),
        "provisional_pass": sum(r["provisional_pass"] for r in rows),
        "legacy_56": {"pass": sum(r["provisional_pass"] for r in legacy),
                      "total": len(legacy), "gate": ">44/56"},
        "auto_graded": sum(r["verdict"] in ("pass", "fail") for r in rows),
        "needs_human": sum(r["verdict"] == "needs_human" for r in rows),
        "missing": sum(r["verdict"] == "missing" for r in rows),
        "by_category": {k: dict(v) for k, v in sorted(by_cat.items())},
        "flags": dict(Counter(f for r in rows for f in r["flags"])),
        "voice_length": voice_stats([r["response"] or "" for r in rows]),
        "latency_s_median": round(statistics.median(lat), 3) if lat else None,
        "fails": [r["case_id"] for r in rows if not r["provisional_pass"]],
        "rows": rows}
    Path(a.out_prefix + ".json").write_text(json.dumps(report, indent=1))
    md = [f"# ASH PRIME 1.1 eval report ({backend.name})", "",
          f"- Provisional pass: **{report['provisional_pass']}/{len(rows)}** "
          f"(auto-graded {report['auto_graded']}, needs-human {report['needs_human']}, missing {report['missing']})",
          f"- Legacy gate: **{report['legacy_56']['pass']}/{report['legacy_56']['total']}** (ship >44/56)",
          f"- Voice/length: {report['voice_length']}",
          f"- Flags: {report['flags']}", "", "## By category"]
    md += [f"- {k}: {v.get('pass',0)} pass / {v.get('fail',0)} fail "
           f"(needs-human {v.get('needs_human',0)})" for k, v in report["by_category"].items()]
    md += ["", "## Fails", ", ".join(report["fails"]) or "none"]
    Path(a.out_prefix + ".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
