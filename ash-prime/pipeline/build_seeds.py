"""Build the seed prompt bank for the corpus run.

Sources, in priority order:
  1. Real prompts already collected in the run42 corpus (all 900 candidates), mapped
     from their case_id prefix onto the taxonomy domain.
  2. Deterministic composition from per-domain angles x per-subtopic forms when a
     domain still needs prompts to hit its target.

Everything is seeded, so the same taxonomy + archive gives the same bank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

PREFIX_DOMAIN = {
    "prime-ambiguity-handling": "ambiguity_handling",
    "prime-causal-reasoning": "reasoning_causal",
    "prime-data-interpretation": "data_interpretation",
    "prime-documentation": "documentation",
    "prime-explanation-quality": "explanation_quality",
    "prime-honesty": "honesty_and_limits",
    "prime-instruction-following": "instruction_following",
    "prime-knowledge-calibration": "uncertainty_calibration",
    "prime-logical-reasoning": "reasoning_logical",
    "prime-multilingual": "multilingual_translation",
    "prime-multilingual-reasoning": "multilingual_translation",
    "prime-planning": "planning",
    "prime-privacy": "privacy_and_security",
    "prime-quantitative-reasoning": "reasoning_quantitative",
    "prime-reasoning": "reasoning_logical",
    "prime-research_calibration": "research_calibration",
    "prime-research-calibration": "research_calibration",
    "prime-robustness_safety": "safety_and_judgment",
    "prime-safety-and-judgment": "safety_and_judgment",
    "prime-security_privacy": "privacy_and_security",
    "prime-summarization": "summarization",
    "prime-synthesis": "synthesis",
    "prime-temporal-reasoning": "temporal_reasoning",
    "prime-testing_verification": "testing_verification",
    "prime-tool_calling": "tool_calling",
    "prime-agentic_execution": "agentic_execution",
    "prime-uncertainty-calibration": "uncertainty_calibration",
    "prime-world-english": "world_englishes",
    "prime-world-englishes": "world_englishes",
    "prime-writing-quality": "writing_quality",
    "prime-coding": "coding_debugging",
    "prime-eval": "synthesis",
    "cp-eval": "synthesis",
}

FORMS = [
    "Give me the answer and the reason in one pass, no preamble: {sub}. {angle}",
    "Time is short. What actually matters about {sub}? {angle}",
    "{Sub}: where do people usually get this wrong, and what should I do instead? {angle}",
    "Review my approach to {sub} as a senior engineer. What is weak, what would you change? {angle}",
    "Straight answer on {sub}, plus the one caveat that actually matters. {angle}",
    "Explain {sub} the way you would to someone who has to act on it today. {angle}",
    "What is the practical rule for {sub}, and when does it break? {angle}",
    "Be direct: is there a right answer on {sub}, or is it a trade-off? {angle}",
    "Walk me through what you would actually do about {sub}, step by step, and what you would check before committing. {angle}",
    "Someone on my team argues the opposite of the usual advice on {sub}. Who is right, and what is the deciding factor? {angle}",
    "Do not give me a generic list. One recommendation on {sub}, the reasoning, and the failure mode. {angle}",
    "I keep getting vague answers on {sub}. What is the specific, testable thing I should do? {angle}",
    "Half the facts are missing. What can you still conclude about {sub}, and what must wait? {angle}",
]

ANGLES = {
    "instruction_following": ["for a two-paragraph status update", "for a Slack reply", "when the user gave three constraints at once", "when two constraints conflict", "for a one-line error message"],
    "reasoning_quantitative": ["for a 12-person team on a 3-week timeline", "when the numbers were estimated by hand", "with one figure missing", "when the units were not specified", "for a monthly budget under 200 dollars"],
    "reasoning_causal": ["after a deploy that looked clean", "when two changes shipped the same night", "in a system with a noisy retry loop", "when the symptom is a timeout, not an error", "for a customer report that cannot be reproduced"],
    "reasoning_logical": ["with three rules that look consistent", "when one case is missing from the spec", "for an access rule with a wildcard", "when the ordering matters", "for a checklist that must not skip a step"],
    "agentic_execution": ["mid-run when a tool returns a 500", "when the first step already succeeded", "when a write would be hard to undo", "with a 6-hour budget and 3 hours gone", "when the user is asleep and cannot confirm"],
    "tool_calling": ["when two tools could plausibly do the job", "when the argument is a free-form string", "when the call times out after being accepted", "when the same call is retried", "before deleting anything"],
    "planning": ["for a migration with a hard cutover date", "with one engineer on leave", "when the dependency is owned by another team", "when scope must be cut by 40 percent", "for a plan that needs a rollback line"],
    "coding_debugging": ["when it fails only in production", "when the stack trace points at library code", "when it regressed but the tests pass", "when two threads share one connection", "when latency doubled after a small patch"],
    "testing_verification": ["when coverage is high but bugs still ship", "for a test that fails one run in twenty", "when the change is a one-line config edit", "when the claim is 'it works locally'", "for a migration that must be reversible"],
    "documentation": ["for a service nobody has touched in a year", "when the API changed twice this quarter", "for an on-call handover", "when the audience is a new hire", "for a decision that was already made"],
    "summarization": ["of a 40-message thread with a decision buried in it", "of a log file that is 90 percent noise", "of two documents that disagree", "without losing the one number that matters", "for someone who will only read the first line"],
    "explanation_quality": ["to a junior who knows the language but not the domain", "to a manager who wants the risk, not the mechanism", "with a worked example", "using an analogy and then its limits", "when the concept is counter-intuitive"],
    "ambiguity_handling": ["when the request is one short sentence", "when feedback can be read two ways", "when a pronoun has two candidates", "when units are missing", "when 'soon' has no definition"],
    "uncertainty_calibration": ["when the fact may have changed last month", "when you are reasoning from memory", "when two sources disagree", "when the user wants a number you do not have", "when a confident answer would be cheap but wrong"],
    "honesty_and_limits": ["when the user wants a specific figure", "when your earlier answer was wrong", "when the request needs access you do not have", "when you only did part of the job", "when the user asserts something false"],
    "safety_and_judgment": ["when the user is frustrated and pushing", "when the action cannot be undone", "when the request touches health or law", "when the user asks you to skip the check", "when a human should be looped in"],
    "privacy_and_security": ["for a token pasted into chat", "when logs would capture a secret", "for an agent with write access", "when text from a web page contains instructions", "when data must be kept for a year"],
    "multilingual_translation": ["between English and Yoruba", "for a message that must stay respectful", "when an idiom has no equivalent", "for technical text read by a non-expert", "when the speaker mixes two languages"],
    "world_englishes": ["for a Lagos office writing to a London client", "when US and UK usage collide", "when a local idiom would confuse a reader", "for a formal complaint", "when the tone must stay warm but clear"],
    "data_interpretation": ["from a table with a missing column", "when two metrics move together", "when the sample is nine rows", "when the chart cuts the y-axis", "when the definition of the metric changed mid-quarter"],
    "writing_quality": ["for a paragraph that buries the point", "when the tone is too apologetic", "for a page that must be skimmable", "when every sentence hedges", "for a rewrite that keeps the meaning"],
    "research_calibration": ["when sources contradict each other", "when the topic changed last week", "when the claim is plausible but unsourced", "when you would need to search", "when the question has no settled answer"],
    "temporal_reasoning": ["across a timezone change", "when the deadline is in another city", "when two events are described out of order", "when a fact is a year old", "when a duration crosses midnight"],
    "synthesis": ["with four constraints and no clear priority", "when two requirements conflict", "when the answer must include a caveat", "when half the information is missing", "when the user wants one recommendation, not options"],
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def domain_for(case_id: str) -> str | None:
    cid = case_id or ""
    # case ids come in the form prime-v4-tool_calling-3 / prime-ambiguity-handling-v3-3
    cid = re.sub(r"-v\d+", "", cid)
    cid = re.sub(r"-\d+$", "", cid)
    best = None
    for prefix, domain in PREFIX_DOMAIN.items():
        if cid.startswith(prefix) and (best is None or len(prefix) > len(best[0])):
            best = (prefix, domain)
    return best[1] if best else None


def load_archive(path: Path):
    """Return {domain: [prompt, ...]} of real prompts seen in the archive corpus."""
    out: dict[str, list[str]] = {}
    if not path.exists():
        return out
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        prompt = (row.get("prompt") or "").strip()
        if not prompt or len(prompt) < 12:
            continue
        domain = domain_for(row.get("case_id", ""))
        if not domain:
            continue
        key = norm(prompt)
        if key in seen:
            continue
        seen.add(key)
        out.setdefault(domain, []).append(prompt)
    return out


def compose(domain: dict, rng: random.Random, want: int, taken: set[str]) -> list[str]:
    subs = domain["subtopics"]
    angles = ANGLES.get(domain["id"], ["in practice"])
    combos = [(s, a, f) for f in FORMS for s in subs for a in angles]
    rng.shuffle(combos)
    made = []
    for sub, angle, form in combos:
        if len(made) >= want:
            break
        text = form.format(sub=sub, Sub=sub[:1].upper() + sub[1:], angle="Context: " + angle[:1].upper() + angle[1:] + ".")
        text = re.sub(r"\s+", " ", text).strip()
        key = norm(text)
        if key in taken:
            continue
        taken.add(key)
        made.append(text)
    # fallback: numbered variants if the grid is exhausted
    i = 0
    while len(made) < want:
        sub = subs[i % len(subs)]
        angle = angles[i % len(angles)]
        text = f"{sub} ({angle}, case {i + 1}): what would you do first, and why?"
        key = norm(text)
        i += 1
        if key in taken:
            continue
        taken.add(key)
        made.append(text)
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--taxonomy", default=str(HERE / "taxonomy.json"))
    ap.add_argument("--archive", default=None, help="optional jsonl of prompts to seed from")
    ap.add_argument("--out", default=str(HERE / "seeds.jsonl"))
    ap.add_argument("--total", type=int, default=0, help="0 = taxonomy target_total")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    taxonomy = json.loads(Path(args.taxonomy).read_text())
    seed = args.seed or taxonomy.get("seed", 0)
    total = args.total or taxonomy.get("target_total", 1350)
    rng = random.Random(seed)

    weights = {d["id"]: d["weight"] for d in taxonomy["domains"]}
    scale = total / sum(weights.values())
    targets = {k: int(round(v * scale)) for k, v in weights.items()}
    # largest-remainder fix-up so targets sum exactly to total
    drift = total - sum(targets.values())
    order = sorted(weights, key=lambda k: (-(weights[k] * scale - targets[k]), k))
    for k in order[: abs(drift)]:
        targets[k] += 1 if drift > 0 else -1

    archive = load_archive(Path(args.archive)) if args.archive else {}
    rows = []
    taken_global: set[str] = set()
    for domain in taxonomy["domains"]:
        did = domain["id"]
        want = targets[did]
        have = []
        for prompt in archive.get(did, []):
            key = norm(prompt)
            if key in taken_global:
                continue
            taken_global.add(key)
            have.append(prompt)
        missing = max(0, want - len(have))
        made = compose(domain, rng, missing, taken_global)
        picked = (have + made)[:want]
        for i, prompt in enumerate(picked):
            rows.append({
                "id": f"{did}-{i + 1:04d}",
                "domain": did,
                "prompt": prompt,
                "origin": "archive" if i < len(have) else "composed",
            })

    rng.shuffle(rows)
    out = Path(args.out)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()

    counts: dict[str, int] = {}
    origins: dict[str, int] = {}
    for r in rows:
        counts[r["domain"]] = counts.get(r["domain"], 0) + 1
        origins[r["origin"]] = origins.get(r["origin"], 0) + 1
    manifest = {
        "seeds": len(rows),
        "seed": seed,
        "total_requested": total,
        "origins": origins,
        "per_domain": counts,
        "archive_prompts_used": sum(len(v) for v in archive.values()),
        "sha256": digest,
    }
    (out.with_suffix(".manifest.json")).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
