"""Eval harness: generate responses from a tuned endpoint, or report existing ones.

Deterministic defect flags only - these are not quality grades.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FLAG_RES = {
    "think_tag_leak": re.compile(r"</?(think|analysis|thought)>", re.I),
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


def generate(items: list[dict], endpoint: str, project: str, location: str, limit: int | None) -> list[dict]:
    from google import genai

    client = genai.Client(vertexai=True, project=project, location=location)
    rows = []
    for item in items[:limit] if limit else items:
        for key in ("seed_id", "domain", "prompt"):
            if not isinstance(item.get(key), str) or not item[key]:
                raise SystemExit(f"Each item requires a nonempty {key}")
        response = client.models.generate_content(model=endpoint, contents=item["prompt"])
        text = (getattr(response, "text", None) or "").strip()
        rows.append({"seed_id": item["seed_id"], "domain": item["domain"], "prompt": item["prompt"],
                     "response": text, "reference": item.get("reference") or ""})
        print(f"{item['seed_id']}: {len(text.split())} words", flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--responses", type=Path, help="existing jsonl: seed_id, domain, response, reference")
    ap.add_argument("--items", type=Path, help="jsonl to generate from: seed_id, domain, prompt")
    ap.add_argument("--endpoint", help="tuned endpoint resource name")
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"))
    ap.add_argument("--location", default="us")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fixture", action="store_true", help="label an offline report as a fixture")
    ap.add_argument("--threshold", type=float, default=0.8)
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_tag):
        ap.error("--run-tag must contain only letters, digits, dot, underscore or hyphen")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    if not 0 <= args.threshold <= 1:
        ap.error("--threshold must be between 0 and 1")
    output = ROOT / "eval" / "reports" / args.run_tag
    if output.exists():
        raise SystemExit(f"Report directory already exists: {output}")

    if args.responses:
        if args.items or args.endpoint:
            ap.error("--responses cannot be combined with --items or --endpoint")
        write_report(read_jsonl(args.responses), output, args.threshold, fixture=args.fixture)
        return 0
    if args.fixture:
        ap.error("--fixture requires --responses")
    if not args.items or not args.endpoint:
        ap.error("--items and --endpoint are required for generation")
    if not args.project:
        ap.error("--project or GOOGLE_CLOUD_PROJECT is required for generation")
    rows = generate(read_jsonl(args.items), args.endpoint, args.project, args.location, args.limit)
    write_report(rows, output, args.threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
