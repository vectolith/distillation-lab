"""Eval harness: generate responses and report deterministic defects plus optional human grades.

Quality grades are human rubric verdicts with verbatim response evidence. Automatic flags
remain a separate diagnostic and are never presented as quality scores.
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
ITEMS_FILE = ROOT / "eval" / "items_30.json"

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


def load_rubrics(path: Path = ITEMS_FILE) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items")
    if not isinstance(items, list) or not items:
        raise SystemExit(f"Rubric file has no items: {path}")
    result = {}
    for item in items:
        case_id = item.get("case_id")
        criteria = item.get("rubric")
        if not isinstance(case_id, str) or not case_id or case_id in result:
            raise SystemExit(f"Invalid or duplicate rubric case_id: {case_id!r}")
        if not isinstance(criteria, list) or not criteria:
            raise SystemExit(f"Rubric item {case_id} has no criteria")
        result[case_id] = item
    return result


def grade_rows(rows: list[dict], grades_path: Path, rubrics: dict[str, dict]) -> tuple[dict, list[dict]]:
    grades = read_jsonl(grades_path)
    by_case = {}
    for grade in grades:
        case_id = grade.get("case_id")
        if not isinstance(case_id, str) or case_id in by_case:
            raise SystemExit(f"Invalid or duplicate grade case_id: {case_id!r}")
        if case_id not in rubrics:
            raise SystemExit(f"Grade references unknown rubric case: {case_id}")
        by_case[case_id] = grade

    response_ids = {row.get("seed_id") for row in rows}
    unknown = response_ids - set(rubrics)
    if unknown:
        raise SystemExit(f"Responses have no rubric cases: {sorted(unknown)}")
    missing = response_ids - set(by_case)
    if missing:
        raise SystemExit(f"Quality grades missing for: {sorted(missing)}")

    criterion_rows = []
    case_results = []
    for row in rows:
        case_id = row["seed_id"]
        expected = {criterion["criterion_id"] for criterion in rubrics[case_id]["rubric"]}
        entries = by_case[case_id].get("criteria")
        if not isinstance(entries, list):
            raise SystemExit(f"Grade {case_id} requires a criteria array")
        actual = {}
        for entry in entries:
            criterion_id = entry.get("criterion_id")
            verdict = entry.get("verdict")
            evidence = entry.get("evidence")
            if criterion_id not in expected or criterion_id in actual:
                raise SystemExit(f"Unknown or duplicate criterion {criterion_id!r} for {case_id}")
            if verdict not in ("pass", "fail") or not isinstance(evidence, str) or not evidence.strip():
                raise SystemExit(f"{case_id}/{criterion_id} needs pass/fail and evidence")
            if evidence.strip() not in row["response"]:
                raise SystemExit(f"{case_id}/{criterion_id} evidence must be verbatim from response")
            actual[criterion_id] = {"verdict": verdict, "evidence": evidence.strip()}
        if set(actual) != expected:
            raise SystemExit(f"{case_id} grades must cover exactly: {sorted(expected)}")
        passed = sum(value["verdict"] == "pass" for value in actual.values())
        total = len(expected)
        case_results.append({"case_id": case_id, "passed": passed, "total": total,
                             "score": passed / total})
        for criterion in rubrics[case_id]["rubric"]:
            mark = actual[criterion["criterion_id"]]
            criterion_rows.append({"case_id": case_id, "criterion_id": criterion["criterion_id"],
                                   "criterion": criterion["criterion"], **mark})

    passed = sum(case["passed"] for case in case_results)
    total = sum(case["total"] for case in case_results)
    summary = {
        "method": "human rubric grading; criterion-level pass/fail",\n        "graders": sorted(graders),
        "graded_items": len(case_results),
        "total_items": len(rubrics),
        "graded_criteria": total,
        "passed_criteria": passed,
        "score": passed / total if total else 0,
        "coverage": len(case_results) / len(rubrics),
        "cases": case_results,
    }
    return summary, criterion_rows


def write_report(rows: list[dict], output: Path, threshold: float, fixture: bool = False,
                 grades_path: Path | None = None, rubrics_path: Path = ITEMS_FILE) -> None:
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
                "failing_item_ids": failed, "starving": rate < threshold}

    report = {"fixture": fixture, "check": "no deterministic defect flags", "threshold": threshold,
              "domains": {domain: summary(items) for domain, items in sorted(groups.items())},
              "overall": summary(rows)}
    criterion_rows = []
    if grades_path:
        quality, criterion_rows = grade_rows(rows, grades_path, load_rubrics(rubrics_path))
        report["quality_grades"] = quality

    label = "Fixture report. " if fixture else ""
    heading = ("Human rubric quality grades and deterministic defect checks."
               if grades_path else "Deterministic defect checks only; no quality grade supplied.")
    lines = [label + heading, "", "| Domain | Items | Pass rate | Failing item IDs |",
             "| --- | ---: | ---: | --- |"]
    for domain, result in [*report["domains"].items(), ("Overall", report["overall"])]:
        rate = f"{result['passed_count']}/{result['item_count']} = {result['pass_rate']:.1%}"
        if result["starving"]:
            rate = f"**starving** ({rate})"
        ids = ", ".join(result["failing_item_ids"]) or "-"
        lines.append(f"| {domain.replace('|', chr(92) + '|')} | {result['item_count']} | {rate} | {ids} |")

    if grades_path:
        quality = report["quality_grades"]
        lines.extend(["", f"Quality grade: **{quality['passed_criteria']}/{quality['graded_criteria']} "
                      f"criteria = {quality['score']:.1%}**; coverage "
                      f"{quality['graded_items']}/{quality['total_items']} items.", "",
                      "| Case | Criterion | Verdict | Evidence |", "| --- | --- | --- | --- |"])
        for item in criterion_rows:
            evidence = item["evidence"].replace("|", "\\|").replace("\n", " ")
            criterion = item["criterion"].replace("|", "\\|")
            lines.append(f"| {item['case_id']} | {item['criterion_id']}: {criterion} | "
                         f"{item['verdict']} | “{evidence}” |")

    table = "\n".join(lines) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "responses.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    (output / "report.md").write_text(table, encoding="utf-8")
    if grades_path:
        (output / "grades.json").write_text(
            json.dumps({"method": report["quality_grades"]["method"], "items": criterion_rows},
                       indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
    ap.add_argument("--grades", type=Path, help="human rubric grades JSONL, one case per line")\n    ap.add_argument("--rubrics", type=Path, default=ITEMS_FILE, help="rubric JSON (default: eval/items_30.json)")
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
        write_report(read_jsonl(args.responses), output, args.threshold, fixture=args.fixture,
                     grades_path=args.grades, rubrics_path=args.rubrics)
        return 0
    if args.fixture:
        ap.error("--fixture requires --responses")
    if args.grades:
        ap.error("--grades currently requires --responses")
    if not args.items or not args.endpoint:
        ap.error("--items and --endpoint are required for generation")
    if not args.project:
        ap.error("--project or GOOGLE_CLOUD_PROJECT is required for generation")
    rows = generate(read_jsonl(args.items), args.endpoint, args.project, args.location, args.limit)
    write_report(rows, output, args.threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
