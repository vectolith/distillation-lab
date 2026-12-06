#!/usr/bin/env python3
"""Corpus builder for ASH PRIME v9.

Reads the hand-written shards under data/corpus/ plus data/holdout/holdout.jsonl,
converts every record to the chat format used by the trainer, renders tool-call
records with the tokenizer's own chat template, validates every record, and writes
a stratified 90/10 split to data/train.jsonl and data/val.jsonl.

The checkpoint id is never written here. When a tokenizer is needed it is loaded
from MODEL_ID (environment or work/.private/model.env) and the value is never
printed, logged or stored.
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request

REPO = "vectolith/distillation-lab"
HF_CORPUS_REPO = "vectolith/ash-prime-v9"
HF_CORPUS_PREFIX = "corpus"
HF_HELPER_PREFIX = "code"
TRAIN_TARGET = 1172
VAL_TARGET = 130
SPLIT_SEED = 42
EXPECTED_DOMAINS = 24
TOLERANCE = 0.05

SYSTEM_PROMPT = (
    "You are a direct, competent assistant. Answer the question that was asked. "
    "Lead with the answer, then the reasoning that matters, then the one caveat "
    "that changes the decision. No preamble, no filler, no lists of generic advice. "
    "If the facts are insufficient, say what is missing and what you can still "
    "conclude. Never invent numbers, sources or completions."
)

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from the workspace and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 text file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "content": {"type": "string", "description": "Full file contents to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List the entries of a workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative directory path."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Full-text search across the workspace and return ranked matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search terms."},
                    "limit": {"type": "integer", "description": "Maximum number of matches."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_event",
            "description": "Check availability and book a calendar event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Event title."},
                    "start": {"type": "string", "description": "Start time, ISO 8601."},
                    "duration_minutes": {"type": "integer", "description": "Length in minutes."},
                    "attendees": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Attendee email addresses.",
                    },
                },
                "required": ["title", "start", "duration_minutes"],
            },
        },
    },
]

# A record is a placeholder only when the turn itself is nothing but a marker.
# Prose that talks about placeholders is real content and must survive.
PLACEHOLDER_PATTERNS = [
    re.compile(r"lorem ipsum", re.I),
    re.compile(r"^\s*(todo|tbd|fixme|xxx|n/?a|placeholder|insert here|your text here)\s*[.:!]*\s*$", re.I),
    re.compile(r"^\s*(\.\.\.|\u2026)\s*$"),
    re.compile(r"^\s*<[^<>]{1,40}>\s*$"),
    re.compile(r"^\s*\[?\s*(insert|add|fill in)\b[^.]{0,60}\]?\s*$", re.I),
    re.compile(r"^[\W_]{0,3}$"),
]

PATH_RE = re.compile(r"((?:[\w.-]+/)*[\w.-]+\.(?:md|ya?ml|json|jsonl|py|txt|csv|toml|ini|cfg|html|js|ts))")


# --------------------------------------------------------------------------- #
# checkpoint id resolution
# --------------------------------------------------------------------------- #
def resolve_model_id() -> str:
    """Return MODEL_ID from the environment, the private env file, or a secret.

    The value is used and discarded. It is never printed.
    """
    value = (os.environ.get("MODEL_ID") or "").strip()
    if value:
        return value

    env_file = os.path.join("work", ".private", "model.env")
    if os.path.isfile(env_file):
        with open(env_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("MODEL_ID="):
                    value = line.split("=", 1)[1].strip().strip("\"'")
                    if value:
                        return value

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        value = (UserSecretsClient().get_secret("MODEL_ID") or "").strip()
        if value:
            return value
    except Exception:
        pass
    return ""


def resolve_hf_token() -> str:
    value = (os.environ.get("HF_TOKEN") or "").strip()
    if value:
        return value
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# source material
# --------------------------------------------------------------------------- #
def _github_token() -> str:
    for key in ("GITHUB_TOKEN", "GH_TOKEN"):
        value = (os.environ.get(key) or "").strip()
        if value:
            return value
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
        for key in ("GITHUB_TOKEN", "GH_TOKEN"):
            try:
                value = (client.get_secret(key) or "").strip()
            except Exception:
                continue
            if value:
                return value
    except Exception:
        pass
    return ""


def _looks_like_corpus_root(path: str) -> bool:
    return os.path.isdir(os.path.join(path, "data", "corpus")) and os.path.isfile(
        os.path.join(path, "data", "holdout", "holdout.jsonl")
    )


def _setup_block(detail: str = "") -> str:
    """One message that names everything the run still needs, so a session shows it all at once."""
    rows = [
        ("HF_TOKEN", bool(resolve_hf_token()), "read token for the corpus, write token for the adapters"),
        ("MODEL_ID", bool(resolve_model_id()), "the private checkpoint id, as a Kaggle secret"),
        ("GITHUB_TOKEN", bool(_github_token()), "optional, only to read the corpus from the repo instead"),
    ]
    lines = ([detail, ""] if detail else []) + ["=== ASH PRIME v9 setup check ==="]
    for name, present, why in rows:
        lines.append(f"{'ok  ' if present else 'MISS'} {name}: {why}")
    lines.append("")
    lines.append("Add what is missing under Add-ons > Secrets in the notebook, then restart the session.")
    return "\n".join(lines)


def _fetch_repo(dest: str) -> str:
    """Download the repo tarball and return the extracted root."""
    token = _github_token()
    url = f"https://api.github.com/repos/{REPO}/tarball/main"
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        if token:
            raise SystemExit(
                _setup_block(
                    f"GitHub refused the token for {REPO} (HTTP {exc.code}). The token must be "
                    "fine-grained, scoped to that one repository, with Contents: Read-only."
                )
            )
        raise SystemExit(
            _setup_block(
                f"cannot fetch {REPO} (HTTP {exc.code}): the repository is private, so the corpus "
                "needs a token. Add a read-only GitHub token as the Kaggle secret GITHUB_TOKEN, "
                "or place the corpus under data/corpus/."
            )
        )
    except urllib.error.URLError as exc:
        raise SystemExit(f"cannot reach GitHub: {exc.reason}")

    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        archive.extractall(dest)
    entries = [d for d in os.listdir(dest) if os.path.isdir(os.path.join(dest, d))]
    if not entries:
        raise SystemExit("downloaded archive was empty")
    return os.path.join(dest, entries[0])


def _fetch_hf_corpus(dest: str) -> str:
    """Pull the corpus from the private hub repo, the route that needs no extra token."""
    token = resolve_hf_token()
    if not token:
        raise SystemExit(
            _setup_block("no local corpus and no HF_TOKEN, so the corpus cannot be fetched")
        )
    headers = {"Authorization": f"Bearer {token}"}
    listing = (
        f"https://huggingface.co/api/models/{HF_CORPUS_REPO}/tree/main/{HF_CORPUS_PREFIX}?recursive=true"
    )
    try:
        with urllib.request.urlopen(urllib.request.Request(listing, headers=headers), timeout=120) as response:
            entries = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise SystemExit(
            _setup_block(f"cannot list the corpus on the hub (HTTP {exc.code})")
        ) from None
    except urllib.error.URLError as exc:
        raise SystemExit(_setup_block(f"cannot reach the hub: {exc.reason}")) from None

    names = [
        entry["path"]
        for entry in entries
        if entry.get("type") == "file" and str(entry.get("path", "")).endswith(".jsonl")
    ]
    if not names:
        raise SystemExit(_setup_block("the hub repo has no corpus shards"))

    corpus_dir = os.path.join(dest, "data", "corpus")
    holdout_dir = os.path.join(dest, "data", "holdout")
    os.makedirs(corpus_dir, exist_ok=True)
    os.makedirs(holdout_dir, exist_ok=True)

    for path in names:
        url = f"https://huggingface.co/{HF_CORPUS_REPO}/resolve/main/{path}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=180) as response:
                payload = response.read()
        except urllib.error.HTTPError as exc:
            raise SystemExit(_setup_block(f"cannot download {path} (HTTP {exc.code})")) from None
        base = os.path.basename(path)
        target = (
            os.path.join(holdout_dir, "holdout.jsonl")
            if base == "holdout.jsonl"
            else os.path.join(corpus_dir, base)
        )
        with open(target, "wb") as handle:
            handle.write(payload)
    print(f"fetched {len(names)} corpus files from the hub")

    helper = f"https://huggingface.co/{HF_CORPUS_REPO}/resolve/main/{HF_HELPER_PREFIX}/push_adapters.py"
    try:
        with urllib.request.urlopen(urllib.request.Request(helper, headers=headers), timeout=120) as response:
            payload = response.read()
        with open(os.path.join(dest, "push_adapters.py"), "wb") as handle:
            handle.write(payload)
    except urllib.error.HTTPError:
        print("WARNING push_adapters.py not found on the hub, per-epoch pushes will be skipped")
    return dest


def locate_source(explicit: str | None) -> str:
    candidates = []
    if explicit:
        candidates.append(explicit)
    candidates.extend([".", os.path.dirname(os.path.abspath(__file__)), ".."])

    for candidate in candidates:
        if candidate and _looks_like_corpus_root(candidate):
            return os.path.abspath(candidate)

    if _github_token():
        print("corpus not found locally, fetching the repo archive")
        return _fetch_repo(tempfile.mkdtemp(prefix="ash-v9-src-"))

    print("corpus not found locally, fetching it from the hub")
    return _fetch_hf_corpus(tempfile.mkdtemp(prefix="ash-v9-src-"))


def load_records(root: str) -> list[dict]:
    records: list[dict] = []
    corpus_dir = os.path.join(root, "data", "corpus")
    for name in sorted(os.listdir(corpus_dir)):
        if not name.endswith(".jsonl"):
            continue
        with open(os.path.join(corpus_dir, name), "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    holdout = os.path.join(root, "data", "holdout", "holdout.jsonl")
    with open(holdout, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# --------------------------------------------------------------------------- #
# tool-call rendering
# --------------------------------------------------------------------------- #
def _tool_choice(prompt: str) -> tuple[str, dict] | None:
    """Pick a tool and its arguments for an action-shaped prompt."""
    low = prompt.lower()
    match = PATH_RE.search(prompt)
    path = match.group(1) if match else None

    if re.search(r"\b(create|write|save|make a (?:new )?file|scaffold)\b", low) and path:
        stem = os.path.splitext(os.path.basename(path))[0].replace("_", " ").replace("-", " ")
        return "write_file", {"path": path, "content": f"# {stem.title()}\n"}
    if re.search(r"\b(read|open|cat|inspect|load)\b", low) and path:
        return "read_file", {"path": path}
    if re.search(r"\b(list|enumerate|what is in|what's in)\b", low) and (path or "dir" in low):
        return "list_dir", {"path": path or "."}
    if re.search(r"\b(schedule|book|calendar|meeting|slot|clash)\b", low):
        return "schedule_event", {
            "title": "Team sync",
            "start": "2026-12-08T10:00:00+01:00",
            "duration_minutes": 30,
            "attendees": ["ops@example.com"],
        }
    if re.search(r"\b(search|look up|find|query|retrieve)\b", low):
        return "search", {"query": re.sub(r"[^a-z0-9 ]+", " ", low).strip()[:80], "limit": 10}
    return None


def _native_assistant_text(tokenizer, messages: list[dict], tools: list[dict]) -> str:
    """Render the final assistant turn with the tokenizer's own chat template."""
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tools=tools, tokenize=False, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False
    )
    if not full.startswith(prefix):
        raise ValueError("chat template is not prefix-stable for this turn")

    probe_marker = "\u0000ASH_V9_PROBE\u0000"
    probe = messages[:-1] + [{"role": "assistant", "content": probe_marker}]
    rendered = tokenizer.apply_chat_template(
        probe, tools=tools, tokenize=False, add_generation_prompt=False
    )
    if probe_marker not in rendered:
        raise ValueError("probe marker did not survive rendering")
    suffix = rendered.split(probe_marker, 1)[1]

    body = full[len(prefix):]
    if suffix and body.endswith(suffix):
        body = body[: -len(suffix)]
    return body.strip("\n")


def build_tool_record(record: dict, tokenizer) -> tuple[dict, str]:
    """Return the record and how the assistant turn was produced: call or advisory."""
    prompt = record["prompt"]
    tools = TOOL_SCHEMAS
    system = record.get("system") or SYSTEM_PROMPT
    choice = _tool_choice(prompt)

    if choice is None:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt, "tools": tools},
            {"role": "assistant", "content": record["response"]},
        ]
        return {"messages": messages}, "advisory"

    name, arguments = choice
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt, "tools": tools},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": name, "arguments": arguments}}
            ],
        },
    ]
    native = ""
    try:
        native = _native_assistant_text(tokenizer, messages, tools)
    except Exception:  # noqa: BLE001
        try:
            # some templates expect the arguments as an encoded JSON string
            messages[-1]["tool_calls"][0]["function"]["arguments"] = json.dumps(arguments)
            native = _native_assistant_text(tokenizer, messages, tools)
        except Exception:  # noqa: BLE001
            native = ""

    if not native.strip():
        # the template gave us nothing for this call, keep the written answer instead
        messages[-1] = {"role": "assistant", "content": record["response"]}
        return {"messages": messages}, "advisory"

    messages[-1] = {"role": "assistant", "content": native}
    return {"messages": messages}, "call"


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def validate(item: dict) -> str | None:
    messages = item.get("messages")
    if not messages:
        return "no messages"
    roles = [m.get("role") for m in messages]
    if roles[0] != "system":
        return "does not start with system"
    if len(messages) < 3:
        return "too few turns"
    for index in range(1, len(roles)):
        previous = roles[index - 1]
        expected = "assistant" if previous == "user" else "user"
        if roles[index] != expected:
            return f"roles do not alternate at {index}"
    if roles[-1] != "assistant":
        return "does not end with assistant"
    for message in messages:
        content = message.get("content")
        if content is None or not str(content).strip():
            return "empty content"
        text = str(content)
        for pattern in PLACEHOLDER_PATTERNS:
            if pattern.search(text):
                return f"placeholder text: {pattern.pattern}"
    if "tools" in messages[1] and not isinstance(messages[1]["tools"], list):
        return "tools is not a list"
    return None


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #
def allocate(counts: dict[str, int], val_total: int) -> dict[str, int]:
    """Largest-remainder allocation of the val side so the totals land exactly."""
    total = sum(counts.values())
    quotas = {domain: counts[domain] * val_total / total for domain in counts}
    allocation = {domain: int(quotas[domain]) for domain in counts}
    remainder = val_total - sum(allocation.values())
    order = sorted(counts, key=lambda d: (quotas[d] - allocation[d], d), reverse=True)
    for domain in order[:remainder]:
        allocation[domain] += 1
    return allocation


def split(items: list[dict], rng: random.Random) -> tuple[list[dict], list[dict], dict]:
    by_domain: dict[str, list[dict]] = {}
    for item in items:
        by_domain.setdefault(item["domain"], []).append(item)

    counts = {domain: len(rows) for domain, rows in by_domain.items()}
    val_allocation = allocate(counts, VAL_TARGET)

    train: list[dict] = []
    val: list[dict] = []
    table = {}
    for domain in sorted(by_domain):
        rows = list(by_domain[domain])
        rng.shuffle(rows)
        take = val_allocation[domain]
        val_rows = rows[:take]
        train_rows = rows[take:]
        train.extend(train_rows)
        val.extend(val_rows)
        table[domain] = (len(train_rows), len(val_rows))

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val, table


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    explicit = None
    argv = sys.argv[1:]
    for index, arg in enumerate(argv):
        if arg == "--corpus-dir" and index + 1 < len(argv):
            explicit = argv[index + 1]
        elif arg.startswith("--corpus-dir="):
            explicit = arg.split("=", 1)[1]

    local_root = next(
        (c for c in [explicit, ".", os.path.dirname(os.path.abspath(__file__)), ".."] if c and _looks_like_corpus_root(c)),
        None,
    )

    root = locate_source(explicit)
    print(f"source root: {root}")
    if local_root is None:
        print(_setup_block())

    # keep the push helper next to the scripts when the archive was the only source
    for helper in ("push_adapters.py",):
        if not os.path.isfile(helper) and os.path.isfile(os.path.join(root, helper)):
            shutil.copy(os.path.join(root, helper), helper)
            print(f"materialized {helper} from the source")

    records = load_records(root)
    print(f"loaded {len(records)} source records")

    tokenizer = None
    model_id = resolve_model_id()
    if model_id:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                model_id, token=resolve_hf_token() or None
            )
            print("tokenizer loaded for native tool-call rendering")
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING tokenizer unavailable ({type(exc).__name__}), tool calls render as plain turns")
    else:
        print("WARNING MODEL_ID not set, tool calls render as plain turns")

    items: list[dict] = []
    dropped = 0
    tool_calls = 0
    tool_plain = 0
    for record in records:
        domain = record.get("domain")
        prompt = (record.get("prompt") or "").strip()
        response = (record.get("response") or "").strip()
        if not domain or not prompt or not response:
            dropped += 1
            continue

        if domain == "tool_calling" and tokenizer is not None:
            item, kind = build_tool_record(record, tokenizer)
            if kind == "call":
                tool_calls += 1
            else:
                tool_plain += 1
            item["domain"] = domain
        elif domain == "tool_calling":
            item = {
                "messages": [
                    {"role": "system", "content": record.get("system") or SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ],
                "domain": domain,
            }
        else:
            item = {
                "messages": [
                    {"role": "system", "content": record.get("system") or SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ],
                "domain": domain,
            }

        reason = validate(item)
        if reason is not None:
            dropped += 1
            continue
        items.append(item)

    print(f"validated {len(items)} records, dropped {dropped}")

    rng = random.Random(SPLIT_SEED)
    train, val, table = split(items, rng)

    for row in train + val:
        row.pop("domain", None)

    write_jsonl(os.path.join("data", "train.jsonl"), train)
    write_jsonl(os.path.join("data", "val.jsonl"), val)

    print()
    print(f"{'domain':<28}{'train':>8}{'val':>8}")
    print("-" * 44)
    for domain in sorted(table):
        tr, va = table[domain]
        print(f"{domain:<28}{tr:>8}{va:>8}")
    print("-" * 44)
    print(f"{'TOTAL':<28}{len(train):>8}{len(val):>8}")
    print()
    print(f"domains: {len(table)} (expected {EXPECTED_DOMAINS})")
    print(f"tool-call records: {tool_calls} (with tools attached), advisory: {tool_plain}")
    print(f"wrote data/train.jsonl ({len(train)}) and data/val.jsonl ({len(val)})")

    for label, actual, target in (("train", len(train), TRAIN_TARGET), ("val", len(val), VAL_TARGET)):
        delta = abs(actual - target) / target
        if delta > TOLERANCE:
            print(
                f"WARNING {label} count {actual} differs from target {target} "
                f"by {delta * 100:.1f} percent"
            )
    if len(table) != EXPECTED_DOMAINS:
        print(f"WARNING {len(table)} domains present, expected {EXPECTED_DOMAINS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
