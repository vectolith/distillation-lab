import json, glob, hashlib, re, sys, collections

SYS = "You are a direct, competent assistant. Answer the question that was asked. Lead with the answer, then the reasoning that matters, then the one caveat that changes the decision. No filler, no restating the question, no lists unless the content is genuinely a list."

def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

def main(src, shard):
    recs = json.load(open(src))
    out = "data/corpus/corpus-%s.jsonl" % shard
    seen = {}
    for p in glob.glob("data/corpus/*.jsonl"):
        if p == out:
            continue
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            seen[norm(d["prompt"])] = (p, d["seed_id"])
    problems = []
    lines = []
    local = set()
    for i, r in enumerate(recs, 1):
        key = norm(r["prompt"])
        if key in seen:
            problems.append("DUP of %s (%s)" % (seen[key][1], seen[key][0]))
        if key in local:
            problems.append("DUP within shard")
        local.add(key)
        floor = {"summarization": 20, "instruction_following": 8}.get(r["domain"], 40)
        if len(r["response"].split()) < floor:
            problems.append("short response %d" % i)
        if "—" in r["response"] or "**" in r["response"]:
            problems.append("style hit %d" % i)
        rec = collections.OrderedDict()
        rec["seed_id"] = "%s-olly-%s-%03d" % (r["domain"], shard, i)
        rec["domain"] = r["domain"]
        rec["prompt"] = r["prompt"]
        rec["system"] = SYS
        rec["response"] = r["response"].strip()
        rec["teacher"] = "olly"
        rec["source"] = "handwritten"
        rec["response_sha256"] = hashlib.sha256(rec["response"].encode()).hexdigest()
        lines.append(json.dumps(rec, ensure_ascii=False))
    if problems:
        print("PROBLEMS:", problems)
        sys.exit(1)
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out, len(lines))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
