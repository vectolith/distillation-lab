#!/usr/bin/env python3
"""Build deterministic train/validation chat JSONL files from the checked-in corpus."""
import json, random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "corpus"
OUT = ROOT / "work" / "corpus"
SEED = 42
EXPECTED = (1172, 130)

def load(path):
    rows=[]
    for line_no,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if line.strip():
            try: row=json.loads(line)
            except Exception as exc: raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            rows.append(row)
    return rows

def messages(row):
    if isinstance(row.get("messages"), list):
        result=row["messages"]
    elif "prompt" in row and "response" in row:
        result=[{"role":"user","content":row["prompt"]},{"role":"assistant","content":row["response"]}]
    else:
        raise ValueError("record must contain messages or prompt/response")
    if len(result)<2 or any(not isinstance(m.get("content"),(str,list)) for m in result):
        raise ValueError("invalid chat messages")
    return {"messages":result}

def main():
    shards=sorted(SOURCE.glob("corpus-*.jsonl"))
    if not shards: raise SystemExit(f"no corpus shards found in {SOURCE}")
    by_domain=defaultdict(list)
    for shard in shards:
        for row in load(shard):
            domain=row.get("domain")
            if not domain: raise ValueError(f"missing domain in {shard}")
            by_domain[domain].append(messages(row))
    if len(by_domain)!=24: raise SystemExit(f"expected 24 domains, found {len(by_domain)}")
    train=[]; val=[]; rng=random.Random(SEED)
    for domain in sorted(by_domain):
        rows=by_domain[domain][:]
        rng.shuffle(rows)
        n=max(1,round(len(rows)*0.1))
        val.extend(rows[:n]); train.extend(rows[n:])
    if (len(train),len(val))!=EXPECTED:
        raise SystemExit(f"expected {EXPECTED[0]} train / {EXPECTED[1]} val, got {len(train)} / {len(val)}")
    OUT.mkdir(parents=True,exist_ok=True)
    for name,rows in (("train",train),("val",val)):
        (OUT/f"{name}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    print(f"domains: {len(by_domain)}")
    for domain in sorted(by_domain): print(f"{domain}: {len(by_domain[domain])}")
    print(f"total: train={len(train)} val={len(val)}")

if __name__=="__main__": main()
