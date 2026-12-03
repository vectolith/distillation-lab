import zipfile, hashlib, pathlib, datetime, sys

root = pathlib.Path(__file__).resolve().parents[1]
stamp = datetime.date.today().isoformat()
name = "distillation-lab-bundle-%s.zip" % stamp
out = root / "out"
out.mkdir(exist_ok=True)
target = out / name

include = ["pipeline", "data/corpus", "tools", "colab"]
skip_suffix = {".pyc"}

with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
    for item in include:
        base = root / item
        for p in sorted(base.rglob("*")):
            if p.is_dir() or "__pycache__" in p.parts or p.suffix in skip_suffix:
                continue
            zf.write(p, pathlib.Path("distillation-lab") / p.relative_to(root))

h = hashlib.sha256(target.read_bytes()).hexdigest()
print(target)
print("size", round(target.stat().st_size / 1e6, 2), "MB")
print("sha256", h)
print("prefix", h[:16])
