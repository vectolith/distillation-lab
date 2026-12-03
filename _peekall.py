import json
nb = json.load(open("colab/single_t4_train_8b.ipynb"))
for i, c in enumerate(nb["cells"]):
    s = "".join(c["source"])
    head = s.splitlines()[0] if s.strip() else ""
    print("#### CELL", i, c["cell_type"], len(s), "|", head[:100])
