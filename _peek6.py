import json
nb = json.load(open("colab/single_t4_train_8b.ipynb"))
for i, c in enumerate(nb["cells"]):
    s = "".join(c["source"])
    if i in (5, 6) or "bundle" in s.lower():
        print("#### CELL", i, c["cell_type"], len(s))
        print(s)
        print()
