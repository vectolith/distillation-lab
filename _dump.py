import json
nb = json.load(open("colab/single_t4_train_8b.ipynb"))
for i in (3, 4, 13, 14, 15, 16, 17, 18):
    print("#### CELL", i)
    print("".join(nb["cells"][i]["source"]))
    print()
