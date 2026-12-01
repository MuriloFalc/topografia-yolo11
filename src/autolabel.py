"""Rotulagem automática: classe EMBRAPA a partir da declividade média de cada patch.
Monta data/dataset/{train,val,test}/<classe>/ no formato de classificação do YOLO.

Uso: python src/autolabel.py [data/tiles] [data/dataset] [max_por_classe]
"""
import csv
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from terrain import CLASS_NAMES, classify_slope

SPLIT = {"train": 0.7, "val": 0.2, "test": 0.1}
MIN_PER_CLASS = 30  # classes com menos exemplos que isso são ignoradas


def main(tiles_dir="data/tiles", out_dir="data/dataset", max_per_class=800):
    max_per_class = int(max_per_class)
    train_target = int(max_per_class * SPLIT["train"])  # classes menores são replicadas no treino
    tiles, out = Path(tiles_dir), Path(out_dir)
    by_class = defaultdict(list)
    with open(tiles / "index.csv") as f:
        for row in csv.DictReader(f):
            by_class[classify_slope(float(row["mean_slope"]))].append(row["file"])

    if out.exists():
        shutil.rmtree(out)
    random.seed(42)
    counts = Counter()
    for cls in CLASS_NAMES:
        files = by_class.get(cls, [])
        if len(files) < MIN_PER_CLASS:
            print(f"{cls:16s} {len(files):5d}  (ignorada: poucos exemplos)")
            continue
        random.shuffle(files)
        files = files[:max_per_class]  # limita para equilibrar as classes
        n_train = int(len(files) * SPLIT["train"])
        n_val = int(len(files) * SPLIT["val"])
        parts = {"train": files[:n_train], "val": files[n_train:n_train + n_val],
                 "test": files[n_train + n_val:]}
        for split, fs in parts.items():
            d = out / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for fn in fs:
                shutil.copy2(tiles / "img" / fn, d / fn)
            if split == "train" and fs:  # oversampling: cópias extras (os flips do treino variam cada uma)
                for k in range(train_target - len(fs)):
                    fn = fs[k % len(fs)]
                    shutil.copy2(tiles / "img" / fn, d / f"dup{k}_{fn}")
            counts[(split, cls)] = len(fs)
        print(f"{cls:16s} {len(files):5d}  train={max(len(parts['train']), train_target)} "
              f"val={len(parts['val'])} test={len(parts['test'])}")
    print(f"Dataset em {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
