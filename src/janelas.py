"""Dataset para o modelo de janelas pequenas (usado no antes × depois do garimpo).

Corta os MDEs de data/raw em janelas de w×w pixels (padrão 16 ≈ 480 m), tanto no Copernicus (2011–15)
quanto no SRTM (2000) reamostrado para a mesma grade, para o modelo valer nas duas fontes. Cada janela vira a
imagem de 3 canais ampliada para 224×224 (terrain.window_rgb) e recebe o rótulo EMBRAPA da sua declividade média.

Uso: python src/janelas.py [w] [max_por_classe] [saida]
Depois: python src/train.py 50 yolo11n-cls.pt relevo_janela<w> data/dataset_janela<w>
"""
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from download_dem import srtm_on_grid
from terrain import CLASS_NAMES, classify_slope, hillshade, load_dem, slope_percent, window_rgb

SPLIT = {"train": 0.7, "val": 0.2, "test": 0.1}
MIN_PER_CLASS = 30
PER_TILE = 120  # janelas sorteadas por classe, tile e fonte (limita disco e dá variedade de regiões)


def main(w=16, max_per_class=2000, out_dir=None):
    w, max_per_class = int(w), int(max_per_class)
    out = Path(out_dir or f"data/dataset_janela{w}")
    rng = random.Random(42)
    staged = defaultdict(list)  # classe -> [(nome, imagem)]
    for tif in sorted(Path("data/raw").glob("*.tif")):
        ns, la, ew, lo = re.search(r"([NS])(\d+)_00_([EW])(\d+)_00", tif.stem).groups()
        lat, lon = int(la) * (-1 if ns == "S" else 1), int(lo) * (-1 if ew == "W" else 1)
        elev, dx, dy = load_dem(str(tif))
        with rasterio.open(tif) as src:
            transform, crs = src.transform, src.crs
        sources = {"cop": elev}
        try:
            sources["srtm"] = srtm_on_grid(lat, lon, elev.shape, transform, crs)
        except Exception as e:
            print(f"  SRTM falhou para {tif.name}: {e}")
        stem = tif.stem.replace("Copernicus_DSM_COG_10_", "").replace("_DEM", "")
        for src_name, e in sources.items():
            e = e.copy()
            e[e <= 0] = np.nan  # mar / sem dados
            slope, hs = slope_percent(e, dx, dy), hillshade(e, dx, dy)
            by_cls = defaultdict(list)
            for i in range(0, e.shape[0] - w + 1, w):
                for j in range(0, e.shape[1] - w + 1, w):
                    if np.isnan(e[i:i + w, j:j + w]).mean() <= 0.05:
                        by_cls[classify_slope(float(np.nanmean(slope[i:i + w, j:j + w])))].append((i, j))
            for cls, cells in by_cls.items():
                for i, j in rng.sample(cells, min(PER_TILE, len(cells))):
                    win = np.s_[i:i + w, j:j + w]
                    staged[cls].append((f"{stem}_{src_name}_{i}_{j}.png", window_rgb(e[win], slope[win], hs[win])))
        print(f"{tif.name}: {', '.join(sources)}")

    if out.exists():
        shutil.rmtree(out)
    train_target = int(max_per_class * SPLIT["train"])
    for cls in CLASS_NAMES:
        items = staged.get(cls, [])
        if len(items) < MIN_PER_CLASS:
            print(f"{cls:16s} {len(items):5d}  (ignorada: poucos exemplos)")
            continue
        rng.shuffle(items)
        items = items[:max_per_class]
        n_tr, n_va = int(len(items) * SPLIT["train"]), int(len(items) * SPLIT["val"])
        parts = {"train": items[:n_tr], "val": items[n_tr:n_tr + n_va], "test": items[n_tr + n_va:]}
        for split, its in parts.items():
            d = out / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for name, img in its:
                Image.fromarray(img).save(d / name)
            if split == "train":  # oversampling das classes menores (os flips do treino variam as cópias)
                for k in range(train_target - len(its)):
                    shutil.copy2(d / its[k % len(its)][0], d / f"dup{k}_{its[k % len(its)][0]}")
        print(f"{cls:16s} {len(items):5d}  train={max(len(parts['train']), train_target)} "
              f"val={len(parts['val'])} test={len(parts['test'])}")
    print(f"Dataset em {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
