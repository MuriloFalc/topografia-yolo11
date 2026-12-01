"""Recorta os MDEs em patches, gera a imagem RGB (hillshade/declividade/altitude)
e registra a declividade média de cada patch em data/tiles/index.csv.

Uso: python src/preprocess.py [data/raw] [data/tiles]
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from terrain import PATCH, hillshade, iter_patches, load_dem, slope_percent, to_rgb


def main(raw_dir="data/raw", out_dir="data/tiles"):
    out = Path(out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    for tif in sorted(Path(raw_dir).glob("*.tif")):
        elev, dx, dy = load_dem(str(tif))
        elev[elev <= 0] = np.nan  # mar / nodata
        slope = slope_percent(elev, dx, dy)
        hs = hillshade(elev, dx, dy)
        n = 0
        for i, j in iter_patches(elev.shape):
            e = elev[i:i + PATCH, j:j + PATCH]
            if np.isnan(e).mean() > 0.05:  # descarta patches com mar/sem dados
                continue
            s = slope[i:i + PATCH, j:j + PATCH]
            name = f"{tif.stem.replace('Copernicus_DSM_COG_10_', '').replace('_DEM', '')}_{i}_{j}.png"
            Image.fromarray(to_rgb(e, s, hs[i:i + PATCH, j:j + PATCH])).save(out / "img" / name)
            rows.append({"file": name, "source": tif.name,
                         "mean_slope": round(float(np.nanmean(s)), 3),
                         "relief_m": round(float(np.nanmax(e) - np.nanmin(e)), 1)})
            n += 1
        print(f"{tif.name}: {n} patches")
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source", "mean_slope", "relief_m"])
        w.writeheader()
        w.writerows(rows)
    print(f"Total: {len(rows)} patches -> {out / 'index.csv'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
