"""Baixa tiles de 1°x1° do Copernicus DEM GLO-30 (30 m, acesso público na AWS, sem chave).
Também lê o SRTM (fev/2000) do mesmo bloco, usado nas comparações antes × depois.

Regiões escolhidas para cobrir relevos variados no Brasil.
Uso: python src/download_dem.py
"""
import gzip
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

BASE = "https://copernicus-dem-30m.s3.amazonaws.com"
SRTM = "https://s3.amazonaws.com/elevation-tiles-prod/skadi"  # SRTM 1" (fev/2000), público, sem chave

# (lat, lon) do canto sudoeste do tile -> descrição
TILES = {
    (-19, -57): "Pantanal (MS) - plano",
    (-18, -57): "Pantanal (MT/MS) - plano",
    (-23, -51): "Norte do Paraná - suave ondulado",
    (-22, -50): "Oeste paulista - suave ondulado",
    (-16, -48): "Planalto Central (DF/GO)",
    (-21, -44): "Campo das Vertentes (MG) - ondulado",
    (-20, -43): "Quadrilátero Ferrífero (MG)",
    (-21, -46): "Sul de Minas - ondulado",
    (-23, -46): "Serra da Mantiqueira (SP/MG)",
    (-23, -45): "Mantiqueira / Vale do Paraíba",
    (-23, -44): "Serra do Mar / Bocaina (RJ/SP)",
    (-24, -46): "Serra do Mar (SP)",
    (-23, -43): "Serra dos Órgãos (RJ)",
    (-29, -50): "Serra Geral / Aparados (RS/SC)",
    (-28, -50): "Serra Geral (SC)",
    (-21, -42): "Serra do Caparaó (MG/ES)",
}


def tile_name(lat: int, lon: int) -> str:
    ns = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00"
    ew = f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00"
    return f"Copernicus_DSM_COG_10_{ns}_{ew}_DEM"


def download(url: str, dest: Path):
    """Baixa para um arquivo temporário e só renomeia se terminar sem erro."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".parcial")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def srtm_on_grid(lat: int, lon: int, shape, transform, crs, cache_dir="data/srtm"):
    """SRTM do mesmo bloco de 1°, reamostrado (bilinear) para a grade do Copernicus. Vazios viram NaN."""
    name = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
    path = Path(cache_dir) / f"{name}.hgt.gz"
    if not path.exists():
        print(f"Baixando SRTM {name}...")
        download(f"{SRTM}/{name[:3]}/{name}.hgt.gz", path)
    raw = np.frombuffer(gzip.decompress(path.read_bytes()), ">i2")
    n = math.isqrt(raw.size)
    step = 1 / (n - 1)  # .hgt: centros de pixel sobre os graus inteiros (bordas repetidas)
    out = np.full(shape, np.nan, dtype="float32")
    reproject(raw.reshape(n, n).astype("float32"), out, src_crs=crs, dst_crs=crs,
              src_transform=from_origin(lon - step / 2, lat + 1 + step / 2, step, step), dst_transform=transform,
              src_nodata=-32768, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out


def main(out_dir="data/raw"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for (lat, lon), desc in TILES.items():
        name = tile_name(lat, lon)
        dest = out / f"{name}.tif"
        if dest.exists():
            print(f"[ok] {desc} (já baixado)")
            continue
        url = f"{BASE}/{name}/{name}.tif"
        print(f"[..] {desc}: {url}")
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:  # tile inexistente (oceano) ou erro de rede
            print(f"     falhou: {e}", file=sys.stderr)
            dest.unlink(missing_ok=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
