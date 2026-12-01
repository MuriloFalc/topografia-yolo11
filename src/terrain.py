"""Funções comuns: leitura de MDE, declividade, hillshade e classes de relevo (EMBRAPA)."""
from __future__ import annotations

import math

import numpy as np
import rasterio
from PIL import Image

# Classificação de relevo da EMBRAPA (declividade em %): (nome, limite_inferior, limite_superior)
CLASSES = [
    ("plano", 0, 3),
    ("suave_ondulado", 3, 8),
    ("ondulado", 8, 20),
    ("forte_ondulado", 20, 45),
    ("montanhoso", 45, 75),
    ("escarpado", 75, math.inf),
]
CLASS_NAMES = [c[0] for c in CLASSES]

PATCH = 224  # tamanho do recorte em pixels (≈ 6,7 km com MDE de 30 m)


def classify_slope(mean_slope_pct: float) -> str:
    for name, lo, hi in CLASSES:
        if lo <= mean_slope_pct < hi:
            return name
    return CLASSES[-1][0]


def load_dem(path: str):
    """Lê um GeoTIFF de elevação. Retorna (elev [m] com NaN em nodata, dx [m], dy [m])."""
    with rasterio.open(path) as src:
        elev = src.read(1).astype("float32")
        if src.nodata is not None:
            elev[elev == src.nodata] = np.nan
        t = src.transform
        if src.crs is not None and src.crs.is_geographic:
            # graus -> metros, usando a latitude central do raster
            lat = (src.bounds.top + src.bounds.bottom) / 2
            dy = abs(t.e) * 111_320
            dx = abs(t.a) * 111_320 * math.cos(math.radians(lat))
        else:
            dx, dy = abs(t.a), abs(t.e)
    return elev, dx, dy


def slope_percent(elev: np.ndarray, dx: float, dy: float) -> np.ndarray:
    gy, gx = np.gradient(elev, dy, dx)
    return np.hypot(gx, gy) * 100.0


def hillshade(elev: np.ndarray, dx: float, dy: float, azimuth=315.0, altitude=45.0) -> np.ndarray:
    """Sombreamento do relevo em [0, 1]."""
    gy, gx = np.gradient(elev, dy, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = math.radians(360 - azimuth + 90), math.radians(altitude)
    hs = math.sin(alt) * np.cos(slope) + math.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


def to_rgb(elev: np.ndarray, slope: np.ndarray, hs: np.ndarray) -> np.ndarray:
    """Imagem de 3 canais para o YOLO: R=hillshade, G=declividade (0–100%), B=altitude relativa."""
    e = np.nan_to_num(elev, nan=np.nanmin(elev) if np.isfinite(elev).any() else 0)
    rng = float(e.max() - e.min()) or 1.0
    r = np.nan_to_num(hs, nan=0) * 255
    g = np.clip(np.nan_to_num(slope, nan=0), 0, 100) * 2.55
    b = (e - e.min()) / rng * 255
    return np.dstack([r, g, b]).astype("uint8")


def window_rgb(elev: np.ndarray, slope: np.ndarray, hs: np.ndarray) -> np.ndarray:
    """to_rgb de uma janela pequena, ampliada (bilinear) para PATCH×PATCH – entrada do modelo de janelas."""
    return np.asarray(Image.fromarray(to_rgb(elev, slope, hs)).resize((PATCH, PATCH), Image.BILINEAR))


def iter_patches(arr_shape, size=PATCH):
    """Gera (linha, coluna) dos recortes sem sobreposição."""
    h, w = arr_shape[:2]
    for i in range(0, h - size + 1, size):
        for j in range(0, w - size + 1, size):
            yield i, j
