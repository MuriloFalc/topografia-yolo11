"""Analisa um MDE (GeoTIFF) com o YOLO treinado e gera um laudo HTML.

Uso: python src/analyze.py <arquivo.tif> [pesos.pt] [saida.html]

- Recorta o MDE em patches, classifica cada um com o YOLO e agrega (voto ponderado por confiança).
- Calcula métricas diretamente do MDE (altitude, declividade, % de área por classe) como validação cruzada.
- Gera mapas (hillshade, declividade, classe prevista por patch) e o laudo com interpretação.
"""
from __future__ import annotations

import base64
import io
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jinja2 import Template
from matplotlib.colors import BoundaryNorm, ListedColormap
from ultralytics import YOLO

from terrain import (CLASS_NAMES, CLASSES, PATCH, classify_slope, hillshade, iter_patches,
                     load_dem, slope_percent, to_rgb)

DEFAULT_WEIGHTS = "runs/classify/relevo/weights/best.pt"
COLORS = ["#2b83ba", "#80bfab", "#c7e8ad", "#fdc980", "#f07c4a", "#b2182b"]

INTERPRETACAO = {
    "plano": dict(
        mecanizacao="Plena, sem restrições.",
        erosao="Baixo. Atenção à drenagem: áreas planas podem acumular água e alagar.",
        uso="Agricultura intensiva, urbanização e obras lineares com baixo custo de terraplenagem.",
        obras="Terraplenagem mínima; avaliar lençol freático raso e risco de inundação."),
    "suave_ondulado": dict(
        mecanizacao="Plena, praticamente sem restrições.",
        erosao="Ligeiro. Práticas simples (plantio em nível, cobertura do solo) são suficientes.",
        uso="Agricultura mecanizada, pastagens e expansão urbana.",
        obras="Cortes e aterros pequenos; drenagem superficial convencional."),
    "ondulado": dict(
        mecanizacao="Possível, com restrições em parte das áreas.",
        erosao="Moderado. Recomenda-se terraceamento, curvas de nível e manejo conservacionista.",
        uso="Lavouras com conservação de solo, pastagem, fruticultura e silvicultura.",
        obras="Cortes e aterros relevantes; projeto de drenagem e contenção de taludes."),
    "forte_ondulado": dict(
        mecanizacao="Muito restrita; predomínio de operações manuais ou tração animal.",
        erosao="Forte. Uso agrícola anual não recomendado sem práticas intensivas.",
        uso="Pastagem plantada, silvicultura, culturas perenes e preservação.",
        obras="Alto custo de terraplenagem; estudos geotécnicos e estabilidade de encostas necessários."),
    "montanhoso": dict(
        mecanizacao="Inviável.",
        erosao="Muito forte; risco relevante de movimentos de massa (deslizamentos).",
        uso="Preservação, silvicultura com manejo restrito, ecoturismo.",
        obras="Desaconselhadas; exigem contenções e estudos geotécnicos detalhados."),
    "escarpado": dict(
        mecanizacao="Inviável.",
        erosao="Extremo; quedas de blocos e deslizamentos.",
        uso="Preservação permanente.",
        obras="Inviáveis na prática."),
}

TEMPLATE = Template("""<!doctype html><html lang="pt-br"><head><meta charset="utf-8">
<title>Laudo topográfico – {{ nome }}</title>
<style>
body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.5}
h1{margin-bottom:.2rem} .sub{color:#666;margin-top:0}
table{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem} td,th{border:1px solid #ddd;padding:.4rem .6rem;text-align:left}
th{background:#f4f4f4} .res{font-size:1.4rem;padding:1rem;border-radius:8px;background:#eef5fb;border-left:6px solid #2b83ba}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem} img{width:100%;border:1px solid #ddd}
.warn{background:#fff6e5;border-left:6px solid #f0a020;padding:.6rem 1rem} small{color:#777}
</style></head><body>
<h1>Laudo de análise topográfica</h1>
<p class="sub">{{ nome }} · gerado em {{ data }} · modelo: {{ modelo }}</p>

<div class="res">Classe de relevo predominante (YOLO): <b>{{ yolo_classe|replace('_',' ') }}</b>
({{ '%.0f'|format(yolo_conf*100) }}% de confiança média)<br>
<small>Pela declividade média calculada do MDE ({{ '%.1f'|format(m.decl_media) }}%): <b>{{ mde_classe|replace('_',' ') }}</b>
— {{ 'concorda com o modelo' if mde_classe == yolo_classe else 'diverge do modelo, ver distribuição abaixo' }}.</small></div>

<h2>Métricas do terreno</h2>
<table>
<tr><th>Altitude mínima</th><td>{{ '%.0f'|format(m.alt_min) }} m</td><th>Altitude máxima</th><td>{{ '%.0f'|format(m.alt_max) }} m</td></tr>
<tr><th>Altitude média</th><td>{{ '%.0f'|format(m.alt_media) }} m</td><th>Amplitude altimétrica</th><td>{{ '%.0f'|format(m.amplitude) }} m</td></tr>
<tr><th>Declividade média</th><td>{{ '%.1f'|format(m.decl_media) }}%</td><th>Declividade máxima</th><td>{{ '%.1f'|format(m.decl_max) }}%</td></tr>
<tr><th>Área analisada</th><td>{{ '%.1f'|format(m.area_km2) }} km²</td><th>Resolução</th><td>{{ '%.0f'|format(m.res_m) }} m</td></tr>
</table>

<h2>Distribuição das classes</h2>
<table><tr><th>Classe (EMBRAPA)</th><th>Faixa de declividade</th><th>% da área (pixel a pixel, MDE)</th><th>% dos recortes (YOLO)</th></tr>
{% for c in dist %}<tr><td>{{ c.nome|replace('_',' ') }}</td><td>{{ c.faixa }}</td><td>{{ '%.1f'|format(c.area) }}%</td><td>{{ '%.1f'|format(c.yolo) }}%</td></tr>{% endfor %}
</table>

<h2>Mapas</h2>
<div class="grid">
<figure><img src="data:image/png;base64,{{ img_hs }}"><figcaption>Relevo sombreado (hillshade)</figcaption></figure>
<figure><img src="data:image/png;base64,{{ img_slope }}"><figcaption>Declividade (%)</figcaption></figure>
<figure><img src="data:image/png;base64,{{ img_cls }}"><figcaption>Classe prevista pelo YOLO por recorte ({{ patch_km }} km)</figcaption></figure>
</div>

<h2>Interpretação – relevo {{ yolo_classe|replace('_',' ') }}</h2>
<table>
<tr><th>Mecanização agrícola</th><td>{{ interp.mecanizacao }}</td></tr>
<tr><th>Risco de erosão</th><td>{{ interp.erosao }}</td></tr>
<tr><th>Uso recomendado</th><td>{{ interp.uso }}</td></tr>
<tr><th>Obras e infraestrutura</th><td>{{ interp.obras }}</td></tr>
</table>

<h2>Restrições legais (indicativas)</h2>
<table>
<tr><th>Declividade ≥ 30% (Lei 6.766/79, art. 3º – parcelamento urbano só com exigências específicas)</th><td>{{ '%.1f'|format(m.pct_30) }}% da área</td></tr>
<tr><th>Declividade &gt; 100% / 45° (Lei 12.651/12, art. 4º, V – APP de encosta)</th><td>{{ '%.2f'|format(m.pct_100) }}% da área</td></tr>
</table>
<p class="warn">Laudo gerado automaticamente a partir de MDE de {{ '%.0f'|format(m.res_m) }} m e de um modelo de IA.
Serve como triagem e não substitui levantamento topográfico de campo nem parecer de profissional habilitado (ART).</p>
</body></html>""")


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def plot(arr, cmap, label=None, norm=None, ticks=None, ticklabels=None):
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(arr, cmap=cmap, norm=norm, interpolation="nearest")
    ax.axis("off")
    if label is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=ticks)
        cb.set_label(label)
        if ticklabels:
            cb.ax.set_yticklabels(ticklabels, fontsize=8)
    return fig_to_b64(fig)


def main(tif, weights=DEFAULT_WEIGHTS, out=None):
    tif = Path(tif)
    out = Path(out or f"reports/laudo_{tif.stem}.html")
    out.parent.mkdir(parents=True, exist_ok=True)

    elev, dx, dy = load_dem(str(tif))
    elev[elev <= 0] = np.nan
    slope = slope_percent(elev, dx, dy)
    hs = hillshade(elev, dx, dy)
    valid = np.isfinite(elev) & np.isfinite(slope)
    s = slope[valid]

    # --- YOLO por recorte ---
    model = YOLO(weights)
    names = model.names  # {idx: nome}
    patches, coords = [], []
    for i, j in iter_patches(elev.shape):
        e = elev[i:i + PATCH, j:j + PATCH]
        if np.isnan(e).mean() > 0.05:
            continue
        patches.append(to_rgb(e, slope[i:i + PATCH, j:j + PATCH], hs[i:i + PATCH, j:j + PATCH]))
        coords.append((i, j))
    if not patches:  # raster menor que um recorte: usa a imagem inteira
        patches, coords = [to_rgb(elev, slope, hs)], [(0, 0)]

    probs_sum = np.zeros(len(names))
    votes = Counter()
    cls_map = np.full((max(1, elev.shape[0] // PATCH), max(1, elev.shape[1] // PATCH)), np.nan)
    for k in range(0, len(patches), 64):
        # o Ultralytics espera BGR em arrays numpy; invertemos os canais para manter R/G/B do treino
        batch = [p[..., ::-1] for p in patches[k:k + 64]]
        for r, (i, j) in zip(model.predict(batch, imgsz=224, verbose=False), coords[k:k + 64]):
            p = r.probs.data.cpu().numpy()
            probs_sum += p
            top = names[int(p.argmax())]
            votes[top] += 1
            cls_map[i // PATCH, j // PATCH] = CLASS_NAMES.index(top)
    mean_probs = probs_sum / len(patches)
    yolo_idx = int(mean_probs.argmax())
    yolo_classe, yolo_conf = names[yolo_idx], float(mean_probs[yolo_idx])

    # --- métricas diretas do MDE ---
    m = dict(
        alt_min=float(np.nanmin(elev)), alt_max=float(np.nanmax(elev)), alt_media=float(np.nanmean(elev)),
        decl_media=float(s.mean()), decl_max=float(np.percentile(s, 99.9)),
        area_km2=valid.sum() * dx * dy / 1e6, res_m=(dx + dy) / 2,
        pct_30=float((s >= 30).mean() * 100), pct_100=float((s > 100).mean() * 100),
    )
    m["amplitude"] = m["alt_max"] - m["alt_min"]
    dist = []
    for name, lo, hi in CLASSES:
        faixa = f"{lo}–{hi}%" if np.isfinite(hi) else f"> {lo}%"
        dist.append(dict(nome=name, faixa=faixa, area=float(((s >= lo) & (s < hi)).mean() * 100),
                         yolo=votes[name] / len(patches) * 100))

    # --- mapas ---
    cmap_cls = ListedColormap(COLORS)
    norm_cls = BoundaryNorm(np.arange(-0.5, len(CLASS_NAMES)), len(CLASS_NAMES))
    html = TEMPLATE.render(
        nome=tif.name, data=date.today().strftime("%d/%m/%Y"), modelo=Path(weights).name,
        yolo_classe=yolo_classe, yolo_conf=yolo_conf, mde_classe=classify_slope(m["decl_media"]),
        m=m, dist=dist, interp=INTERPRETACAO[yolo_classe], patch_km=f"{PATCH * m['res_m'] / 1000:.1f}",
        img_hs=plot(hs, "gray"),
        img_slope=plot(np.clip(slope, 0, 100), "magma_r", "declividade (%)"),
        img_cls=plot(cls_map, cmap_cls, "classe", norm_cls, list(range(len(CLASS_NAMES))),
                     [c.replace("_", " ") for c in CLASS_NAMES]),
    )
    out.write_text(html, encoding="utf-8")

    print(f"Classe (YOLO): {yolo_classe} ({yolo_conf:.0%}) | pela declividade média "
          f"{m['decl_media']:.1f}%: {classify_slope(m['decl_media'])}")
    print(f"Laudo: {out.resolve()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:])
