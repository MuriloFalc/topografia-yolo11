"""Triagem de impacto do garimpo/mineração na Amazônia a partir dos alertas DETER (INPE).

Uso (informe ao menos um filtro):
  python src/garimpo.py --municipio Itaituba
  python src/garimpo.py --uf PA --max-tiles 6
  python src/garimpo.py --bbox -58 -8 -55 -5          # oeste sul leste norte
Opções: --terras-indigenas arquivo.geojson  --atualizar  --saida laudo.html
Antes × depois: --janela 16  --min-minerado 0.2  --pesos best.pt  --sem-yolo
  (requer o modelo de janelas: python src/janelas.py 16 && python src/train.py 50 yolo11n-cls.pt relevo_janela16 data/dataset_janela16)

As áreas vêm dos alertas do INPE. O relevo "antes" vem do SRTM (fev/2000) e o "depois" do Copernicus
GLO-30 (2011–2015). O YOLO classifica, nas duas datas, janelas pequenas sobre as áreas mineradas e
janelas de controle sem mineração, para separar o efeito do garimpo da diferença entre os sensores.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import urllib.parse
from collections import defaultdict
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from jinja2 import Template
from matplotlib.collections import PolyCollection
from rasterio.features import rasterize

from download_dem import BASE, download, srtm_on_grid, tile_name
from terrain import CLASS_NAMES, CLASSES, PATCH, classify_slope, hillshade, load_dem, slope_percent, window_rgb

WFS = "https://terrabrasilis.dpi.inpe.br/geoserver/deter-amz/wfs"
DATA = Path("data/garimpo")
WEIGHTS = "runs/classify/relevo_janela{w}/weights/best.pt"  # treinado por src/janelas.py


def load_alerts(refresh: bool):
    cache = DATA / "deter_mineracao.geojson"
    if refresh or not cache.exists():
        print("Baixando alertas de mineração do DETER/INPE...")
        query = dict(service="WFS", version="2.0.0", request="GetFeature", typeNames="deter-amz:deter_amz",
                     outputFormat="application/json", srsName="EPSG:4326", CQL_FILTER="classname='MINERACAO'")
        download(f"{WFS}?{urllib.parse.urlencode(query)}", cache)
    data = json.loads(cache.read_text(encoding="utf-8"))
    total = data.get("totalFeatures")
    if isinstance(total, int) and total > len(data["features"]):
        raise SystemExit(f"Download incompleto: {len(data['features'])} de {total} alertas.")
    return data["features"], date.fromtimestamp(cache.stat().st_mtime)


def rings(geom):
    """Anéis externos de um Polygon/MultiPolygon."""
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    return [np.array(p[0])[:, :2] for p in polys]


def bounds(geom):
    pts = np.vstack(rings(geom))
    return (*pts.min(0), *pts.max(0))  # oeste, sul, leste, norte


def overlaps(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Soma de a numa vizinhança (2r+1)×(2r+1) de cada célula."""
    c = np.pad(a, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    k = 2 * r + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def classify_windows(model, epochs, mined, dx, dy, w, min_frac, rng):
    """Classifica com o YOLO, antes e depois, as janelas w×w com mineração e o mesmo número de janelas
    de controle: sem nenhum pixel minerado, a até ~5 km de uma área minerada (relevo parecido).

    Cada janela vira a mesma imagem de 3 canais, ampliada para 224×224, usada no treino de src/janelas.py."""
    h, wd = (mined.shape[0] // w) * w, (mined.shape[1] // w) * w
    grid = lambda a: a[:h, :wd].reshape(h // w, w, wd // w, w).mean((1, 3))
    frac = grid(mined.astype("float32"))
    ok = np.maximum(*(grid(np.isnan(e).astype("float32")) for e, _, _ in epochs)) <= 0.05
    sel = np.argwhere(ok & (frac >= min_frac))
    near = box_sum((frac > 0).astype("int32"), max(1, round(5000 / (w * dx))))
    cand = np.argwhere(ok & (frac == 0) & (near > 0))
    ctrl = cand[rng.choice(len(cand), min(len(sel), len(cand)), replace=False)]

    dh = epochs[1][0] - epochs[0][0]
    recs, imgs = [], []
    for kind, cells in (("minerada", sel), ("controle", ctrl)):
        for gi, gj in cells:
            i, j = gi * w, gj * w
            win = np.s_[i:i + w, j:j + w]
            m = mined[win]
            recs.append(dict(tipo=kind, i=int(i), j=int(j), frac=float(frac[gi, gj]),
                             km2=float(m.sum() * dx * dy / 1e6),
                             decl=[float(np.nanmean(s[win])) for _, s, _ in epochs],
                             dh_in=float(np.nanmean(dh[win][m])) if m.any() else math.nan,
                             dh_out=float(np.nanmean(dh[win][~m])) if (~m).any() else math.nan))
            for e, s, hs in epochs:
                imgs.append(window_rgb(e[win], s[win], hs[win])[..., ::-1])  # o Ultralytics espera BGR
    preds = []
    for k in range(0, len(imgs), 64):
        for r in model.predict(imgs[k:k + 64], imgsz=PATCH, verbose=False):
            p = r.probs.data.cpu().numpy()
            preds.append((model.names[int(p.argmax())], float(p.max())))
    for n, r in enumerate(recs):
        (ca, pa), (cd, pd) = preds[2 * n], preds[2 * n + 1]
        r.update(yolo=[ca, cd], conf=[pa, pd], mde=[classify_slope(v) for v in r["decl"]])
    return recs


def crop_example(r, epochs, mined, w):
    """Recorte de contexto (4 janelas de lado) para a figura de exemplos."""
    c = 4 * w
    i0 = max(0, min(r["i"] - (c - w) // 2, mined.shape[0] - c))
    j0 = max(0, min(r["j"] - (c - w) // 2, mined.shape[1] - c))
    sl = np.s_[i0:i0 + c, j0:j0 + c]
    return dict(rec=r, hs=[hs[sl].copy() for _, _, hs in epochs], mined=mined[sl].copy(),
                box=(r["i"] - i0, r["j"] - j0), w=w)


def terrain_analysis(features, max_tiles, indigenous, model=None, w=16, min_frac=0.2):
    """Rasteriza os alertas sobre o MDE, tile a tile. Pixels sobrepostos contam uma vez só.

    Com model, compara também o relevo antes (SRTM 2000) e depois (Copernicus) com o YOLO."""
    boxes = [bounds(f["geometry"]) for f in features]
    weight = defaultdict(float)  # (lat, lon) do canto sudoeste -> área de alertas
    for f, b in zip(features, boxes):
        weight[(math.floor((b[1] + b[3]) / 2), math.floor((b[0] + b[2]) / 2))] += f["properties"]["areamunkm"] or 0
    chosen = sorted(weight, key=weight.get, reverse=True)[:max_tiles]
    coverage = sum(weight[t] for t in chosen) / (sum(weight.values()) or 1) * 100

    class_km2 = np.zeros(len(CLASSES))
    class_km2_antes = np.zeros(len(CLASSES))
    total_km2, total_km2_antes, done, failed = 0.0, 0.0, 0, []
    ti_km2 = defaultdict(float)
    windows, examples, srtm_failed = [], [], []
    rng = np.random.default_rng(42)
    # exemplos: janelas mineradas onde o YOLO mudou de classe primeiro, depois as de maior fração minerada
    example_key = lambda x: (x["rec"]["yolo"][0] != x["rec"]["yolo"][1], x["rec"]["frac"])
    for lat, lon in chosen:
        name = tile_name(lat, lon)
        path = DATA / "dem" / f"{name}.tif"
        try:
            if not path.exists():
                print(f"Baixando relevo {name}...")
                download(f"{BASE}/{name}/{name}.tif", path)
            elev, dx, dy = load_dem(str(path))
        except Exception as e:
            print(f"  falhou: {e}")
            failed.append(name)
            continue
        with rasterio.open(path) as src:
            transform, tile_box, crs = src.transform, tuple(src.bounds), src.crs
        shapes = [f["geometry"] for f, b in zip(features, boxes) if overlaps(b, tile_box)]
        mined = rasterize(shapes, out_shape=elev.shape, transform=transform, dtype="uint8").astype(bool)
        px_km2 = dx * dy / 1e6
        slope = slope_percent(elev, dx, dy)[mined]
        slope = slope[np.isfinite(slope)]
        class_km2 += [((slope >= lo) & (slope < hi)).sum() * px_km2 for _, lo, hi in CLASSES]
        total_km2 += slope.size * px_km2
        if model is not None and mined.any():
            try:
                before = srtm_on_grid(lat, lon, elev.shape, transform, crs, DATA / "srtm")
            except Exception as e:
                print(f"  SRTM falhou: {e}")
                srtm_failed.append(name)
            else:
                epochs = [(e, slope_percent(e, dx, dy), hillshade(e, dx, dy)) for e in (before, elev)]
                s_a = epochs[0][1][mined]
                s_a = s_a[np.isfinite(s_a)]
                class_km2_antes += [((s_a >= lo) & (s_a < hi)).sum() * px_km2 for _, lo, hi in CLASSES]
                total_km2_antes += s_a.size * px_km2
                recs = classify_windows(model, epochs, mined, dx, dy, w, min_frac, rng)
                for r in recs:
                    r["tile"] = name
                windows += recs
                best = sorted((r for r in recs if r["tipo"] == "minerada"), key=lambda r: example_key({"rec": r}),
                              reverse=True)[:4]
                examples = sorted(examples + [crop_example(r, epochs, mined, w) for r in best],
                                  key=example_key, reverse=True)[:4]
                del epochs, before
        for nome, geom in indigenous:
            if overlaps(bounds(geom), tile_box):
                inside = rasterize([geom], out_shape=elev.shape, transform=transform, dtype="uint8")
                ti_km2[nome] += (mined & inside.astype(bool)).sum() * px_km2
        done += 1
    return dict(class_km2=class_km2, total_km2=total_km2, tiles=done, tiles_needed=len(weight),
                coverage=coverage, failed=failed, ti={k: float(v) for k, v in ti_km2.items() if v > 0},
                class_km2_antes=class_km2_antes, total_km2_antes=total_km2_antes, windows=windows,
                examples=examples, srtm_failed=srtm_failed)


def before_after_summary(rel, w, dx_m=30.0):
    """Agrega as janelas: distribuição e transições do YOLO, controle, concordância com a declividade."""
    win = rel["windows"]
    mine = [r for r in win if r["tipo"] == "minerada"]
    ctrl = [r for r in win if r["tipo"] == "controle"]
    if not mine:
        return None
    order = {c: k for k, c in enumerate(CLASS_NAMES)}  # do mais plano ao mais íngreme
    pct = lambda xs, f: sum(map(f, xs)) / len(xs) * 100 if xs else math.nan
    mean = lambda xs: float(np.nanmean(xs)) if len(xs) and np.isfinite(xs).any() else math.nan

    def stats(rs):
        return dict(
            n=len(rs),
            yolo_mudou=pct(rs, lambda r: r["yolo"][0] != r["yolo"][1]),
            mde_mudou=pct(rs, lambda r: r["mde"][0] != r["mde"][1]),
            mais_ingreme=pct(rs, lambda r: order[r["yolo"][1]] > order[r["yolo"][0]]),
            mais_suave=pct(rs, lambda r: order[r["yolo"][1]] < order[r["yolo"][0]]),
            decl=[mean([r["decl"][k] for r in rs]) for k in (0, 1)],
            conf=[mean([r["conf"][k] for r in rs]) for k in (0, 1)],
            concorda=[pct(rs, lambda r, k=k: r["yolo"][k] == r["mde"][k]) for k in (0, 1)])

    km2 = sum(r["km2"] for r in mine)
    dist = []
    for c in CLASS_NAMES:
        a = sum(r["km2"] for r in mine if r["yolo"][0] == c)
        d = sum(r["km2"] for r in mine if r["yolo"][1] == c)
        if a or d:
            dist.append((c, a, a / km2 * 100, d, d / km2 * 100))
    used = [c for c, *_ in dist]
    trans = [(a, [sum(r["km2"] for r in mine if r["yolo"] == [a, d]) for d in used]) for a in used]
    return dict(mine=stats(mine), ctrl=stats(ctrl), km2=km2, dist=dist, used=used, trans=trans,
                cobertura=km2 / (rel["total_km2"] or 1) * 100, janela_m=w * dx_m,
                dh_in=mean([r["dh_in"] for r in mine]), dh_out=mean([r["dh_out"] for r in mine]),
                dh_ctrl=mean([r["dh_out"] for r in ctrl]))


def examples_figure(examples):
    fig, axes = plt.subplots(len(examples), 2, figsize=(7, 3.4 * len(examples)), squeeze=False)
    for row, ex in zip(axes, examples):
        r = ex["rec"]
        w = ex["w"]
        for k, (ax, titulo) in enumerate(zip(row, ("antes – SRTM 2000", "depois – Copernicus 2011–15"))):
            ax.imshow(ex["hs"][k], cmap="gray", vmin=0, vmax=1)
            ax.contour(ex["mined"], levels=[0.5], colors="#ff7b00", linewidths=0.8)
            bi, bj = ex["box"]
            ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), w, w, fill=False, ec="#00c8ff", lw=1.5))
            ax.set_title(f"{titulo}\nYOLO: {r['yolo'][k].replace('_', ' ')} ({r['conf'][k]:.0%}) · "
                         f"decl. {r['decl'][k]:.1f}%", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    return fig_to_b64(fig)


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def map_figure(features):
    polys, years = [], []
    for f in features:
        for r in rings(f["geometry"]):
            polys.append(r)
            years.append(int(f["properties"]["view_date"][:4]))
    fig, ax = plt.subplots(figsize=(9, 8))
    # contorno da mesma cor deixa visíveis as manchas pequenas na escala do mapa
    coll = PolyCollection(polys, array=np.array(years), cmap="plasma", linewidths=1.2, edgecolors="face")
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect(1 / math.cos(math.radians(float(np.mean(ax.get_ylim())))))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    fig.colorbar(coll, ax=ax, label="ano do alerta", fraction=0.04, format="%d")
    return fig_to_b64(fig)


def year_figure(by_year):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(list(by_year), [v[1] for v in by_year.values()], color="#9a4315")
    ax.set_ylabel("km² em alertas")
    return fig_to_b64(fig)


TEMPLATE = Template("""<!doctype html><html lang="pt-br"><head><meta charset="utf-8">
<title>Garimpo – {{ recorte }}</title><style>
body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.5}
table{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}td,th{border:1px solid #ddd;padding:.4rem .6rem;text-align:left}
th{background:#f4f4f4}img{width:100%}.warn{background:#fff6e5;border-left:6px solid #f0a020;padding:.6rem 1rem}
</style></head><body>
<h1>Triagem de áreas de mineração (garimpo) – {{ recorte }}</h1>
<p>Alertas DETER/INPE, classe MINERACAO, de {{ inicio }} a {{ fim }}. Dados baixados em {{ baixado }}.</p>
<h2>Resumo</h2>
<table><tr><th>Alertas</th><td>{{ n }}</td></tr>
<tr><th>Soma das áreas dos alertas</th><td>{{ '%.1f'|format(area) }} km²</td></tr>
<tr><th>Soma dos trechos em unidades de conservação</th><td>{{ '%.1f'|format(area_uc) }} km²</td></tr></table>
<h2>Onde</h2><img src="data:image/png;base64,{{ mapa }}" alt="Mapa dos alertas por ano">
<h2>Por ano</h2><img src="data:image/png;base64,{{ grafico }}" alt="Área de alertas por ano">
<table><tr><th>Ano</th><th>Alertas</th><th>km²</th></tr>
{% for y, v in anos.items() %}<tr><td>{{ y }}{% if y == fim[-4:] %} (parcial){% endif %}</td><td>{{ v[0] }}</td><td>{{ '%.1f'|format(v[1]) }}</td></tr>{% endfor %}</table>
<h2>Municípios mais afetados</h2>
<table><tr><th>Município</th><th>km²</th></tr>{% for k, v in municipios %}<tr><td>{{ k }}</td><td>{{ '%.1f'|format(v) }}</td></tr>{% endfor %}</table>
<h2>Unidades de conservação atingidas</h2>
{% if ucs %}<table><tr><th>Unidade</th><th>km²</th></tr>{% for k, v in ucs %}<tr><td>{{ k }}</td><td>{{ '%.2f'|format(v) }}</td></tr>{% endfor %}</table>
{% else %}<p>Nenhuma registrada nos alertas deste recorte.</p>{% endif %}
<h2>Terras indígenas</h2>
{% if not tem_ti %}<p><b>Não analisado</b>: nenhum arquivo de limites foi informado.</p>
{% elif rel.ti %}<table><tr><th>Terra indígena</th><th>km² com alerta</th></tr>{% for k, v in rel.ti.items() %}<tr><td>{{ k }}</td><td>{{ '%.2f'|format(v) }}</td></tr>{% endfor %}</table>
{% else %}<p>Nenhuma sobreposição nos blocos de relevo analisados.</p>{% endif %}
<h2>Relevo das áreas atingidas</h2>
<p>{{ rel.tiles }} de {{ rel.tiles_needed }} blocos de 1° analisados, com cerca de {{ '%.0f'|format(rel.coverage) }}% da área dos alertas
escolhida para análise{% if rel.failed %} (falharam: {{ rel.failed|join(', ') }}){% endif %}.
Área mapeada sem contar sobreposições: <b>{{ '%.1f'|format(rel.total_km2) }} km²</b>.</p>
<p>Classe de cada pixel minerado pela declividade calculada do MDE (sem IA).</p>
<table><tr><th>Classe (EMBRAPA)</th>{% if ba %}<th>antes – SRTM 2000</th>{% endif %}<th>{% if ba %}depois – Copernicus 2011–15{% else %}km²{% endif %}</th>{% if not ba %}<th>%</th>{% endif %}</tr>
{% for nome, km2, pct, pct_a in classes %}<tr><td>{{ nome|replace('_',' ') }}</td>{% if ba %}<td>{{ '%.1f'|format(pct_a) }}%</td><td>{{ '%.1f'|format(pct) }}%</td>
{% else %}<td>{{ '%.2f'|format(km2) }}</td><td>{{ '%.1f'|format(pct) }}%</td>{% endif %}</tr>{% endfor %}</table>
{% if ba %}
<h2>Relevo antes × depois da mineração (YOLO)</h2>
<div class="warn"><b>Datas:</b> o "antes" é o SRTM (fevereiro de 2000) e o "depois" é o Copernicus GLO-30
(imagens de 2011 a 2015). Os alertas são de {{ inicio }} a {{ fim }}, ou seja, <b>posteriores aos dois MDEs</b>.
A comparação mede a mudança de 2000 até cerca de 2013 nos locais onde há alertas hoje: capta garimpo antigo
(comum na região), não a mineração registrada nesses alertas.</div>
<p>O modelo classifica janelas de ≈{{ '%.0f'|format(ba.janela_m) }} m com pelo menos {{ '%.0f'|format(min_frac*100) }}% de área minerada
({{ ba.mine.n }} janelas, {{ '%.1f'|format(ba.km2) }} km², {{ '%.0f'|format(ba.cobertura) }}% da área minerada mapeada),
nas duas datas. Para comparar, classifica também {{ ba.ctrl.n }} janelas de controle sem mineração, a até ~5 km das áreas mineradas.</p>
<h3>Classe prevista pelo YOLO (área minerada dentro das janelas)</h3>
<table><tr><th>Classe</th><th>antes (km²)</th><th>antes (%)</th><th>depois (km²)</th><th>depois (%)</th></tr>
{% for c, a, pa, d, pd in ba.dist %}<tr><td>{{ c|replace('_',' ') }}</td><td>{{ '%.2f'|format(a) }}</td><td>{{ '%.1f'|format(pa) }}%</td><td>{{ '%.2f'|format(d) }}</td><td>{{ '%.1f'|format(pd) }}%</td></tr>{% endfor %}</table>
<h3>Transições antes → depois (km² minerados)</h3>
<table><tr><th>antes \\ depois</th>{% for c in ba.used %}<th>{{ c|replace('_',' ') }}</th>{% endfor %}</tr>
{% for a, row in ba.trans %}<tr><th>{{ a|replace('_',' ') }}</th>{% for v in row %}<td>{{ '%.2f'|format(v) if v else '–' }}</td>{% endfor %}</tr>{% endfor %}</table>
<h3>Áreas mineradas × controle</h3>
<table><tr><th></th><th>Janelas mineradas</th><th>Controle (sem mineração)</th></tr>
<tr><th>Mudaram de classe (YOLO)</th><td>{{ '%.1f'|format(ba.mine.yolo_mudou) }}%</td><td>{{ '%.1f'|format(ba.ctrl.yolo_mudou) }}%</td></tr>
<tr><th>… ficaram mais íngremes</th><td>{{ '%.1f'|format(ba.mine.mais_ingreme) }}%</td><td>{{ '%.1f'|format(ba.ctrl.mais_ingreme) }}%</td></tr>
<tr><th>… ficaram mais suaves</th><td>{{ '%.1f'|format(ba.mine.mais_suave) }}%</td><td>{{ '%.1f'|format(ba.ctrl.mais_suave) }}%</td></tr>
<tr><th>Mudaram de classe (declividade calculada)</th><td>{{ '%.1f'|format(ba.mine.mde_mudou) }}%</td><td>{{ '%.1f'|format(ba.ctrl.mde_mudou) }}%</td></tr>
<tr><th>Declividade média antes → depois</th><td>{{ '%.1f'|format(ba.mine.decl[0]) }}% → {{ '%.1f'|format(ba.mine.decl[1]) }}%</td><td>{{ '%.1f'|format(ba.ctrl.decl[0]) }}% → {{ '%.1f'|format(ba.ctrl.decl[1]) }}%</td></tr>
<tr><th>Variação média de altitude (depois − antes)</th><td>{{ '%+.1f'|format(ba.dh_in) }} m nos pixels minerados<br>{{ '%+.1f'|format(ba.dh_out) }} m no restante da janela</td><td>{{ '%+.1f'|format(ba.dh_ctrl) }} m</td></tr>
<tr><th>YOLO concorda com a declividade (antes / depois)</th><td>{{ '%.0f'|format(ba.mine.concorda[0]) }}% / {{ '%.0f'|format(ba.mine.concorda[1]) }}%</td><td>{{ '%.0f'|format(ba.ctrl.concorda[0]) }}% / {{ '%.0f'|format(ba.ctrl.concorda[1]) }}%</td></tr>
<tr><th>Confiança média do YOLO (antes / depois)</th><td>{{ '%.0f'|format(ba.mine.conf[0]*100) }}% / {{ '%.0f'|format(ba.mine.conf[1]*100) }}%</td><td>{{ '%.0f'|format(ba.ctrl.conf[0]*100) }}% / {{ '%.0f'|format(ba.ctrl.conf[1]*100) }}%</td></tr></table>
<p>Como ler: o que muda também no controle vem da diferença entre os sensores (SRTM banda C × TanDEM-X banda X,
resoluções e ruídos diferentes), não do garimpo. O sinal atribuível à mineração é a <b>diferença entre as duas colunas</b>.</p>
{% if exemplos %}<h3>Exemplos</h3><img src="data:image/png;base64,{{ exemplos }}" alt="Relevo sombreado antes e depois em janelas mineradas">
<p><small>Relevo sombreado com o contorno dos alertas (laranja) e a janela classificada (azul).</small></p>{% endif %}
<div class="warn"><ul>
<li>Os dois MDEs medem a superfície (copa das árvores), não o solo: a retirada da floresta aparece como rebaixamento
e cria bordas íngremes que não são relevo.</li>
<li>As janelas são bem menores que os recortes de ~6,7 km usados no treino e são ampliadas para 224 px; a concordância
com a declividade calculada, acima, indica o quanto o modelo continua confiável nessa escala.</li>
<li>Com pixel de 30 m, cavas e pilhas de rejeito menores que algumas dezenas de metros não aparecem.</li>
</ul></div>
{% elif yolo_msg %}<h2>Relevo antes × depois da mineração (YOLO)</h2><p>{{ yolo_msg }}</p>{% endif %}
<h2>O que esta análise não mede</h2>
<div class="warn"><ul>
<li>Contaminação por mercúrio, qualidade da água, assoreamento, fauna, flora e efeitos sobre pessoas.</li>
<li>Legalidade: a classe MINERACAO não distingue atividade autorizada de garimpo ilegal.</li>
<li>Passivo anterior ao período dos alertas, nem áreas que o sensor não detectou (nuvens, manchas pequenas).</li>
<li>Mudança no relevo causada pelos alertas: não há MDE público posterior a 2016; o antes × depois acima cobre 2000 a ~2013.</li>
</ul>Triagem para orientar a investigação. Não substitui vistoria, perícia nem responsável técnico.</div>
</body></html>""")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uf")
    ap.add_argument("--municipio")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("OESTE", "SUL", "LESTE", "NORTE"))
    ap.add_argument("--max-tiles", type=int, default=8, help="blocos de relevo a baixar (~45 MB cada)")
    ap.add_argument("--terras-indigenas", help="GeoJSON em lat/lon com os limites")
    ap.add_argument("--atualizar", action="store_true", help="baixa os alertas novamente")
    ap.add_argument("--saida")
    ap.add_argument("--pesos", help="modelo YOLO de janelas (padrão: " + WEIGHTS + ")")
    ap.add_argument("--janela", type=int, default=16, help="lado da janela do antes × depois, em pixels de 30 m")
    ap.add_argument("--min-minerado", type=float, default=0.2, help="fração mínima minerada da janela")
    ap.add_argument("--sem-yolo", action="store_true", help="pula o antes × depois")
    args = ap.parse_args()
    if not (args.uf or args.municipio or args.bbox):
        ap.error("informe --uf, --municipio ou --bbox")

    features, downloaded = load_alerts(args.atualizar)
    if args.uf:
        features = [f for f in features if f["properties"]["uf"] == args.uf.upper()]
    if args.municipio:
        features = [f for f in features if f["properties"]["municipality"].casefold() == args.municipio.casefold()]
    if args.bbox:  # alertas cujo retângulo envolvente toca a área pedida
        features = [f for f in features if overlaps(bounds(f["geometry"]), args.bbox)]
    if not features:
        raise SystemExit("Nenhum alerta para esse filtro (confira a grafia e os acentos do município).")

    by_year = defaultdict(lambda: [0, 0.0])
    by_city, by_uc = defaultdict(float), defaultdict(float)
    for f in features:
        p = f["properties"]
        km2 = p["areamunkm"] or 0
        by_year[p["view_date"][:4]][0] += 1
        by_year[p["view_date"][:4]][1] += km2
        by_city[f"{p['municipality']} ({p['uf']})"] += km2
        if p["uc"]:
            by_uc[p["uc"]] += p["areauckm"] or 0
    by_year = dict(sorted(by_year.items()))

    indigenous = []
    if args.terras_indigenas:
        for f in json.loads(Path(args.terras_indigenas).read_text(encoding="utf-8"))["features"]:
            p = f["properties"]
            indigenous.append((p.get("terrai_nome") or p.get("terrai_nom") or p.get("nome") or "sem nome",
                               f["geometry"]))

    model, yolo_msg = None, None
    if not args.sem_yolo:
        pesos = args.pesos or WEIGHTS.format(w=args.janela)
        if Path(pesos).exists():
            from ultralytics import YOLO  # importa só quando usado (é lento)
            model = YOLO(pesos)
        else:
            yolo_msg = (f"Não executado: modelo {pesos} não encontrado "
                        f"(rode python src/janelas.py {args.janela} e treine, ver README).")
            print(yolo_msg)
    rel = terrain_analysis(features, args.max_tiles, indigenous, model, args.janela, args.min_minerado)
    classes = [(c[0], km2, km2 / (rel["total_km2"] or 1) * 100, ka / (rel["total_km2_antes"] or 1) * 100)
               for c, km2, ka in zip(CLASSES, rel["class_km2"], rel["class_km2_antes"])]
    ba = before_after_summary(rel, args.janela) if model else None
    if model and not ba:
        yolo_msg = "Nenhuma janela com área minerada suficiente (tente --min-minerado menor)."
    if rel["srtm_failed"]:
        yolo_msg = (yolo_msg or "") + f" SRTM indisponível para: {', '.join(rel['srtm_failed'])}."

    recorte = " · ".join(filter(None, [args.municipio, args.uf and args.uf.upper(),
                                       args.bbox and "área " + " ".join(map(str, args.bbox))]))
    slug = re.sub(r"[^\w-]+", "_", recorte)
    out = Path(args.saida or f"reports/garimpo_{slug}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    days = sorted(f["properties"]["view_date"] for f in features)
    br = lambda d: date.fromisoformat(d).strftime("%d/%m/%Y")
    area = sum(v[1] for v in by_year.values())
    out.write_text(TEMPLATE.render(
        recorte=recorte, inicio=br(days[0]), fim=br(days[-1]), baixado=downloaded.strftime("%d/%m/%Y"),
        n=len(features), area=area, area_uc=sum(by_uc.values()), anos=by_year,
        municipios=sorted(by_city.items(), key=lambda kv: -kv[1])[:10],
        ucs=sorted(by_uc.items(), key=lambda kv: -kv[1]), tem_ti=bool(indigenous), rel=rel, classes=classes,
        mapa=map_figure(features), grafico=year_figure(by_year), ba=ba, yolo_msg=yolo_msg,
        min_frac=args.min_minerado, exemplos=ba and rel["examples"] and examples_figure(rel["examples"])),
        encoding="utf-8")

    print(f"{len(features)} alertas, {area:.1f} km² ({br(days[0])} a {br(days[-1])}); "
          f"{sum(by_uc.values()):.1f} km² em unidades de conservação")
    print("Por ano:", {y: round(v[1], 1) for y, v in by_year.items()})
    print("UCs:", [(k, round(v, 2)) for k, v in sorted(by_uc.items(), key=lambda kv: -kv[1])[:5]])
    print(f"Relevo: {rel['tiles']}/{rel['tiles_needed']} blocos, {rel['coverage']:.0f}% da área, "
          f"{rel['total_km2']:.1f} km² sem sobreposição")
    print("Classes:", {n: f"{p:.1f}%" for n, _, p, _ in classes})
    if ba:
        print(f"Antes × depois (YOLO): {ba['mine']['n']} janelas mineradas, {ba['km2']:.1f} km²; "
              f"mudaram {ba['mine']['yolo_mudou']:.0f}% (controle {ba['ctrl']['yolo_mudou']:.0f}%); "
              f"concordância com a declividade {ba['mine']['concorda'][0]:.0f}%/{ba['mine']['concorda'][1]:.0f}%")
        print("  YOLO antes:", {c: f"{pa:.0f}%" for c, _, pa, _, _ in ba["dist"]})
        print("  YOLO depois:", {c: f"{pd:.0f}%" for c, _, _, _, pd in ba["dist"]})
        print(f"  Δaltitude: {ba['dh_in']:+.1f} m minerado, {ba['dh_out']:+.1f} m entorno, {ba['dh_ctrl']:+.1f} m controle")
    if indigenous:
        print("Terras indígenas:", rel["ti"])
    print(f"Laudo: {out.resolve()}")


if __name__ == "__main__":
    main()
