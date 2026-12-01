# Como o Topografia YOLO11 funciona – passo a passo

Este documento explica, etapa por etapa, o que acontece desde o download dos dados de
elevação até a geração do laudo HTML. Para instruções rápidas de instalação e uso, veja o
`README.md`.

---

## Visão geral

```
 Copernicus DEM (GeoTIFF, 30 m)
          │  1. download_dem.py
          ▼
     data/raw/*.tif
          │  2. preprocess.py  (usa terrain.py)
          ▼
 data/tiles/img/*.png + index.csv   ← recortes 224×224 + declividade média
          │  3. autolabel.py
          ▼
 data/dataset/{train,val,test}/<classe>/   ← rótulos automáticos (EMBRAPA)
          │  4. train.py
          ▼
 runs/classify/relevo/weights/best.pt      ← YOLO11 treinado
          │  5. analyze.py <novo_mde.tif>
          ▼
 reports/laudo_<nome>.html                 ← laudo final
```

A ideia central: **um MDE (Modelo Digital de Elevação) é transformado em imagens**, e uma
rede neural de classificação de imagens (YOLO11) aprende a dizer qual é a classe de relevo
de cada pedaço do terreno. Os rótulos de treino não são feitos à mão – eles são calculados
a partir da própria declividade.

---

## Passo 0 – Funções base (`src/terrain.py`)

Todos os scripts compartilham este módulo. Ele define:

| Item | O que faz |
|---|---|
| `CLASSES` | Tabela de relevo da EMBRAPA por declividade: plano (0–3%), suave ondulado (3–8%), ondulado (8–20%), forte ondulado (20–45%), montanhoso (45–75%), escarpado (>75%). |
| `PATCH = 224` | Tamanho de cada recorte em pixels. Com pixels de 30 m, um recorte cobre ≈ 6,7 × 6,7 km. 224 é também o tamanho de entrada padrão do YOLO-cls. |
| `load_dem()` | Lê o GeoTIFF com `rasterio`, troca *nodata* por `NaN` e calcula o tamanho do pixel em metros. Se o raster estiver em graus (lat/lon), converte usando 1° ≈ 111.320 m, corrigindo a longitude pelo cosseno da latitude. |
| `slope_percent()` | Declividade em %: calcula o gradiente da elevação nas direções x e y (`np.gradient`) e faz `√(gx² + gy²) × 100`. |
| `hillshade()` | Relevo sombreado: simula a iluminação do terreno por um sol a 315° de azimute e 45° de altitude. Resulta em valores 0–1. |
| `to_rgb()` | Monta a imagem que a IA vê (detalhes abaixo). |
| `iter_patches()` | Percorre o raster em blocos de 224×224 sem sobreposição. |
| `classify_slope()` | Dada uma declividade média, devolve a classe EMBRAPA. |

### Como o terreno vira imagem (`to_rgb`)

Cada recorte vira um PNG de 3 canais, em que cada canal carrega uma grandeza física:

- **R (vermelho) = hillshade** → textura/forma do relevo (0–255).
- **G (verde) = declividade** → 0 a 100% mapeado para 0–255 (acima de 100% satura).
- **B (azul) = altitude relativa** → normalizada entre o mínimo e o máximo *do próprio recorte*.

Por isso as cores das imagens não são "naturais" e **não podem sofrer aumentos de cor** no
treino (isso mudaria o significado físico dos canais).

---

## Passo 1 – Download dos dados (`src/download_dem.py`)

```bash
python src/download_dem.py
```

1. Usa o **Copernicus DEM GLO-30**, hospedado publicamente na AWS
   (`copernicus-dem-30m.s3.amazonaws.com`) – não exige cadastro nem chave.
2. Baixa 16 tiles de 1° × 1° escolhidos para cobrir relevos diversos do Brasil: Pantanal
   (plano), oeste paulista e norte do PR (suave ondulado), Sul de Minas (ondulado), Serra do
   Mar, Mantiqueira, Serra Geral, Caparaó etc. (forte ondulado/montanhoso).
3. Cada tile tem cerca de 3600 × 3600 pixels e é salvo em `data/raw/`.
4. Tiles já baixados são pulados; falhas (rede ou tile só de oceano) são avisadas e o
   arquivo parcial é apagado.

> Observação: o tile `S21_W047` foi movido para `data/holdout/` para servir de teste
> "nunca visto" pelo modelo.

---

## Passo 2 – Pré-processamento (`src/preprocess.py`)

```bash
python src/preprocess.py
```

Para cada `.tif` em `data/raw/`:

1. Carrega a elevação e marca como `NaN` valores ≤ 0 (mar / sem dados).
2. Calcula a declividade e o hillshade do tile **inteiro** (assim as bordas dos recortes
   não ficam com gradiente errado).
3. Corta em recortes de 224×224.
4. **Descarta** recortes com mais de 5% de pixels sem dados (litoral, falhas).
5. Salva cada recorte como PNG RGB em `data/tiles/img/`, com nome
   `<tile>_<linha>_<coluna>.png` (ex.: `S16_00_W048_00_0_224.png`).
6. Registra em `data/tiles/index.csv`: nome do arquivo, tile de origem, **declividade média**
   do recorte e amplitude altimétrica (m).

Resultado atual: ~3.900 recortes.

---

## Passo 3 – Rotulagem automática (`src/autolabel.py`)

```bash
python src/autolabel.py
```

1. Lê o `index.csv` e aplica `classify_slope(mean_slope)` em cada recorte → a classe
   EMBRAPA vira o **rótulo**. Nenhuma anotação manual é necessária.
2. Classes com menos de **30** recortes são ignoradas (em geral, *escarpado* – com pixels de
   30 m e recortes de 6,7 km, é raro um recorte inteiro ter média > 75%).
3. Embaralha (semente fixa 42, reprodutível) e limita cada classe a **800** recortes para
   equilibrar o dataset.
4. Divide em **70% treino / 20% validação / 10% teste**.
5. **Oversampling no treino:** classes com poucos exemplos são replicadas (arquivos
   `dup*_...png`) até todas terem o mesmo número de imagens (560). Como o treino aplica
   espelhamentos aleatórios, as cópias não ficam idênticas na prática.
6. Grava tudo em `data/dataset/{train,val,test}/<classe>/` – o formato de pastas que o YOLO
   de classificação espera (o nome da pasta é o rótulo).

Distribuição atual:

| Classe | train | val | test |
|---|---|---|---|
| plano | 560 | 32 | 17 |
| suave ondulado | 560 | 160 | 80 |
| ondulado | 560 | 134 | 69 |
| forte ondulado | 560 | 160 | 80 |
| montanhoso | 560 | 26 | 13 |

---

## Passo 4 – Treinamento (`src/train.py`)

```bash
python src/train.py 50
```

1. Parte do modelo pré-treinado **`yolo11n-cls.pt`** (versão *nano* de classificação, treinada
   no ImageNet) – é *fine-tuning*, não treino do zero.
2. Configuração principal:
   - `imgsz=224`, `batch=64`, `epochs` = argumento (padrão 50);
   - aumentos de dados: **apenas espelhamento horizontal e vertical** (`fliplr`, `flipud`
     = 0,5) – relevo espelhado continua sendo o mesmo tipo de relevo;
   - **sem** rotação, sem variação de cor (`hsv_*=0`) e sem *random erasing*, para preservar o
     significado dos canais;
   - `auto_augment=None` e `scale=0.0`: desligam o RandAugment e o recorte aleatório, que o
     Ultralytics aplica por padrão também na classificação;
   - `patience=20`: para cedo se a validação não melhorar por 20 épocas.
3. O melhor peso (maior acurácia na validação) vai para
   `runs/classify/relevo/weights/best.pt`; curvas e matrizes de confusão ficam em
   `runs/classify/relevo/`.
4. No fim, avalia no conjunto de **teste** e imprime a acurácia top-1.
   Resultado registrado em `train.log`: **top-1 = 86,1%** no teste.

---

## Passo 5 – Análise e laudo (`src/analyze.py`)

```bash
python src/analyze.py data/holdout/Copernicus_DSM_COG_10_S21_00_W047_00_DEM.tif
# opcional: [pesos.pt] [saida.html]
```

### 5.1 Preparação do MDE de entrada
Mesmo tratamento do treino: carrega, remove valores ≤ 0, calcula declividade e hillshade,
corta em recortes 224×224 e descarta os com > 5% sem dados. Se o raster for menor que um
recorte, a imagem inteira é usada como um único recorte.

### 5.2 Classificação com o YOLO
1. Os recortes são enviados ao modelo em lotes de 64.
   Detalhe: o Ultralytics interpreta arrays numpy como **BGR**, então os canais são
   invertidos antes (`p[..., ::-1]`) para chegar ao modelo exatamente como no treino.
2. Para cada recorte o modelo devolve uma probabilidade por classe. O script guarda:
   - a classe mais provável (voto) → usada no **mapa de classes** e na coluna "% dos recortes";
   - a soma das probabilidades.
3. **Classe predominante** = classe com maior probabilidade *média* entre todos os recortes
   (voto ponderado pela confiança). Esse valor médio é a "confiança" mostrada no laudo.

### 5.3 Métricas diretas do MDE (validação cruzada)
Calculadas sobre todos os pixels válidos, sem IA:
- altitude mínima, máxima, média e amplitude;
- declividade média e máxima (percentil 99,9, para ignorar picos de ruído);
- área analisada (km²) e resolução (m);
- **% da área em cada classe EMBRAPA pixel a pixel**;
- % da área com declividade ≥ 30% e > 100%.

A classe obtida pela declividade média é comparada à do YOLO; o laudo diz se **concorda**
ou **diverge**.

### 5.4 Mapas
Gerados com matplotlib e embutidos no HTML em base64 (o laudo é um arquivo único):
1. relevo sombreado (hillshade);
2. declividade (0–100%);
3. classe prevista pelo YOLO para cada recorte (uma célula por recorte de ~6,7 km).

### 5.5 Interpretação e restrições legais
- Um dicionário fixo (`INTERPRETACAO`) traz, para a classe predominante, textos sobre
  **mecanização agrícola, risco de erosão, uso recomendado e obras**.
- **Restrições legais indicativas:**
  - declividade ≥ 30% → Lei 6.766/79, art. 3º (parcelamento do solo urbano com exigências);
  - declividade > 100% (45°) → Lei 12.651/12 (Código Florestal), art. 4º, V – APP de encosta.

### 5.6 Saída
O HTML é renderizado com um template Jinja2 e salvo em `reports/laudo_<nome>.html`. No
terminal aparece um resumo neste formato (valores apenas ilustrativos):

```
Classe (YOLO): ondulado (78%) | pela declividade média 12.4%: ondulado
Laudo: /home/.../reports/laudo_Copernicus_DSM_COG_10_S21_00_W047_00_DEM.html
```

---

## Estrutura de pastas

```
topografia-yolo11/
├── src/                 código (terrain, download_dem, preprocess, autolabel, train, analyze)
├── data/
│   ├── raw/             MDEs baixados (treino)
│   ├── holdout/         MDE separado para teste final
│   ├── tiles/           recortes PNG + index.csv
│   └── dataset/         dataset rotulado no formato YOLO
├── runs/classify/       resultados de treino/validação e pesos
├── reports/             laudos HTML
├── yolo11n-cls.pt       modelo base pré-treinado
└── train.log            log do último treino
```

---

## Pontos importantes / limitações

- **O modelo aprende essencialmente declividade → classe**, porque o canal G já contém a
  declividade. Hoje o YOLO funciona como prova de conceito do pipeline; o cálculo direto do
  MDE é a referência. O ganho real viria treinando com entradas sem altitude (ortofoto de
  drone, carta com curvas de nível), reaproveitando estes mesmos rótulos derivados do MDE.
- **Escala:** recortes de ~6,7 km suavizam a declividade; *escarpado* praticamente não
  aparece como média de recorte e fica fora do treino. O laudo ainda mostra a % de área
  dessas classes pixel a pixel.
- **Conversão graus → metros** é aproximada (latitude central do tile), suficiente para
  tiles de 1°.
- Rode todos os scripts **a partir da raiz do projeto**: os caminhos padrão são relativos.
- O laudo é **triagem**: não substitui levantamento topográfico de campo nem parecer de
  profissional habilitado (ART).
