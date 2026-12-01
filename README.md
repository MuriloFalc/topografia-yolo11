# Topografia YOLO11 – classificação de relevo com YOLO + laudo automático

Recebe um Modelo Digital de Elevação (GeoTIFF), classifica o relevo segundo a EMBRAPA
(plano → escarpado) com YOLO11 em modo classificação e gera um laudo HTML com métricas,
mapas, interpretação de uso do solo e restrições legais indicativas.

## Como funciona
1. **Dados** – Copernicus DEM GLO-30 (30 m, público, sem chave), regiões variadas do Brasil.
2. **Imagem para a IA** – cada recorte de 224×224 px (~6,7 km) vira um PNG de 3 canais:
   R = hillshade, G = declividade (0–100%), B = altitude relativa.
3. **Rótulos automáticos** – a classe de cada recorte vem da sua declividade média
   (faixas EMBRAPA), então não é preciso anotar à mão.
4. **Treino** – fine-tuning do `yolo11n-cls.pt`.
5. **Laudo** – o YOLO classifica cada recorte do MDE de entrada; o resultado é comparado
   com o cálculo direto da declividade (validação cruzada).

## Uso
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate
python src/download_dem.py         # ~16 tiles de 1°×1° em data/raw
python src/preprocess.py           # recortes em data/tiles
python src/autolabel.py            # dataset em data/dataset
python src/train.py 50             # pesos em runs/classify/relevo/weights/best.pt
python src/analyze.py data/raw/<arquivo>.tif   # laudo em reports/
```
Rode sempre a partir da raiz do projeto: os caminhos padrão são relativos a ela.

## Limitações
- Escala: com MDE de 30 m e recortes de ~6,7 km, classes extremas (montanhoso/escarpado)
  quase não aparecem como *média* de um recorte; elas são ignoradas no treino se tiverem
  menos de 30 exemplos (o laudo ainda mostra a % de área pixel a pixel).
- Como o canal G contém a declividade, o modelo aprende essencialmente a relação
  declividade → classe. Para ganhar valor além do cálculo direto, o próximo passo é treinar
  com entradas que não trazem altitude (ortofoto de drone, carta com curvas de nível),
  usando estes mesmos rótulos derivados do MDE.
- O laudo é triagem; não substitui levantamento de campo nem responsável técnico.
