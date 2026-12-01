"""Fine-tuning do YOLO11 em modo classificação.

Uso: python src/train.py [epochs] [modelo_base] [nome_execucao] [pasta_dataset]
O melhor peso fica em runs/classify/<nome_execucao>/weights/best.pt (padrão: relevo, data/dataset)
"""
import sys
from pathlib import Path

from ultralytics import YOLO


def main(epochs=50, base="yolo11n-cls.pt", name="relevo", data="data/dataset"):
    data = str(Path(data).resolve())
    model = YOLO(base)
    model.train(
        data=data,
        epochs=int(epochs),
        imgsz=224,
        batch=64,
        project=str(Path("runs/classify").resolve()),
        name=name,
        exist_ok=True,
        # aumentos que fazem sentido para relevo; sem mudar cor (canais têm significado físico)
        fliplr=0.5, flipud=0.5, degrees=0,
        hsv_h=0, hsv_s=0, hsv_v=0,
        erasing=0.0,
        # padrões do Ultralytics que também atuam na classificação e precisam ser desligados:
        auto_augment=None,  # RandAugment altera cores e geometria
        scale=0.0,          # 0 = sem recorte aleatório, a imagem entra inteira
        patience=20,
    )
    metrics = model.val(data=data, split="test")
    print(f"Teste: top1={metrics.top1:.3f} top5={metrics.top5:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
