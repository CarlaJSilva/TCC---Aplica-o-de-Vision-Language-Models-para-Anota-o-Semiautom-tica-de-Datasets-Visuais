"""Leitura de labels YOLO e geometria de caixas."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Caixa:
    """Caixa em coordenadas YOLO normalizadas (centro, largura, altura)."""
    classe: int
    xc: float
    yc: float
    w: float
    h: float

    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.xc - self.w / 2, self.yc - self.h / 2, self.xc + self.w / 2, self.yc + self.h / 2)


def iou(a: Caixa, b: Caixa) -> float:
    ax1, ay1, ax2, ay2 = a.xyxy()
    bx1, by1, bx2, by2 = b.xyxy()
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    uniao = a.w * a.h + b.w * b.h - inter
    return inter / uniao if uniao > 0 else 0.0


def ler_arquivo(caminho: Path) -> list[Caixa]:
    """Lê um .txt YOLO. Aceita 5 colunas (gabarito) ou 6 (com confiança, ignorada)."""
    caixas = []
    for n, linha in enumerate(caminho.read_text().splitlines(), 1):
        partes = linha.split()
        if not partes:
            continue
        if len(partes) not in (5, 6):
            raise ValueError(f"{caminho}:{n}: esperado 5 ou 6 colunas, encontrado {len(partes)}")
        caixas.append(Caixa(int(partes[0]), *map(float, partes[1:5])))
    return caixas


def ler_pasta(pasta: Path) -> dict[str, list[Caixa]]:
    """{nome do arquivo sem extensão: caixas} para todos os .txt da pasta (exceto classes.txt)."""
    return {p.stem: ler_arquivo(p) for p in sorted(pasta.glob("*.txt")) if p.name != "classes.txt"}
