"""Painéis de conferência: a mesma imagem com o gabarito (vermelho) e as caixas de cada fonte (amarelo).

Uso:
    uv run visualizar --imagens dados/DS-03-piloto/images --gt dados/DS-03-piloto/labels \\
        --pred qwen-T1=experimentos/A-05-selecao-qwen3vl-T1/labels-E2 \\
        --pred gemini-T2=experimentos/A-08-selecao-gemini-T2/labels-E3 \\
        --lista dados/DS-04-selecao-20/lista.txt --saida experimentos/R-02-relatorio-c5/conferencia/sel20
"""
import argparse
from pathlib import Path

from functools import cache

from PIL import Image, ImageDraw, ImageFont

from .classes import NOMES, TAXONOMIAS
from .yolo import ler_arquivo

FONTES = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial Unicode.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


@cache
def fonte(tamanho: int):
    """Fonte TrueType com acentos; a padrão do Pillow não tem 'ó', 'ã' etc."""
    for f in FONTES:
        if Path(f).exists():
            return ImageFont.truetype(f, tamanho)
    return ImageFont.load_default(size=tamanho)


CURTO = ["água", "buraco", "entulho", "galhada", "lixo", "placa", "sobra"]
assert len(CURTO) == len(NOMES)


def painel(img_path: Path, label: Path, titulo: str, cor: str, largura: int, classes=None) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    esp, tam = max(3, W // 400), max(20, W // 70)
    for b in (ler_arquivo(label) if label.exists() else []):
        if classes is not None and b.classe not in classes:
            continue
        x1, y1, x2, y2 = b.xyxy()
        d.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=cor, width=esp)
        d.text((x1 * W + esp, max(0, y1 * H - tam - esp)), CURTO[b.classe] if b.classe < len(CURTO) else str(b.classe),
               fill=cor, font=fonte(tam), stroke_width=2, stroke_fill="black")
    d.text((tam // 2, tam // 3), titulo, fill="white", font=fonte(int(tam * 1.5)), stroke_width=3, stroke_fill="black")
    im.thumbnail((largura, largura))
    return im


def folha(img_path: Path, gt: Path, preds: list[tuple[str, Path]], largura: int = 960, colunas: int = 2,
          classes=None) -> Image.Image:
    """`classes`: IDs originais a desenhar (None = todas)."""
    paineis = [painel(img_path, gt / f"{img_path.stem}.txt", "Gabarito", "red", largura, classes)]
    paineis += [painel(img_path, p / f"{img_path.stem}.txt", nome, "yellow", largura, classes) for nome, p in preds]
    w, h = paineis[0].size
    linhas = (len(paineis) + colunas - 1) // colunas
    out = Image.new("RGB", (w * min(colunas, len(paineis)), h * linhas), "black")
    for i, p in enumerate(paineis):
        out.paste(p, ((i % colunas) * w, (i // colunas) * h))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imagens", required=True, type=Path)
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--pred", action="append", default=[], help="nome=pasta_de_labels (repetível).")
    ap.add_argument("--lista", type=Path, help="Nomes de imagens (sem extensão) a desenhar.")
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--colunas", type=int, default=2)
    ap.add_argument("--taxonomia", choices=sorted(TAXONOMIAS), default="7",
                    help="Desenha só as classes da taxonomia (ex.: c5 omite água servida e buraco).")
    args = ap.parse_args(argv)

    preds = [(n, Path(p)) for n, _, p in (s.partition("=") for s in args.pred)]
    imgs = sorted(args.imagens.glob("*.jpg"))
    if args.lista:
        nomes = {l.strip() for l in args.lista.read_text().splitlines() if l.strip()}
        imgs = [p for p in imgs if p.stem in nomes]
    args.saida.mkdir(parents=True, exist_ok=True)
    for p in imgs:
        classes = None if args.taxonomia == "7" else set(TAXONOMIAS[args.taxonomia][0])
        folha(p, args.gt, preds, colunas=args.colunas, classes=classes).save(args.saida / f"{p.stem}.jpg", quality=85)
    print(f"{len(imgs)} folhas em {args.saida}")


if __name__ == "__main__":
    main()
