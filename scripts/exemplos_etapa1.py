#!/usr/bin/env python3
"""Figuras de exemplos de caixas (gabarito × previsão) para o relatório da etapa 1.

Usa só as saídas já gravadas nos experimentos A-01, A-03, A-06 e A-09 (nenhuma inferência). Para cada modelo, cada caixa prevista
é classificada em relação ao gabarito da mesma imagem:

  a) acerto        mesma classe, IoU ≥ 0,5 (TP)
  b) imprecisa     mesma classe, 0,3 ≤ IoU < 0,5 (erro em IoU 0,5, acerto em IoU 0,3)
  c) troca         não casou com a própria classe e tem IoU ≥ 0,5 com objeto de OUTRA classe
  d) sem objeto    IoU < 0,3 com todos os objetos do gabarito
  e) não detectado objeto do gabarito sem previsão da mesma classe com IoU ≥ 0,3 (FN)

O casamento é o de anotacao.avaliar.casar (um-a-um, guloso por IoU decrescente, por classe), feito com limiar
0,3; os pares com IoU ≥ 0,5 são exatamente os TP do limiar 0,5. A escolha dos exemplos é determinística
(critério fixo por categoria e preferência por classes diferentes na mesma linha e na mesma coluna).

Saídas em experimentos/R-02-relatorio-c5/exemplos/:
  exemplos_por_modelo.{pdf,png}  grade modelo × categoria
  exemplos_iou.{pdf,png}         Gemini: o mesmo tipo de objeto em IoU alto, médio, baixo e muito baixo
  exemplos_cenas.{pdf,png}       imagens inteiras: gabarito e as 3 previsões principais
  contagens.csv                  quantas caixas caem em cada categoria, por modelo
  exemplos.csv                   os exemplos escolhidos (imagem, classe, IoU)

Uso:
    uv run --group yolo scripts/exemplos_etapa1.py
"""
import collections
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anotacao.yolo import Caixa, iou, ler_pasta  # noqa: E402
from anotacao.classes import PARA_C5  # noqa: E402
from anotacao import caminhos as C  # noqa: E402


def ler_filtrado(pasta):
    """Lê labels mantendo as IDs originais, mas só das classes da taxonomia adotada (C5: sem água e buraco)."""
    return {n: [b for b in bs if b.classe in PARA_C5] for n, bs in ler_pasta(pasta).items()}

PILOTO = C.DS03
SAIDA = C.experimento("R-02") / "exemplos"
GT = ler_filtrado(PILOTO / "labels")
SEL20 = sorted(C.ler_lista(C.DS04_LISTA))
W_IMG, H_IMG = 1920, 1080

CURTO = ["água servida", "buraco", "entulho", "galhada", "lixo", "placa irregular", "sobra de construção"]
TAG = ["água", "buraco", "entulho", "galhada", "lixo", "placa", "sobra"]  # rótulo curto sobre a imagem

# (chave, rótulo da linha, pasta de labels, imagens avaliadas)
MODELOS = [
    ("md2-T2", "Moondream 2\nT2 · E1", C.experimento("A-03") / "labels-E1", sorted(GT)),
    ("gemini", "Gemini\nT2 · E3", C.experimento("A-09") / "labels-E3", sorted(GT)),
    ("qwen", "Qwen3-VL\nT2 · E3 (20 imagens)", C.experimento("A-06") / "labels-E3", SEL20),
]
CATEGORIAS = [
    ("a", "(a) Acerto\nIoU ≥ 0,5"),
    ("b", "(b) Caixa imprecisa\n0,3 ≤ IoU < 0,5"),
    ("c", "(c) Troca de classe\nIoU ≥ 0,5, outra classe"),
    ("d", "(d) FP sem objeto\nIoU < 0,3 com tudo"),
    ("e", "(e) Falso negativo\nobjeto não encontrado"),
]

AZUL, LARANJA, TEXTO, CINZA = "#257de0", "#f47230", "#191919", "#666666"
TRACO_PRED = (0, (3.2, 1.6))
CONTORNO = [pe.withStroke(linewidth=2.2, foreground="white")]
CM = 1 / 2.54
LARGURA = 14.8 * CM  # cabe nos 15 cm de texto do template SBC, com a margem do bbox "tight"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "text.color": TEXTO,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# ------------------------------------------------------------------ classificação

@dataclass
class Exemplo:
    modelo: str
    categoria: str
    imagem: str
    classe: int                 # classe da caixa central (prevista em a–d, do gabarito em e)
    pred: Caixa | None
    gt: Caixa | None            # objeto de referência (mesma classe em a/b; outra classe em c)
    iou: float | None
    limpo: bool = True          # em e: nenhuma previsão de qualquer classe cobre o objeto (IoU < 0,1)


def casar_pares(gt: list[Caixa], pred: list[Caixa], limiar: float) -> list[tuple[int, int, float]]:
    """Pares (i_gt, j_pred, IoU) da mesma classe, um-a-um, gulosos por IoU decrescente (como avaliar.casar)."""
    pares = []
    for c in {b.classe for b in gt} & {b.classe for b in pred}:
        g = [i for i, b in enumerate(gt) if b.classe == c]
        p = [j for j, b in enumerate(pred) if b.classe == c]
        cand = sorted(((iou(gt[i], pred[j]), i, j) for i in g for j in p), reverse=True)
        ug, up = set(), set()
        for v, i, j in cand:
            if v < limiar:
                break
            if i in ug or j in up:
                continue
            ug.add(i)
            up.add(j)
            pares.append((i, j, v))
    return sorted(pares)


def classificar(modelo: str, nome: str, gt: list[Caixa], pred: list[Caixa]) -> list[Exemplo]:
    out = []
    pares = casar_pares(gt, pred, 0.3)
    casados_g = {i for i, _, _ in pares}
    casados_p = {j for _, j, _ in pares}
    for i, j, v in pares:
        out.append(Exemplo(modelo, "a" if v >= 0.5 else "b", nome, pred[j].classe, pred[j], gt[i], v))
    for j, p in enumerate(pred):
        if j in casados_p:
            continue
        outra = max(((iou(g, p), g) for g in gt if g.classe != p.classe), default=(0.0, None), key=lambda t: t[0])
        qualquer = max((iou(g, p) for g in gt), default=0.0)
        if outra[0] >= 0.5:
            out.append(Exemplo(modelo, "c", nome, p.classe, p, outra[1], outra[0]))
        elif qualquer < 0.3:
            out.append(Exemplo(modelo, "d", nome, p.classe, p, None, qualquer))
        else:  # duplicata da mesma classe ou sobreposição parcial com outra classe: fora das categorias
            out.append(Exemplo(modelo, "outro", nome, p.classe, p, None, qualquer))
    for i, g in enumerate(gt):
        if i in casados_g:
            continue
        cobertura = max((iou(g, p) for p in pred), default=0.0)
        out.append(Exemplo(modelo, "e", nome, g.classe, None, g, None, limpo=cobertura < 0.1))
    return out


def todos_exemplos() -> dict[str, list[Exemplo]]:
    res = {}
    for chave, _, pasta, nomes in MODELOS:
        pred = ler_filtrado(pasta)
        res[chave] = [ex for n in nomes for ex in classificar(chave, n, GT[n], pred.get(n, []))]
    return res


# ------------------------------------------------------------------ escolha determinística

def _px(b: Caixa) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = b.xyxy()
    return (max(0.0, x1 * W_IMG), max(0.0, y1 * H_IMG), min(W_IMG, x2 * W_IMG), min(H_IMG, y2 * H_IMG))


def _central(ex: Exemplo) -> Caixa:
    return ex.pred if ex.pred is not None else ex.gt


def _legivel(ex: Exemplo) -> bool:
    """Objeto nem minúsculo (≥ 40 px nos dois lados) nem gigante (≤ 60% da imagem em cada lado)."""
    b = _central(ex)
    w, h = b.w * W_IMG, b.h * H_IMG
    return 40 <= w <= 0.6 * W_IMG and 40 <= h <= 0.6 * H_IMG


def _ordenar(cat: str, cands: list[Exemplo]) -> list[Exemplo]:
    """Critério fixo por categoria; o nome da imagem desempata."""
    def area(ex):
        b = _central(ex)
        return b.w * b.h

    def mediana_primeiro(lst):
        """Ordena pela distância à área mediana (exemplo típico, nem o maior nem o menor)."""
        if not lst:
            return lst
        med = sorted(area(x) for x in lst)[len(lst) // 2]
        return sorted(lst, key=lambda x: (abs(area(x) - med), x.imagem, _central(x).xc))

    if cat == "a":  # acerto mais claro
        return sorted(cands, key=lambda x: (-x.iou, x.imagem))
    if cat == "b":  # o mais próximo do meio da faixa 0,3–0,5
        return sorted(cands, key=lambda x: (abs(x.iou - 0.4), x.imagem))
    if cat == "c":  # troca mais nítida
        return sorted(cands, key=lambda x: (-x.iou, x.imagem))
    if cat == "d":  # caixa sem nenhuma sobreposição, de tamanho típico
        return mediana_primeiro([x for x in cands if x.iou == 0]) + mediana_primeiro([x for x in cands if x.iou > 0])
    # e: prefere objetos que nenhuma caixa de nenhuma classe cobriu
    return mediana_primeiro([x for x in cands if x.limpo]) + mediana_primeiro([x for x in cands if not x.limpo])


def escolher_grade(exs: dict[str, list[Exemplo]]) -> dict[tuple[str, str], Exemplo | None]:
    escolha = {}
    usadas_col = collections.defaultdict(set)
    imagens_usadas = set()
    for chave, *_ in MODELOS:
        usadas_linha = set()
        for cat, _ in CATEGORIAS:
            cands = _ordenar(cat, [x for x in exs[chave] if x.categoria == cat])
            if not cands:
                escolha[(chave, cat)] = None
                continue
            pos = {id(x): k for k, x in enumerate(cands)}
            melhor = min(cands, key=lambda x: (not _legivel(x), x.classe in usadas_linha, x.imagem in imagens_usadas,
                                               x.classe in usadas_col[cat], pos[id(x)]))
            escolha[(chave, cat)] = melhor
            imagens_usadas.add(melhor.imagem)
            usadas_linha.add(melhor.classe)
            usadas_col[cat].add(melhor.classe)
    return escolha


# ------------------------------------------------------------------ desenho

_cache_img: dict[str, Image.Image] = {}


def imagem(nome: str) -> Image.Image:
    if nome not in _cache_img:
        _cache_img[nome] = Image.open(PILOTO / "images" / f"{nome}.jpg").convert("RGB")
    return _cache_img[nome]


def janela(caixas: list[Caixa], fator: float = 2.6, aspecto: float = 4 / 3, minimo: float = 150):
    """Recorte (x0, y0, w, h) em pixels: união das caixas ampliada `fator` vezes, na proporção `aspecto`."""
    xs = [_px(b) for b in caixas]
    x1, y1 = min(b[0] for b in xs), min(b[1] for b in xs)
    x2, y2 = max(b[2] for b in xs), max(b[3] for b in xs)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(x2 - x1, 1) * fator, max(y2 - y1, 1) * fator
    w, h = max(w, h * aspecto), max(h, w / aspecto)
    h = max(h, minimo)
    w = h * aspecto
    if h > H_IMG:
        h, w = H_IMG, H_IMG * aspecto
    if w > W_IMG:
        w, h = W_IMG, W_IMG / aspecto
    x0 = min(max(cx - w / 2, 0), W_IMG - w)
    y0 = min(max(cy - h / 2, 0), H_IMG - h)
    return x0, y0, w, h


def mostrar(ax, nome: str, jan, largura_px: int = 520):
    x0, y0, w, h = jan
    rec = imagem(nome).crop((round(x0), round(y0), round(x0 + w), round(y0 + h)))
    if rec.width > largura_px:  # reduz o raster embutido no PDF
        rec = rec.resize((largura_px, round(largura_px * rec.height / rec.width)), Image.LANCZOS)
    ax.imshow(np.asarray(rec), extent=(x0, x0 + w, y0 + h, y0), interpolation="bilinear")
    ax.set_xlim(x0, x0 + w)
    ax.set_ylim(y0 + h, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#bbbbbb")
        s.set_linewidth(0.5)


def caixa(ax, b: Caixa, gabarito: bool, lw: float = 1.3):
    x1, y1, x2, y2 = _px(b)
    if gabarito:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=AZUL, lw=lw, ls="-", zorder=3))
    else:  # contorno branco fino por baixo do tracejado para ler em fundo escuro ou claro
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="white", lw=lw + 0.9, ls="-",
                               alpha=0.55, zorder=4))
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=LARANJA, lw=lw, ls=TRACO_PRED, zorder=5))


_ocupado: dict[int, list[tuple[float, float, float, float]]] = collections.defaultdict(list)


def etiqueta(ax, b: Caixa, texto: str, jan, acima: bool, tam: float = 6.5):
    """Rótulo junto à caixa: acima (gabarito) ou abaixo (previsão), fora da caixa se couber no recorte.

    Se a posição preferida sair do recorte ou cobrir outro rótulo do mesmo painel, tenta, nesta ordem, dentro da
    caixa no mesmo lado, fora no lado oposto e dentro no lado oposto.
    """
    x0, y0, w, h = jan
    x1, y1, x2, y2 = _px(b)
    por_ponto = w / (ax.get_position().width * ax.figure.get_figwidth() * 72)  # unidades de dados por ponto
    larg, alt = 0.52 * tam * len(texto) * por_ponto, 1.15 * tam * por_ponto
    folga = 1.0 * por_ponto
    if x1 < x0 + 0.55 * w:
        xa, ha = max(x1, x0 + 2 * folga), "left"
        xs = (xa, xa + larg)
    else:
        xa, ha = min(x2, x0 + w - 2 * folga), "right"
        xs = (xa - larg, xa)
    cima_fora = (y1 - folga, "bottom", y1 - folga - alt, y1 - folga)
    cima_dentro = (y1 + folga, "top", y1 + folga, y1 + folga + alt)
    baixo_fora = (y2 + folga, "top", y2 + folga, y2 + folga + alt)
    baixo_dentro = (y2 - folga, "bottom", y2 - folga - alt, y2 - folga)
    ordem = ([cima_fora, cima_dentro, baixo_fora, baixo_dentro] if acima
             else [baixo_fora, baixo_dentro, cima_fora, cima_dentro])
    ocupado = _ocupado[id(ax)]

    def livre(r):
        return all(r[2] <= o[0] or r[0] >= o[2] or r[3] <= o[1] or r[1] >= o[3] for o in ocupado)

    # se nenhuma estiver livre, empilha o rótulo para fora da caixa (do lado preferido, depois do oposto)
    for k in range(1, 6):
        for y, va, ya, yb in (cima_fora, baixo_fora) if acima else (baixo_fora, cima_fora):
            d = -k * alt if va == "bottom" else k * alt
            ordem.append((y + d, va, ya + d, yb + d))
    escolhida = next((o for o in ordem if o[2] >= y0 and o[3] <= y0 + h and livre((xs[0], o[2], xs[1], o[3]))),
                     None)
    if escolhida is None:  # nada livre: primeira posição que caiba no recorte
        escolhida = next((o for o in ordem if o[2] >= y0 and o[3] <= y0 + h), ordem[1])
    y, va, ya, yb = escolhida
    ocupado.append((xs[0], ya, xs[1], yb))
    ax.text(xa, y, texto, ha=ha, va=va, fontsize=tam, color=TEXTO, path_effects=CONTORNO, zorder=6, clip_on=True)


def vazio(ax):
    ax.set_facecolor("#f4f4f4")
    ax.text(0.5, 0.5, "—", ha="center", va="center", fontsize=12, color=CINZA, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#dddddd")
        s.set_linewidth(0.5)


def _v(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def legenda_caixas():
    return [Line2D([], [], color=AZUL, lw=1.4, ls="-", label="Gabarito (anotação manual)"),
            Line2D([], [], color=LARANJA, lw=1.4, ls=TRACO_PRED, label="Previsão do modelo")]


def celula(ax, ex: Exemplo):
    refs = [b for b in (ex.gt, ex.pred) if b is not None]
    jan = janela(refs)
    mostrar(ax, ex.imagem, jan)
    if ex.gt is not None:
        caixa(ax, ex.gt, True)
    if ex.pred is not None:
        caixa(ax, ex.pred, False)
    if ex.gt is not None:
        etiqueta(ax, ex.gt, TAG[ex.gt.classe], jan, acima=True)
    if ex.pred is not None:
        etiqueta(ax, ex.pred, TAG[ex.pred.classe], jan, acima=False)
    if ex.categoria == "c":
        leg = f"prev. {TAG[ex.pred.classe]}, real {TAG[ex.gt.classe]}\nIoU {_v(ex.iou)}"
    elif ex.categoria == "e":
        leg = f"{CURTO[ex.classe]}\nsem previsão"
    else:
        leg = f"{CURTO[ex.classe]}\nIoU {_v(ex.iou)}"
    ax.set_xlabel(leg, fontsize=6.5, labelpad=1.5, color=TEXTO, linespacing=1.05)


def fig_por_modelo(escolha):
    ncol, nlin = len(CATEGORIAS), len(MODELOS)
    fig, axs = plt.subplots(nlin, ncol, figsize=(LARGURA, 12.8 * CM),
                            gridspec_kw=dict(wspace=0.05, hspace=0.36, left=0.10, right=1, top=0.92, bottom=0.085))
    for r, (chave, rot, *_) in enumerate(MODELOS):
        for c, (cat, titulo) in enumerate(CATEGORIAS):
            ax = axs[r, c]
            ex = escolha[(chave, cat)]
            celula(ax, ex) if ex else vazio(ax)
            if r == 0:
                ax.set_title(titulo, fontsize=7, pad=3, linespacing=1.1)
            if c == 0:
                ax.set_ylabel(rot, fontsize=7, labelpad=3, linespacing=1.1)
    fig.legend(handles=legenda_caixas(), loc="lower center", ncol=2, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.55, -0.025), handlelength=2.6, columnspacing=2.0)
    _salvar(fig, "exemplos_por_modelo")


# ------------------------------------------------------------------ faixa de IoU (Gemini)

FAIXAS = [
    ("alto", 0.7, 1.01, "IoU ≥ 0,7", "acerto em 0,5 e em 0,3"),
    ("médio", 0.5, 0.7, "0,5 ≤ IoU < 0,7", "acerto em 0,5 e em 0,3"),
    ("baixo", 0.3, 0.5, "0,3 ≤ IoU < 0,5", "erro em 0,5, acerto em 0,3"),
    ("muito baixo", 0.0, 0.3, "IoU < 0,3", "erro nos dois limiares"),
]
AMORFAS = [6, 3, 0, 2]  # sobra, galhada, água, entulho: objetos sem contorno definido, nesta ordem de preferência


def pares_gemini() -> list[Exemplo]:
    """Pares (gabarito, previsão) da mesma classe com IoU ≥ 0,1, casados um-a-um como em avaliar.casar."""
    pred = ler_filtrado(C.experimento("A-09") / "labels-E3")
    out = []
    for n in sorted(GT):
        p = pred.get(n, [])
        for i, j, v in casar_pares(GT[n], p, 0.1):
            out.append(Exemplo("gemini", "par", n, p[j].classe, p[j], GT[n][i], v))
    return out


def escolher_faixa(pares: list[Exemplo]):
    """Primeira classe amorfa com exemplo nas 4 faixas; em cada faixa, o IoU mais próximo do centro da faixa."""
    for c in AMORFAS:
        linha = []
        for _, lo, hi, *_ in FAIXAS:
            cand = [x for x in pares if x.classe == c and lo <= x.iou < hi and _legivel(x)]
            if not cand:
                break
            centro = (lo + min(hi, 0.95)) / 2 if lo > 0 else 0.2
            linha.append(min(cand, key=lambda x: (abs(x.iou - centro), x.imagem)))
        if len(linha) == len(FAIXAS):
            return c, linha
    # Sem uma classe com as 4 faixas: em cada faixa, a classe amorfa preferida que tiver exemplo.
    linha = []
    for _, lo, hi, *_ in FAIXAS:
        centro = (lo + min(hi, 0.95)) / 2 if lo > 0 else 0.2
        for c in AMORFAS:
            cand = [x for x in pares if x.classe == c and lo <= x.iou < hi and _legivel(x)]
            if cand:
                linha.append(min(cand, key=lambda x: (abs(x.iou - centro), x.imagem)))
                break
        else:
            raise SystemExit(f"Nenhum exemplo amorfo na faixa {lo}–{hi}")
    return None, linha


def fig_iou(classe, linha):
    fig, axs = plt.subplots(1, 4, figsize=(LARGURA, 4.6 * CM),
                            gridspec_kw=dict(wspace=0.05, left=0, right=1, top=0.80, bottom=0.17))
    for ax, ex, (_, _, _, titulo, sub) in zip(axs, linha, FAIXAS):
        celula(ax, ex)
        ax.set_xlabel(f"IoU {_v(ex.iou)}", fontsize=7, labelpad=1.5)
        ax.set_title(f"{titulo}\n{sub}", fontsize=7, pad=3, linespacing=1.1)
    fig.legend(handles=legenda_caixas(), loc="lower center", ncol=2, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.06), handlelength=2.6, columnspacing=2.0)
    _salvar(fig, "exemplos_iou")


# ------------------------------------------------------------------ cenas inteiras

CENAS_MODELOS = [  # (rótulo, pasta) — as 3 configurações principais do relatório
    ("Moondream 2 · T2 · E1", C.experimento("A-03") / "labels-E1"),
    ("Gemini · T2 · E3", C.experimento("A-09") / "labels-E3"),
]


def _video(nome: str) -> str:
    return nome.lower().split("_mp4")[0]


def escolher_cenas(n: int = 3) -> list[str]:
    """Cenas legíveis em tamanho reduzido: 2 a 4 objetos, ao menos 2 classes, todos com lado médio ≥ 80 px.

    Escolha gulosa: a cena que acrescenta mais classes ainda não mostradas; depois mais classes, mais objetos e
    nome. Uma cena por vídeo.
    """
    def lado(b):
        return (b.w * W_IMG * b.h * H_IMG) ** 0.5

    cands = sorted(k for k, bs in GT.items()
                   if 2 <= len(bs) <= 4 and len({b.classe for b in bs}) >= 2 and min(map(lado, bs)) >= 80)
    cenas, vistas = [], set()
    for _ in range(n):
        livres = [k for k in cands if _video(k) not in {_video(c) for c in cenas}]
        if not livres:
            break
        k = min(livres, key=lambda k: (-len({b.classe for b in GT[k]} - vistas),
                                       -len({b.classe for b in GT[k]}), -len(GT[k]), k))
        cenas.append(k)
        vistas |= {b.classe for b in GT[k]}
    return cenas


def fig_cenas(cenas):
    preds = [(rot, ler_filtrado(p)) for rot, p in CENAS_MODELOS]
    ncol = 1 + len(preds)
    larg_cel = LARGURA / ncol
    alt = len(cenas) * larg_cel * 9 / 16 + 1.4 * CM
    fig, axs = plt.subplots(len(cenas), ncol, figsize=(LARGURA, alt),
                            gridspec_kw=dict(wspace=0.03, hspace=0.06, left=0, right=1,
                                             top=1 - 0.55 * CM / alt, bottom=0.6 * CM / alt))
    jan = (0, 0, W_IMG, H_IMG)
    for r, nome in enumerate(cenas):
        for c in range(ncol):
            ax = axs[r, c]
            mostrar(ax, nome, jan, largura_px=900)
            for g in GT[nome]:
                caixa(ax, g, True, lw=0.9)
            if c == 0:
                for g in GT[nome]:
                    etiqueta(ax, g, TAG[g.classe], jan, acima=True, tam=5.5)
            else:
                for p in preds[c - 1][1].get(nome, []):
                    caixa(ax, p, False, lw=0.9)
                for p in preds[c - 1][1].get(nome, []):
                    etiqueta(ax, p, TAG[p.classe], jan, acima=False, tam=5.5)
            if r == 0:
                ax.set_title("Gabarito" if c == 0 else preds[c - 1][0], fontsize=7, pad=3)
    fig.legend(handles=legenda_caixas(), loc="lower center", ncol=2, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.01), handlelength=2.6, columnspacing=2.0)
    _salvar(fig, "exemplos_cenas")


# ------------------------------------------------------------------ saída

def _salvar(fig, nome):
    for ext in ("pdf", "png"):
        fig.savefig(SAIDA / f"{nome}.{ext}", dpi=200)
    plt.close(fig)


def _csv(caminho, linhas):
    with open(caminho, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    exs = todos_exemplos()

    contagens = []
    print(f"{'modelo':<10}" + "".join(f"{c:>7}" for c in "abcde") + f"{'outro':>7}")
    for chave, rot, *_ in MODELOS:
        k = collections.Counter(x.categoria for x in exs[chave])
        contagens.append(dict(modelo=rot.replace("\n", " · "), **{c: k[c] for c in [*"abcde", "outro"]}))
        print(f"{chave:<10}" + "".join(f"{k[c]:>7}" for c in [*"abcde", "outro"]))
    _csv(SAIDA / "contagens.csv", contagens)

    escolha = escolher_grade(exs)
    classe_iou, faixa = escolher_faixa(pares_gemini())
    cenas = escolher_cenas()

    linhas = []
    for (chave, cat), ex in escolha.items():
        linhas.append(dict(figura="exemplos_por_modelo", modelo=chave, categoria=cat,
                           imagem=ex.imagem if ex else "", classe=CURTO[ex.classe] if ex else "",
                           classe_gabarito=CURTO[ex.gt.classe] if ex and ex.gt else "",
                           iou=f"{ex.iou:.3f}" if ex and ex.iou is not None else ""))
    for ex, (rot, *_) in zip(faixa, FAIXAS):
        linhas.append(dict(figura="exemplos_iou", modelo="gemini", categoria=rot, imagem=ex.imagem,
                           classe=CURTO[ex.classe], classe_gabarito=CURTO[ex.gt.classe], iou=f"{ex.iou:.3f}"))
    for n in cenas:
        linhas.append(dict(figura="exemplos_cenas", modelo="", categoria="", imagem=n, classe="",
                           classe_gabarito="", iou=""))
    _csv(SAIDA / "exemplos.csv", linhas)

    fig_por_modelo(escolha)
    fig_iou(classe_iou, faixa)
    fig_cenas(cenas)
    faltam = [f"{c}/{cat}" for (c, cat), ex in escolha.items() if ex is None]
    print("Faixa de IoU (Gemini): " + (CURTO[classe_iou] if classe_iou is not None
                                         else ", ".join(CURTO[x.classe] for x in faixa)))
    print(f"Cenas: {', '.join(cenas)}")
    print(f"Células sem exemplo: {', '.join(faltam) or 'nenhuma'}")
    print(f"Figuras em {SAIDA}")


if __name__ == "__main__":
    main()
