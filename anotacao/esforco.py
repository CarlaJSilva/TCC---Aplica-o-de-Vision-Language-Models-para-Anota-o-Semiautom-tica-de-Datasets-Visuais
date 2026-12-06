"""Simula o esforço humano de revisar as pré-anotações de um VLM .

Cada caixa vira uma ação do revisor (ver a figura do fluxo de revisão do artigo). O casamento é por imagem e
por classe, um-a-um, em ordem decrescente de IoU (mesma regra de `avaliar.casar`):
  IoU ≥ 0,5            → verificar (aceitar);
  0,3 ≤ IoU < 0,5      → ajustar (consome o objeto do gabarito: não é FP nem FN);
  previsão sem par     → apagar (FP; inclui classe trocada);
  gabarito sem par     → desenhar (FN).
Toda imagem do gabarito, com ou sem objetos, custa uma abertura/inspeção.

  T_rev = imagens·t_img + verificar·t_ver + ajustar·t_aj + apagar·t_apa + desenhar·t_des
  T_man = imagens·t_img + objetos_do_gabarito·t_des        (anotar tudo do zero)
  economia = 1 − T_rev / T_man

Tempos por ação e suas fontes: a seção de simulação do artigo. O cenário "principal" vai para o texto;
a faixa de sensibilidade vai do mínimo ao máximo dos três cenários (ver `faixa`).

Uso (na raiz do repositório):
    uv run python -m anotacao.esforco --gt dados/DS-03-piloto/labels --saida esforco.csv \\
        [--grafico esforco.pdf] experimentos/A-0[1-4]-* experimentos/A-09-*
O gráfico precisa de matplotlib (`uv run --group yolo ...` ou `uv run --with matplotlib ...`).
"""
import argparse
import collections
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from .yolo import Caixa, iou, ler_pasta

ACOES = ("verificar", "ajustar", "apagar", "desenhar")


@dataclass(frozen=True)
class Tempos:
    """Segundos por ação."""
    desenhar: float
    verificar: float
    ajustar: float
    apagar: float
    abrir_imagem: float


# Valores e justificativas: a seção de simulação do artigo §2.
CENARIOS = {
    "principal": Tempos(desenhar=10.2, verificar=3.5, ajustar=10.2, apagar=3.5 + 1.5, abrir_imagem=7.8),
    "otimista": Tempos(desenhar=25.5, verificar=1.6, ajustar=5.2, apagar=1.6 + 1.5, abrir_imagem=1.7),
    "pessimista": Tempos(desenhar=7.0, verificar=5.89, ajustar=(5.89 + 1.5) + 7.0, apagar=5.89 + 1.5,
                         abrir_imagem=7 * 5.34),
}


def acoes(gt: list[Caixa], pred: list[Caixa], limiar: float = 0.5, limiar_ajuste: float = 0.3) -> collections.Counter:
    """Ações do revisor numa imagem: Counter(verificar, ajustar, apagar, desenhar)."""
    n = collections.Counter()
    for c in {b.classe for b in gt} | {b.classe for b in pred}:
        g = [b for b in gt if b.classe == c]
        p = [b for b in pred if b.classe == c]
        pares = sorted(((iou(a, b), i, j) for i, a in enumerate(g) for j, b in enumerate(p)), reverse=True)
        usados_g, usados_p = set(), set()
        for v, i, j in pares:
            if v < limiar_ajuste:
                break
            if i in usados_g or j in usados_p:
                continue
            usados_g.add(i)
            usados_p.add(j)
            n["verificar" if v >= limiar else "ajustar"] += 1
        n["desenhar"] += len(g) - len(usados_g)
        n["apagar"] += len(p) - len(usados_p)
    return n


def contar(gt: dict[str, list[Caixa]], pred: dict[str, list[Caixa]], limiar: float = 0.5,
           limiar_ajuste: float = 0.3) -> collections.Counter:
    """Soma as ações em todas as imagens do gabarito, mais `imagens` e `objetos` (caixas do gabarito).

    Imagem sem arquivo previsto conta como sem detecções; previsões fora do gabarito são ignoradas.
    """
    total = collections.Counter({k: 0 for k in ACOES})
    for nome, caixas in gt.items():
        total.update(acoes(caixas, pred.get(nome, []), limiar, limiar_ajuste))
        total["imagens"] += 1
        total["objetos"] += len(caixas)
    return total


def tempo_revisao(n: collections.Counter, t: Tempos) -> float:
    return (n["imagens"] * t.abrir_imagem + n["verificar"] * t.verificar + n["ajustar"] * t.ajustar
            + n["apagar"] * t.apagar + n["desenhar"] * t.desenhar)


def tempo_manual(n: collections.Counter, t: Tempos) -> float:
    return n["imagens"] * t.abrir_imagem + n["objetos"] * t.desenhar


def economia(n: collections.Counter, t: Tempos) -> float:
    return 1 - tempo_revisao(n, t) / tempo_manual(n, t)


def linha(rodada: str, estrategia: str, n: collections.Counter) -> dict:
    """Uma linha da tabela: contagens + tempos (s/imagem) e economia em cada cenário."""
    l = dict(rodada=rodada, estrategia=estrategia, imagens=n["imagens"], objetos=n["objetos"],
             **{a: n[a] for a in ACOES})
    for nome, t in CENARIOS.items():
        l[f"rev_s_img_{nome}"] = tempo_revisao(n, t) / n["imagens"]
        l[f"man_s_img_{nome}"] = tempo_manual(n, t) / n["imagens"]
        l[f"economia_{nome}"] = economia(n, t)
    return l


def faixa(l: dict) -> tuple[float, float]:
    """Menor e maior economia entre os cenários. Não é (pessimista, otimista): com economia negativa, o t_img
    alto do pessimista dilui o prejuízo e ele pode ficar acima do principal."""
    v = [l[f"economia_{c}"] for c in CENARIOS]
    return min(v), max(v)


def grafico(linhas: list[dict], caminho: Path) -> None:
    """Economia no cenário principal (ponto) e faixa entre os três cenários (barra)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.edgecolor": "#666666",
        "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })
    ls = sorted(linhas, key=lambda l: l["economia_principal"])
    pct = lambda v: 100 * v
    fig, ax = plt.subplots(figsize=(5.2, 0.26 * len(ls) + 0.9))
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#666666", lw=0.8, zorder=1)
    for y, l in enumerate(ls):
        a, b = faixa(l)
        ax.plot([pct(a), pct(b)], [y, y], color="#9dc8f7", lw=4, solid_capstyle="round", zorder=2)
        ax.scatter(pct(l["economia_principal"]), y, s=34, color="#257de0", edgecolors="white", linewidths=0.8,
                   zorder=3)
    ax.set_yticks(range(len(ls)), [f"{l['rodada']} · {l['estrategia']}" for l in ls])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Tempo de anotação economizado pela pré-anotação (%)")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color="#257de0", label="cenário principal"),
        Line2D([], [], color="#9dc8f7", lw=4, label="faixa entre os três cenários")],
        loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=7.5)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path, help="Pasta de labels do gabarito.")
    ap.add_argument("--saida", required=True, type=Path, help="CSV de saída.")
    ap.add_argument("--grafico", type=Path, help="Figura (PDF/PNG) da economia por rodada (opcional).")
    ap.add_argument("--iou", type=float, default=0.5, help="Limiar para verificar (padrão 0,5).")
    ap.add_argument("--iou-ajuste", type=float, default=0.3, help="Limiar para ajustar (padrão 0,3).")
    ap.add_argument("experimentos", nargs="+", type=Path, help="Pastas de rodada com labels-E*.")
    args = ap.parse_args(argv)

    gt = ler_pasta(args.gt)
    if not gt:
        sys.exit(f"Nenhum label em {args.gt}")
    linhas = []
    for exp in sorted(p for p in args.experimentos if p.is_dir()):
        for est_dir in sorted(exp.glob("labels-E*")):
            n = contar(gt, ler_pasta(est_dir), args.iou, args.iou_ajuste)
            linhas.append(linha(exp.name, est_dir.name.removeprefix("labels-"), n))
    if not linhas:
        sys.exit("Nenhuma pasta labels-E* nos experimentos informados.")

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.saida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows({k: _fmt(v) for k, v in l.items()} for l in linhas)

    print(f"{len(gt)} imagens | verificar IoU ≥ {args.iou} | ajustar IoU ≥ {args.iou_ajuste}")
    print(f"{'rodada':<26}{'est':<4}{'ver':>5}{'aj':>5}{'apa':>5}{'des':>5} |"
          f"{'rev s/img':>10}{'man s/img':>10}{'economia':>10}{'faixa':>17}")
    for l in sorted(linhas, key=lambda l: -l["economia_principal"]):
        a, b = faixa(l)
        print(f"{l['rodada']:<26}{l['estrategia']:<4}{l['verificar']:>5}{l['ajustar']:>5}{l['apagar']:>5}"
              f"{l['desenhar']:>5} |{l['rev_s_img_principal']:>10.1f}{l['man_s_img_principal']:>10.1f}"
              f"{l['economia_principal']:>10.1%}   [{a:>6.1%}, {b:>6.1%}]")
    print(f"CSV: {args.saida}")
    if args.grafico:
        grafico(linhas, args.grafico)
        print(f"Gráfico: {args.grafico}")


if __name__ == "__main__":
    main()
