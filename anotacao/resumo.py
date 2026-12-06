"""Resumo comparativo de várias rodadas contra o mesmo gabarito (F1 por classe + total + custo).

Cada rodada é uma pasta de experimento com labels-E1/E2/E3 e brutos.jsonl. Só as imagens presentes em
--gt são avaliadas (permite comparar rodadas do piloto inteiro num subconjunto).

Uso:
    uv run resumo --gt <pasta de labels do gabarito> --saida resumo.csv \\
        experimentos/A-0[5-8]-*
"""
import argparse
import csv
import json
from pathlib import Path

from .avaliar import avaliar_caixas, linhas_tabela
from .classes import NOMES
from .yolo import ler_pasta

CURTO = ["agua", "buraco", "entulho", "galhada", "lixo", "placa", "sobra"]


def custo_e_tempo(exp: Path, imagens: set[str]) -> tuple[float, float]:
    brutos = exp / "brutos.jsonl"
    if not brutos.exists():
        return 0.0, 0.0
    regs = [json.loads(l) for l in brutos.read_text().splitlines() if l.strip()]
    regs = [r for r in regs if r["imagem"] in imagens]
    n = len(imagens) or 1
    return sum(r.get("custo_usd", 0) for r in regs) / n, sum(r.get("tempo_s", 0) for r in regs) / n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("experimentos", nargs="+", type=Path)
    args = ap.parse_args(argv)

    gt = ler_pasta(args.gt)
    linhas = []
    for exp in sorted(p for p in args.experimentos if p.is_dir()):
        custo, tempo = custo_e_tempo(exp, set(gt))
        for est_dir in sorted(exp.glob("labels-E*")):
            pred = {k: v for k, v in ler_pasta(est_dir).items() if k in gt}
            cont, faltando, _ = avaliar_caixas(gt, pred, args.iou)
            tab = {l["classe"]: l for l in linhas_tabela(cont)}
            tot = tab["total"]
            linha = dict(rodada=exp.name, estrategia=est_dir.name.removeprefix("labels-"), faltando=len(faltando),
                         tp=tot["tp"], fp=tot["fp"], fn=tot["fn"], precisao=tot["precisao"], recall=tot["recall"],
                         f1=tot["f1"], custo_usd_img=custo, tempo_s_img=tempo)
            linha |= {f"f1_{CURTO[i]}": tab[n]["f1"] for i, n in enumerate(NOMES)}
            linhas.append(linha)

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.saida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        for l in linhas:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v)) for k, v in l.items()})

    fmt = lambda v: "  -  " if v is None else f"{v:.2f}"
    print(f"{len(gt)} imagens | IoU ≥ {args.iou}")
    print(f"{'rodada':<26}{'est':<4}{'P':>6}{'R':>6}{'F1':>6} |" + "".join(f"{c[:6]:>7}" for c in CURTO)
          + f" |{'US$/img':>9}{'s/img':>7}")
    for l in sorted(linhas, key=lambda l: -(l["f1"] or 0)):
        print(f"{l['rodada']:<26}{l['estrategia']:<4}{fmt(l['precisao']):>6}{fmt(l['recall']):>6}{fmt(l['f1']):>6} |"
              + "".join(f"{fmt(l['f1_' + c]):>7}" for c in CURTO)
              + f" |{l['custo_usd_img']:>9.4f}{l['tempo_s_img']:>7.1f}")
    print(f"CSV: {args.saida}")


if __name__ == "__main__":
    main()
