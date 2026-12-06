"""Compara labels previstos com o gabarito manual: TP/FP/FN, precisão, recall e F1 por classe.

Dois níveis:
  caixa  — pares (gabarito, previsão) da mesma classe com IoU ≥ limiar são casados um-a-um em ordem
           decrescente de IoU; previsões não casadas são FP; caixas do gabarito não casadas são FN.
  imagem — por classe, a imagem é positiva se tiver ao menos uma caixa daquela classe (TP: prevista e
           presente; FP: prevista e ausente; FN: presente e não prevista). É o que importa para a triagem.

Taxonomia (--agrupamento): 7 (originais), c5 (adotada: sem água servida e buraco) ou 4 (antiga).
Imagens sem rótulo no gabarito podem ser excluídas das métricas (--excluir-sem-rotulo); as caixas
previstas nelas são sempre contadas à parte.

Uso:
    uv run avaliar --gt dados/DS-03-piloto/labels --pred saidas/x/labels --saida metricas.csv [--agrupamento c5]
"""
import argparse
import collections
import csv
import sys
from dataclasses import replace
from pathlib import Path

from .classes import NOMES, TAXONOMIAS
from .yolo import Caixa, iou, ler_pasta


def remapear(rotulos: dict[str, list[Caixa]], mapa: dict[int, int]) -> dict[str, list[Caixa]]:
    """Troca os IDs de classe segundo `mapa`; caixas de classes fora do mapa são descartadas."""
    return {n: [replace(b, classe=mapa[b.classe]) for b in bs if b.classe in mapa] for n, bs in rotulos.items()}


def avaliar_imagens(gt: dict[str, list[Caixa]], pred: dict[str, list[Caixa]]):
    """Contagens por classe no nível de imagem: {classe: Counter(tp, fp, fn)}."""
    total = collections.defaultdict(collections.Counter)
    for nome, caixas in gt.items():
        g = {b.classe for b in caixas}
        p = {b.classe for b in pred.get(nome, [])}
        for c in g | p:
            total[c]["tp" if c in g and c in p else "fp" if c in p else "fn"] += 1
    return total


def casar(gt: list[Caixa], pred: list[Caixa], limiar: float) -> dict[int, collections.Counter]:
    """Contagens {classe: Counter(tp, fp, fn)} de uma imagem."""
    cont = collections.defaultdict(collections.Counter)
    for c in {b.classe for b in gt} | {b.classe for b in pred}:
        g = [b for b in gt if b.classe == c]
        p = [b for b in pred if b.classe == c]
        pares = sorted(((iou(a, b), i, j) for i, a in enumerate(g) for j, b in enumerate(p)), reverse=True)
        usados_g, usados_p = set(), set()
        for v, i, j in pares:
            if v < limiar:
                break
            if i in usados_g or j in usados_p:
                continue
            usados_g.add(i)
            usados_p.add(j)
        cont[c]["tp"] += len(usados_g)
        cont[c]["fn"] += len(g) - len(usados_g)
        cont[c]["fp"] += len(p) - len(usados_p)
    return cont


def avaliar_caixas(gt: dict[str, list[Caixa]], pred: dict[str, list[Caixa]], limiar: float = 0.5):
    """Soma as contagens em todas as imagens do gabarito.

    Retorna (contagens por classe, imagens sem arquivo previsto, arquivos previstos fora do gabarito).
    Imagem sem arquivo previsto conta como sem detecções.
    """
    total = collections.defaultdict(collections.Counter)
    for nome, caixas in gt.items():
        for c, k in casar(caixas, pred.get(nome, []), limiar).items():
            total[c].update(k)
    faltando = sorted(set(gt) - set(pred))
    extras = sorted(set(pred) - set(gt))
    return total, faltando, extras


def metricas(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    """(precisão, recall, F1); None quando o denominador é zero."""
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return p, r, f1


def linhas_tabela(contagens, nomes: list[str] = NOMES) -> list[dict]:
    linhas, soma = [], collections.Counter()
    for c, nome in enumerate(nomes):
        k = contagens.get(c, collections.Counter())
        soma.update(k)
        linhas.append(_linha(nome, k))
    desconhecidas = sorted(set(contagens) - set(range(len(nomes))))
    for c in desconhecidas:
        soma.update(contagens[c])
        linhas.append(_linha(f"classe_{c}", contagens[c]))
    linhas.append(_linha("total", soma))
    return linhas


def _linha(nome, k):
    p, r, f1 = metricas(k["tp"], k["fp"], k["fn"])
    return dict(classe=nome, tp=k["tp"], fp=k["fp"], fn=k["fn"], precisao=p, recall=r, f1=f1)


def _fmt(v):
    return "" if v is None else f"{v:.4f}" if isinstance(v, float) else v


def avaliar_completo(gt, pred, limiar=0.5, agrupamento="7", excluir_sem_rotulo=False) -> dict:
    """Tabelas por caixa e por imagem + contagem de caixas previstas nas imagens sem rótulo.

    "Sem rótulo" = imagem sem nenhuma anotação no gabarito original (antes de aplicar a taxonomia).
    """
    sem_rotulo = {n for n, bs in gt.items() if not bs}
    mapa, nomes = TAXONOMIAS[str(agrupamento)]
    if str(agrupamento) != "7":
        gt, pred = remapear(gt, mapa), remapear(pred, mapa)
    caixas_sem_rotulo = sum(len(pred.get(n, [])) for n in sem_rotulo)
    imgs_sem_rotulo_com_det = sum(1 for n in sem_rotulo if pred.get(n))
    if excluir_sem_rotulo:
        gt = {n: bs for n, bs in gt.items() if n not in sem_rotulo}
    cont, faltando, extras = avaliar_caixas(gt, pred, limiar)
    return dict(
        caixa=linhas_tabela(cont, nomes), imagem=linhas_tabela(avaliar_imagens(gt, pred), nomes),
        n_imagens=len(gt), faltando=faltando, extras=[e for e in extras if e not in sem_rotulo],
        sem_rotulo=len(sem_rotulo), caixas_sem_rotulo=caixas_sem_rotulo,
        imgs_sem_rotulo_com_det=imgs_sem_rotulo_com_det)


def _imprimir(titulo, linhas):
    print(f"\n{titulo}")
    print(f"{'classe':<25}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>8}{'R':>8}{'F1':>8}")
    for l in linhas:
        print(f"{l['classe']:<25}{l['tp']:>5}{l['fp']:>5}{l['fn']:>5}"
              f"{_fmt(l['precisao']) or '-':>8}{_fmt(l['recall']) or '-':>8}{_fmt(l['f1']) or '-':>8}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path, help="Pasta de labels do gabarito.")
    ap.add_argument("--pred", required=True, type=Path, help="Pasta de labels previstos.")
    ap.add_argument("--iou", type=float, default=0.5, help="Limiar de IoU para TP (padrão 0,5).")
    ap.add_argument("--agrupamento", choices=sorted(TAXONOMIAS), default="7")
    ap.add_argument("--excluir-sem-rotulo", action="store_true",
                    help="Calcula as métricas só nas imagens com rótulo (as sem rótulo são contadas à parte).")
    ap.add_argument("--saida", type=Path, help="CSV de saída (opcional), com coluna 'nivel' (caixa/imagem).")
    args = ap.parse_args(argv)

    gt, pred = ler_pasta(args.gt), ler_pasta(args.pred)
    if not gt:
        sys.exit(f"Nenhum label em {args.gt}")
    r = avaliar_completo(gt, pred, args.iou, args.agrupamento, args.excluir_sem_rotulo)

    print(f"{r['n_imagens']} imagens avaliadas | {args.agrupamento} classes | IoU ≥ {args.iou}")
    print(f"imagens sem rótulo: {r['sem_rotulo']}"
          f"{' (excluídas das métricas)' if args.excluir_sem_rotulo else ''} | "
          f"caixas previstas nelas: {r['caixas_sem_rotulo']} em {r['imgs_sem_rotulo_com_det']} imagens")
    if r["faltando"]:
        print(f"[aviso] {len(r['faltando'])} imagens sem arquivo previsto (contadas como sem detecções)")
    if r["extras"]:
        print(f"[aviso] {len(r['extras'])} arquivos previstos fora do gabarito (ignorados)")
    _imprimir("Por caixa", r["caixa"])
    _imprimir("Por imagem (presença da classe)", r["imagem"])

    if args.saida:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        with open(args.saida, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["nivel", *r["caixa"][0]])
            w.writeheader()
            for nivel in ("caixa", "imagem"):
                for l in r[nivel]:
                    w.writerow({"nivel": nivel, **{k: _fmt(v) for k, v in l.items()}})
        print(f"CSV salvo em {args.saida}")


if __name__ == "__main__":
    main()
