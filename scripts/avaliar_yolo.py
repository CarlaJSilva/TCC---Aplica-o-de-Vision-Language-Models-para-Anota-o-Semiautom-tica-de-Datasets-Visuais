#!/usr/bin/env python3
"""Avalia um YOLO treinado com as MESMAS métricas dos VLMs (P/R/F1 por caixa e por imagem, IoU 0,5 e 0,3).

1. Prevê em val e test (confiança mínima 0,01) e guarda todas as caixas com confiança.
2. Escolhe o limiar de confiança que maximiza o F1 total por caixa (7 classes, IoU 0,5) na VALIDAÇÃO.
3. Aplica esse limiar no TESTE, grava os labels e avalia com anotacao.avaliar (7 e 4 classes).
O mAP do Ultralytics continua em <exp>/teste_por_classe.csv; aqui é o ponto de operação comparável aos VLMs.

Uso:
    uv run --group yolo scripts/avaliar_yolo.py D-01
"""
import csv
import sys
from pathlib import Path

from anotacao import caminhos as C
from anotacao.avaliar import avaliar_completo
from anotacao.yolo import Caixa, ler_pasta

GT = ler_pasta(C.DS02_LABELS)
LIMIARES = [round(0.05 * i, 2) for i in range(1, 17)]  # 0,05 … 0,80


def imagens_do_split(split: str) -> list[str]:
    with open(C.DS05_DIVISAO) as f:
        return [str(C.DS02_IMAGENS / f"{r['nome']}.jpg") for r in csv.DictReader(f) if r["split"] == split]


def prever(modelo, imagens: list[str]) -> dict[str, list[tuple[float, Caixa]]]:
    saida = {}
    for r in modelo.predict(source=imagens, conf=0.01, device="cpu", stream=True, verbose=False):
        nome = Path(r.path).stem
        b = r.boxes
        saida[nome] = [(float(c), Caixa(int(k), *map(float, xywhn)))
                       for c, k, xywhn in zip(b.conf.tolist(), b.cls.tolist(), b.xywhn.tolist())]
    return saida


def filtrar(prev, limiar):
    return {n: [cx for c, cx in v if c >= limiar] for n, v in prev.items()}


def main():
    from ultralytics import YOLO

    cod = sys.argv[1]                       # código do experimento, ex.: D-01
    exp = C.experimento(cod)
    modelo = YOLO(str(C.modelo(cod)))
    val = prever(modelo, imagens_do_split("val"))
    teste = prever(modelo, imagens_do_split("test"))

    gt_val = {n: GT[n] for n in val}
    f1_val = {l: avaliar_completo(gt_val, filtrar(val, l))["caixa"][-1]["f1"] or 0 for l in LIMIARES}
    limiar = max(f1_val, key=f1_val.get)
    print(f"limiar escolhido na validação: {limiar} (F1 val {f1_val[limiar]:.3f})")

    pasta = exp / "labels-teste"
    pasta.mkdir(exist_ok=True)
    pred = filtrar(teste, limiar)
    for n, cxs in pred.items():
        (pasta / f"{n}.txt").write_text("".join(f"{b.classe} {b.xc:.6f} {b.yc:.6f} {b.w:.6f} {b.h:.6f}\n" for b in cxs))

    gt_teste = {n: GT[n] for n in teste}
    linhas = []
    for agr in (7, 4):
        for iou in (0.5, 0.3):
            r = avaliar_completo(gt_teste, pred, iou, agr)
            for nivel in ("caixa", "imagem"):
                if nivel == "imagem" and iou != 0.5:
                    continue
                for l in r[nivel]:
                    linhas.append(dict(agrupamento=agr, iou=iou if nivel == "caixa" else "", nivel=nivel, **l))
    with open(exp / "metricas_teste_vlm_comparavel.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        for l in linhas:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v)) for k, v in l.items()})
    (exp / "limiar_confianca.txt").write_text(f"{limiar}\n")
    for l in linhas:
        if l["classe"] == "total":
            print(f"{l['agrupamento']} classes | {l['nivel']:<6} IoU {l['iou'] or '-':<4} "
                  f"P {l['precisao']:.2f} R {l['recall']:.2f} F1 {l['f1']:.2f}")


if __name__ == "__main__":
    main()
