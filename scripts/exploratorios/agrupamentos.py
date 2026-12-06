#!/usr/bin/env python3
"""Compara taxonomias alternativas de classes remapeando previsões já existentes (sem nova inferência).

Taxonomias (IDs originais: 0 água, 1 buraco, 2 entulho, 3 galhada, 4 lixo, 5 placa, 6 sobra):
  G7  original (7 classes)
  G6  entulho + sobra unidos ("resíduo de obra")
  G4  final atual: G6 sem água servida e placa irregular
  G5  G6 com buraco + água servida unidos ("via danificada ou alagada")
  G3  por responsável na prefeitura: limpeza urbana (entulho, sobra, lixo, galhada) · via (buraco, água) · sinalização (placa)
  G1  agnóstica: qualquer irregularidade (só localização)

Avalia no teste manual (281 imagens) Gemini sem treino e os dois YOLO, e o Gemini na validação externa.
Atenção: unir classes depois do treino/inferência só remapeia rótulos; um modelo treinado já com a
taxonomia nova pode se sair diferente.

Uso:
    uv run scripts/exploratorios/agrupamentos.py              # taxonomias (unir classes)
    uv run scripts/exploratorios/agrupamentos.py --remocao    # retirada progressiva das piores classes
"""
import csv
from pathlib import Path

from anotacao import caminhos as C
from anotacao.avaliar import avaliar_caixas, avaliar_imagens, linhas_tabela, remapear
from anotacao.yolo import ler_pasta

GT = ler_pasta(C.DS02_LABELS)
TESTE = C.ler_lista(C.DS05_LISTAS / "teste.txt")
EXTERNO = C.ler_lista(C.DS05_LISTAS / "externo-1537.txt")

TAXONOMIAS = {
    "G7": ({i: i for i in range(7)},
           ["água servida", "buraco", "entulho", "galhada", "lixo", "placa irregular", "sobra de construção"]),
    "G6": ({0: 0, 1: 1, 2: 2, 6: 2, 3: 3, 4: 4, 5: 5},
           ["água servida", "buraco", "resíduo de obra", "galhada", "lixo", "placa irregular"]),
    "G4": ({1: 0, 2: 1, 6: 1, 3: 2, 4: 3}, ["buraco", "resíduo de obra", "galhada", "lixo"]),
    "G5": ({0: 0, 1: 0, 2: 1, 6: 1, 3: 2, 4: 3, 5: 4},
           ["via danificada/alagada", "resíduo de obra", "galhada", "lixo", "placa irregular"]),
    "G3": ({2: 0, 6: 0, 4: 0, 3: 0, 0: 1, 1: 1, 5: 2}, ["limpeza urbana", "via", "sinalização"]),
    "G1": ({i: 0 for i in range(7)}, ["irregularidade"]),
}

# Retirada progressiva das piores classes do Gemini, mantendo as 7 classes originais (sem mesclar).
# Ordem do pior para o melhor F1 por caixa (IoU 0,5) do Gemini T2×E3 na VALIDAÇÃO EXTERNA (1.537 imagens,
# independente do teste): água (0,22) < buraco (0,31) < placa (0,33) < entulho (0,34) < lixo (0,44)
# < sobra (0,53) < galhada (0,58).
NOMES7 = ["água servida", "buraco", "entulho", "galhada", "lixo", "placa irregular", "sobra de construção"]
ORDEM_PIORES = [0, 1, 5, 2, 4, 6, 3]


def _cenarios_remocao():
    cen = {}
    for k in range(6):  # retira 0..5 classes (sobra ao menos 2)
        fica = sorted(set(range(7)) - set(ORDEM_PIORES[:k]))
        rot = "C7 todas" if k == 0 else f"C{7 - k} − " + ", ".join(NOMES7[c].split()[0] for c in ORDEM_PIORES[:k])
        cen[rot] = ({c: i for i, c in enumerate(fica)}, [NOMES7[c] for c in fica])
    return cen


REMOCAO = _cenarios_remocao()

FONTES = {  # nome → (pasta de previsões, imagens avaliadas)
    "Gemini sem treino (teste)": (C.experimento("C-02") / "labels-E3", TESTE),
    "YOLO rótulos manuais (teste)": (C.experimento("D-01") / "labels-teste", TESTE),
    "YOLO rótulos do Gemini (teste)": (C.experimento("D-02") / "labels-teste", TESTE),
    "Gemini sem treino (externo, 1.537)": (C.experimento("C-01") / "labels-E3", EXTERNO),
}


def avaliar(gt, pred, mapa, nomes, iou):
    """Remapeia gabarito e previsões pela taxonomia e avalia por caixa e por imagem."""
    g, p = remapear(gt, mapa), remapear(pred, mapa)
    cont, _, _ = avaliar_caixas(g, p, iou)
    return {"caixa": linhas_tabela(cont, nomes), "imagem": linhas_tabela(avaliar_imagens(g, p), nomes)}


def main():
    import sys
    remocao = "--remocao" in sys.argv
    taxonomias = REMOCAO if remocao else TAXONOMIAS
    linhas = []
    for fonte, (dir_pred, nomes) in FONTES.items():
        gt = {n: GT[n] for n in nomes}
        pred = {n: v for n, v in ler_pasta(dir_pred).items() if n in gt}
        total_obj = sum(len(v) for v in gt.values())
        for tax, (mapa, nomes) in taxonomias.items():
            cobertura = sum(1 for v in gt.values() for b in v if b.classe in mapa) / total_obj
            for iou in (0.5, 0.3):
                r = avaliar(gt, pred, mapa, nomes, iou)
                for nivel in ("caixa", "imagem"):
                    if nivel == "imagem" and iou != 0.5:
                        continue
                    for l in r[nivel]:
                        linhas.append(dict(fonte=fonte, taxonomia=tax, cobertura_objetos=cobertura,
                                           iou=iou if nivel == "caixa" else "", nivel=nivel, **l))
    saida = C.experimento("B-04") / ("agrupamentos_remocao.csv" if remocao else "agrupamentos.csv")
    with open(saida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        for l in linhas:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v)) for k, v in l.items()})

    fmt = lambda v: "  - " if v is None else f"{v:.2f}"
    print(f"{'fonte':<36}" + "".join(f"{t[:12]:>14}" for t in taxonomias))
    for nivel, iou, rot in (("caixa", 0.5, "F1 caixa @0,5"), ("caixa", 0.3, "F1 caixa @0,3"), ("imagem", "", "F1 imagem")):
        print(f"--- {rot}")
        for fonte in FONTES:
            vals = [next(l["f1"] for l in linhas if l["fonte"] == fonte and l["taxonomia"] == t and l["nivel"] == nivel
                         and l["iou"] == iou and l["classe"] == "total") for t in taxonomias]
            print(f"{fonte:<36}" + "".join(f"{fmt(v):>14}" for v in vals))
    print(f"CSV: {saida}")


if __name__ == "__main__":
    main()
