#!/usr/bin/env python3
"""Tabelas e figuras do relatório, recalculadas numa taxonomia (padrão: c5 — sem água servida e buraco).

Nenhuma inferência nova: lê as previsões já gravadas em experimentos/ e filtra/renumera as classes.
Métricas: P/R/F1 por caixa (IoU 0,5 e 0,3) e por imagem, em TODAS as imagens do conjunto; caixas nas
imagens sem rótulo (sem nenhuma anotação no gabarito original) são contadas também à parte.

Saídas em experimentos/R-02-relatorio-c5/ (taxonomia c5) ou experimentos/relatorio-<taxonomia>/:
  etapa1_resumo.csv, etapa1_por_classe.csv   — piloto (120) e seleção (20)
  pergunta.csv, sem_rotulo.csv, erros_fp.csv, filtro_area.csv, criterio.csv, esforco.csv
  externo_por_classe.csv                       — Gemini na validação externa (1.537 imagens fora do piloto)
  etapa2_teste.csv                             — Gemini sem treino × YOLO manual × YOLO com rótulos do Gemini
  f1_por_classe.*, precisao_recall.*, etapa2_por_classe.*

Uso:
    uv run --group yolo scripts/relatorio.py [--taxonomia c5]
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from anotacao import esforco  # noqa: E402
from anotacao import caminhos as C  # noqa: E402
from anotacao.anotar import aprovado, gerar_labels, ler_brutos  # noqa: E402
from anotacao.avaliar import avaliar_caixas, avaliar_imagens, linhas_tabela, remapear  # noqa: E402
from anotacao.classes import TAXONOMIAS  # noqa: E402
from anotacao.prompts import carregar  # noqa: E402
from anotacao.yolo import Caixa, iou, ler_pasta  # noqa: E402

GT_TODAS = ler_pasta(C.DS02_LABELS)
PILOTO = sorted(p.stem for p in C.DS03_LABELS.glob("*.txt"))
SEL20 = sorted(C.ler_lista(C.DS04_LISTA))
TESTE = sorted(C.ler_lista(C.DS05_LISTAS / "teste.txt"))
EXTERNO = sorted(C.ler_lista(C.DS05_LISTAS / "externo-1537.txt"))
SEM_ROTULO = {n for n, b in GT_TODAS.items() if not b}

# Experimentos da etapa 1 (código → rótulo); A-05…A-08 rodaram só na seleção de 20 imagens.
ROTULOS = {
    "A-01": "Moondream 2 · T0 (original)", "A-02": "Moondream 2 · T1", "A-03": "Moondream 2 · T2",
    "A-04": "Moondream 2 · T3", "A-05": "Qwen3-VL · T1", "A-06": "Qwen3-VL · T2", "A-07": "Gemini · T1",
    "A-08": "Gemini · T2", "A-09": "Gemini · T2",
}
SELECAO = {"A-05", "A-06", "A-07", "A-08"}
MOONDREAM = {"T0": "A-01", "T1": "A-02", "T2": "A-03", "T3": "A-04"}
GEMINI_PILOTO = "A-09"
CURTOS = {"entulho_de_construcao": "Entulho", "galhada": "Galhada", "lixo_local_inapropriado": "Lixo",
          "placa_irregular": "Placa irregular", "sobra_de_construcao": "Sobra de construção",
          "agua_servida": "Água servida", "buraco_na_rua": "Buraco", "entulho_ou_sobra": "Entulho ou sobra"}

# definidos em main() conforme a taxonomia
MAPA: dict = {}
NOMES: list = []
SAIDA = Path()


def curto(n):
    return CURTOS.get(n, n)


def subconj(rot, nomes):
    """Restringe a um conjunto de imagens e aplica a taxonomia."""
    return remapear({n: rot.get(n, []) for n in nomes}, MAPA)


def metricas(gt, pred, iou_lim=0.5):
    cont, _, _ = avaliar_caixas(gt, pred, iou_lim)
    return linhas_tabela(cont, NOMES)


def tabela_completa(gt, pred):
    """{classe: {...}} com caixa @0,5, F1 caixa @0,3 e imagem."""
    c5, c3 = metricas(gt, pred, 0.5), metricas(gt, pred, 0.3)
    im = linhas_tabela(avaliar_imagens(gt, pred), NOMES)
    out = {}
    for a, b, c in zip(c5, c3, im):
        nome = "Total" if a["classe"] == "total" else curto(a["classe"])
        out[nome] = dict(tp=a["tp"], fp=a["fp"], fn=a["fn"], precisao=a["precisao"], recall=a["recall"], f1=a["f1"],
                         f1_iou03=b["f1"], p_imagem=c["precisao"], r_imagem=c["recall"], f1_imagem=c["f1"])
    return out


def custo_tempo(exp: Path, nomes, estrategia: str):
    """Custo e tempo médios por imagem só das chamadas que a estratégia usa (E3: imagem inteira; E4R: recortes)."""
    usa = {"E3": (False,), "E4R": (True,), "E4": (False, True)}.get(estrategia, (False, True))
    regs = [r for r in ler_brutos(exp / "brutos.jsonl") if r["imagem"] in set(nomes) and bool(r.get("recorte")) in usa]
    n = len(set(nomes)) or 1
    return sum(r.get("custo_usd", 0) for r in regs) / n, sum(r.get("tempo_s", 0) for r in regs) / n


def rodadas_etapa1():
    """(código, pasta do experimento, estratégia) para cada rodada da etapa 1."""
    for cod in ROTULOS:
        exp = C.experimento(cod)
        for d in sorted(exp.glob("labels-E*")):
            yield cod, exp, d.name.removeprefix("labels-")


def _csv(nome, linhas):
    with open(SAIDA / nome, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        for l in linhas:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v)) for k, v in l.items()})


# ------------------------------------------------------------------ etapa 1

def etapa1():
    resumo, por_classe = [], []
    for cod, exp, est in rodadas_etapa1():
        pred = ler_pasta(exp / f"labels-{est}")
        conjuntos = ["sel20"] if cod in SELECAO else ["piloto", "sel20"]
        for conj in conjuntos:
            if conj == "sel20" and cod == GEMINI_PILOTO and est == "E3":
                continue  # idêntica a A-08 (chamadas reaproveitadas)
            nomes = SEL20 if conj == "sel20" else PILOTO
            tab = tabela_completa(subconj(GT_TODAS, nomes), subconj(pred, nomes))
            custo, tempo = custo_tempo(exp, nomes, est)
            base = dict(conjunto=conj, rodada=cod, modelo_texto=ROTULOS[cod], estrategia=est)
            resumo.append(base | tab["Total"] | dict(custo_usd_img=custo, tempo_s_img=tempo))
            por_classe += [base | dict(classe=c) | v for c, v in tab.items()]
    _csv("etapa1_resumo.csv", resumo)
    _csv("etapa1_por_classe.csv", por_classe)
    return resumo, por_classe


def pergunta():
    linhas = []
    for cod in ROTULOS:
        exp = C.experimento(cod)
        info = exp / "execucao.json"
        if not info.exists() or json.loads(info.read_text()).get("modo") == "conjunta":
            continue
        texto = carregar(C.SRC / json.loads(info.read_text())["arquivo_texto"])
        if not any(c.get("pergunta") for c in texto["classes"]):
            continue
        regs = ler_brutos(exp / "brutos.jsonl")
        nomes = SEL20 if cod in SELECAO else PILOTO
        gt = subconj(GT_TODAS, nomes)
        e1, e2 = (avaliar_caixas(gt, subconj(ler_pasta(exp / f"labels-{e}"), nomes), 0.5)[0] for e in ("E1", "E2"))
        for c in texto["classes"]:
            if c["id"] not in MAPA or not c.get("pergunta"):
                continue
            k = MAPA[c["id"]]
            estrito = bool(texto.get("original"))
            resp = {r["imagem"]: aprovado(r["resposta"], c["aprovar_se"], estrito) for r in regs
                    if r["tipo"] == "pergunta" and r["classe"] == c["id"] and r["prompt"] == c["pergunta"]
                    and r["imagem"] in set(nomes)}
            com = {n for n in nomes if any(b.classe == c["id"] for b in GT_TODAS[n])}
            sem = set(nomes) - com
            linhas.append(dict(
                rodada=cod, modelo_texto=ROTULOS[cod], classe=curto(NOMES[k]), perguntas=len(resp),
                taxa_sim=sum(resp.values()) / len(resp) if resp else None,
                sim_quando_existe=sum(resp.get(n, False) for n in com) / len(com) if com else None,
                sim_quando_nao_existe=sum(resp.get(n, False) for n in sem) / len(sem) if sem else None,
                tp_perdidos=e2[k]["tp"] - e1[k]["tp"], fp_removidos=e2[k]["fp"] - e1[k]["fp"]))
    _csv("pergunta.csv", linhas)
    return linhas


def sem_rotulo_e_erros():
    sem_l, err_l = [], []
    for cod, exp, est in rodadas_etapa1():
        if cod in SELECAO:
            continue
        pred = subconj(ler_pasta(exp / f"labels-{est}"), PILOTO)
        gt = subconj(GT_TODAS, PILOTO)
        k = collections.Counter(b.classe for n in SEM_ROTULO & set(PILOTO) for b in pred[n])
        sem_l.append(dict(modelo_texto=ROTULOS[cod], estrategia=est,
                          imagens_com_deteccao=sum(1 for n in SEM_ROTULO & set(PILOTO) if pred[n]),
                          caixas=sum(k.values()), **{curto(NOMES[c]): k[c] for c in range(len(NOMES))}))
        trocas, tot = collections.Counter(), collections.Counter()
        for n, g in gt.items():
            for p in pred[n]:
                if any(x.classe == p.classe and iou(x, p) >= 0.5 for x in g):
                    continue
                outra = max(((iou(x, p), x.classe) for x in g if x.classe != p.classe), default=(0, None))
                if outra[0] >= 0.5:
                    trocas[(p.classe, outra[1])] += 1
                    tot["troca"] += 1
                else:
                    tot["outro"] += 1
        err_l.append(dict(modelo_texto=ROTULOS[cod], estrategia=est, fp_classe_trocada=tot["troca"],
                          fp_sem_objeto_ou_impreciso=tot["outro"],
                          trocas_mais_comuns=" ; ".join(f"{curto(NOMES[a])}→{curto(NOMES[b])}: {v}"
                                                        for (a, b), v in trocas.most_common(4))))
    _csv("sem_rotulo.csv", sem_l)
    _csv("erros_fp.csv", err_l)


def filtro_area():
    linhas = []
    gt = subconj(GT_TODAS, PILOTO)
    for cod, exp, est in rodadas_etapa1():
        if cod in SELECAO:
            continue
        texto = carregar(C.SRC / json.loads((exp / "execucao.json").read_text())["arquivo_texto"])
        brutos = ler_brutos(exp / "brutos.jsonl")
        res = {}
        for area in (texto.get("area_minima", 0), 0):
            lab = gerar_labels(brutos, dict(texto, area_minima=area), est, PILOTO)
            pred = remapear({n: [Caixa(int(x.split()[0]), *map(float, x.split()[1:])) for x in ls]
                             for n, ls in lab.items()}, MAPA)
            t = metricas(gt, pred)[-1]
            res[area] = (sum(map(len, pred.values())), t["tp"], t["fp"], t["f1"])
        (n1, tp1, fp1, f1c), (n0, tp0, fp0, f1s) = res[texto.get("area_minima", 0)], res[0]
        linhas.append(dict(modelo_texto=ROTULOS[cod], estrategia=est, caixas_removidas=n0 - n1,
                           acertos_perdidos=tp0 - tp1, fp_evitados=fp0 - fp1, f1_com_filtro=f1c, f1_sem_filtro=f1s))
    _csv("filtro_area.csv", linhas)


def criterio(por_classe, minimo=3):
    linhas = []
    chaves = dict.fromkeys((l["rodada"], l["estrategia"]) for l in por_classe if l["conjunto"] == "piloto")
    for rod, est in chaves:
        cl = [l for l in por_classe if l["conjunto"] == "piloto" and l["rodada"] == rod and l["estrategia"] == est
              and l["classe"] != "Total"]
        ri = sum((l["r_imagem"] or 0) >= 0.7 for l in cl)
        f5 = sum((l["f1"] or 0) >= 0.4 for l in cl)
        f3 = sum((l["f1_iou03"] or 0) >= 0.4 for l in cl)
        linhas.append(dict(modelo_texto=ROTULOS[rod], estrategia=est, classes=len(cl), recall_imagem_07=ri,
                           f1_caixa_04_iou05=f5, f1_caixa_04_iou03=f3,
                           passa_iou05=ri >= minimo and f5 >= minimo, passa_iou03=ri >= minimo and f3 >= minimo))
    _csv("criterio.csv", linhas)
    return linhas


def esforco_piloto():
    linhas = []
    gt = subconj(GT_TODAS, PILOTO)
    for cod, exp, est in rodadas_etapa1():
        if cod in SELECAO:
            continue
        n = esforco.contar(gt, subconj(ler_pasta(exp / f"labels-{est}"), PILOTO))
        l = esforco.linha(ROTULOS[cod], est, n)
        lo, hi = esforco.faixa(l)
        linhas.append(l | dict(economia_min=lo, economia_max=hi))
    _csv("esforco.csv", linhas)
    return linhas


# ------------------------------------------------------------------ validação externa e etapa 2

def externo():
    pred = ler_pasta(C.experimento("C-01") / "labels-E3")
    tab = tabela_completa(subconj(GT_TODAS, EXTERNO), subconj(pred, EXTERNO))
    _csv("externo_por_classe.csv", [dict(classe=c) | v for c, v in tab.items()])
    return tab


def etapa2():
    fontes = {
        "Gemini sem treino": C.experimento("C-02") / "labels-E3",
        "YOLO, rótulos manuais": C.experimento("D-01") / "labels-teste",
        "YOLO, rótulos do Gemini": C.experimento("D-02") / "labels-teste",
    }
    linhas = []
    for nome, d in fontes.items():
        tab = tabela_completa(subconj(GT_TODAS, TESTE), subconj(ler_pasta(d), TESTE))
        ap = {}
        if "YOLO" in nome:  # AP por classe do Ultralytics (independe das outras classes) → média nas classes da taxonomia
            exp = d.parent
            aps = {r["classe"]: r for r in csv.DictReader(open(exp / "teste_por_classe.csv"))}
            sel = [aps[n] for n in NOMES if n in aps]
            ap = dict(map50=sum(float(r["map50"]) for r in sel) / len(sel),
                      map50_95=sum(float(r["map50_95"]) for r in sel) / len(sel))
        for c, v in tab.items():
            linhas.append(dict(abordagem=nome, classe=c) | v | (ap if c == "Total" else {}))
    for l in linhas:
        l.setdefault("map50", None)
        l.setdefault("map50_95", None)
    _csv("etapa2_teste.csv", linhas)
    return linhas


# ------------------------------------------------------------------ figuras

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.edgecolor": "#666666",
    "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
CORES = ["#257de0", "#f47230", "#00b894"]  # paleta validada (ordem fixa)


def _virgula(ax, eixos="xy"):
    """Eixos numéricos com vírgula decimal (padrão do português)."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    if "x" in eixos:
        ax.xaxis.set_major_formatter(fmt)
    if "y" in eixos:
        ax.yaxis.set_major_formatter(fmt)
MARCAS = ["o", "s", "D"]


def _pontos_por_classe(series, arquivo, titulo_x):
    """series: [(rótulo, {classe: f1})]; gráfico de pontos por classe."""
    classes = [curto(n) for n in NOMES][::-1]
    fig, ax = plt.subplots(figsize=(5.9, 0.42 * len(classes) + 1.0))
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for i, (rot, f1) in enumerate(series):
        ax.scatter([f1.get(c) or 0 for c in classes], [y + (i - 1) * 0.22 for y in range(len(classes))], s=34,
                   color=CORES[i], marker=MARCAS[i], label=rot, zorder=3, edgecolors="white", linewidths=0.8)
    ax.set_yticks(range(len(classes)), classes)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.8)
    _virgula(ax, "x")
    ax.set_xlabel(titulo_x)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.22), ncol=3, frameon=False, fontsize=7.5,
              handletextpad=0.2, columnspacing=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(SAIDA / f"{arquivo}.{ext}", dpi=200)
    plt.close(fig)


def figuras(por_classe, resumo, e2):
    def f1s(rod, est):
        return {l["classe"]: l["f1"] for l in por_classe if l["conjunto"] == "piloto" and l["rodada"] == rod
                and l["estrategia"] == est}
    _pontos_por_classe([("Moondream 2 · T0 (original) · E1", f1s(MOONDREAM["T0"], "E1")),
                        ("Moondream 2 · T2 · E1", f1s(MOONDREAM["T2"], "E1")),
                        ("Gemini · T2 · E3", f1s(GEMINI_PILOTO, "E3"))], "f1_por_classe", "F1 por caixa (IoU ≥ 0,5)")
    _pontos_por_classe([(a, {l["classe"]: l["f1"] for l in e2 if l["abordagem"] == a})
                        for a in dict.fromkeys(l["abordagem"] for l in e2)], "etapa2_por_classe",
                       "F1 por caixa no teste (IoU ≥ 0,5)")

    tot = {(l["rodada"], l["estrategia"]): l for l in resumo if l["conjunto"] == "piloto"}
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    desl = {"T0": (-42, -3), "T1": (-12, 8), "T2": (6, 7), "T3": (6, 4)}
    for t in ("T0", "T1", "T2", "T3"):
        a, b = tot[(MOONDREAM[t], "E1")], tot[(MOONDREAM[t], "E2")]
        ax.plot([a["recall"], b["recall"]], [a["precisao"], b["precisao"]], color="#9dc8f7", lw=1, zorder=2)
        ax.scatter(a["recall"], a["precisao"], s=38, color=CORES[0], zorder=3, edgecolors="white", linewidths=0.8)
        ax.scatter(b["recall"], b["precisao"], s=38, facecolors="white", edgecolors=CORES[0], linewidths=1.2, zorder=3)
        ax.annotate(f"MD2 · {t}", (a["recall"], a["precisao"]), xytext=desl[t], textcoords="offset points",
                    fontsize=7.5)
    for est, mk, dx in (("E3", "D", -34), ("E4", "^", 6), ("E4R", "v", 6)):
        g = tot[(GEMINI_PILOTO, est)]
        ax.scatter(g["recall"], g["precisao"], s=44, color=CORES[2], marker=mk, edgecolors="white", linewidths=0.8,
                   zorder=3)
        ax.annotate(f"Gemini · {est}", (g["recall"], g["precisao"]), xytext=(dx, 6), textcoords="offset points",
                    fontsize=7.5)
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=CORES[0], label="Moondream 2 · E1 (pergunta → detecção)"),
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=CORES[0],
               label="Moondream 2 · E2 (só detecção)"),
        Line2D([], [], marker="D", ls="", color=CORES[2], label="Gemini · E3 / E4 / E4R")],
        loc="upper left", frameon=False, fontsize=7.5, handletextpad=0.2)
    ax.set_xlim(0, 0.7)
    ax.set_ylim(0, 0.65)
    _virgula(ax)
    ax.set_xlabel("Recall por caixa (IoU ≥ 0,5)")
    ax.set_ylabel("Precisão por caixa (IoU ≥ 0,5)")
    for ext in ("pdf", "png"):
        fig.savefig(SAIDA / f"precisao_recall.{ext}", dpi=200)
    plt.close(fig)


def main():
    global MAPA, NOMES, SAIDA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taxonomia", choices=sorted(TAXONOMIAS), default="c5")
    args = ap.parse_args()
    MAPA, NOMES = TAXONOMIAS[args.taxonomia]
    SAIDA = C.experimento("R-02") if args.taxonomia == "c5" else C.EXPERIMENTOS / f"relatorio-{args.taxonomia}"
    SAIDA.mkdir(parents=True, exist_ok=True)

    resumo, por_classe = etapa1()
    pergunta()
    sem_rotulo_e_erros()
    filtro_area()
    criterio(por_classe)
    esforco_piloto()
    externo()
    e2 = etapa2()
    figuras(por_classe, resumo, e2)
    print(f"Tabelas e figuras em {SAIDA}")


if __name__ == "__main__":
    main()
