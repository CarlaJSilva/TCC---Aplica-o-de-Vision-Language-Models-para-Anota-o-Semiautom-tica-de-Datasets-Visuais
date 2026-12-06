#!/usr/bin/env python3
"""Exporta o pacote de resultados para o artigo (Overleaf): tabelas LaTeX e figuras finais.

Só formata e copia: lê os CSVs já gerados por `relatorio.py` em experimentos/R-02-relatorio-c5/,
os prompts em prompts/*.yaml e conta os rótulos do dataset (DS-02, DS-05 e DS-03 em dados/;
caminhos em anotacao/caminhos.py). Nenhuma inferência e nenhum recálculo de métricas.

Saídas:
  artigo/tabelas/*.tex            — um ambiente table completo por arquivo (\\input{tabelas/xxx})
  artigo/imagens/resultados/*.pdf — cópia das figuras finais (largura conferida contra 15 cm)

Uso:
    uv run scripts/exportar_artigo.py
"""
import collections
import csv
import re
import shutil
from pathlib import Path

import yaml

from anotacao import caminhos as C

REL = C.experimento("R-02")
PROMPTS = C.PROMPTS
DATASET = C.DS02
PILOTO = C.DS03
DIVISAO = C.DS05_DIVISAO
TABELAS = C.ARTIGO / "tabelas"
FIGURAS = C.ARTIGO / "imagens" / "resultados"

LARGURA_TEXTO_BP = 15 / 2.54 * 72  # \textwidth do template SBC (15 cm) em pontos PostScript

# Taxonomia C5: IDs do gabarito → nome (água servida = 0 e buraco = 1 foram retiradas).
C5 = {2: "Entulho", 3: "Galhada", 4: "Lixo", 5: "Placa irregular", 6: "Sobra de construção"}
CLASSES = list(C5.values())
CAB_CLASSES = [r"Entulho", r"Galhada", r"Lixo", r"\begin{tabular}[b]{@{}c@{}}Placa\\irregular\end{tabular}",
               r"\begin{tabular}[b]{@{}c@{}}Sobra de\\construção\end{tabular}"]

FIGS = {  # destino → origem
    "precisao_recall.pdf": REL / "precisao_recall.pdf",
    "f1_por_classe.pdf": REL / "f1_por_classe.pdf",
    "etapa2_por_classe.pdf": REL / "etapa2_por_classe.pdf",
    "exemplos_por_modelo.pdf": REL / "exemplos" / "exemplos_por_modelo.pdf",
    "exemplos_iou.pdf": REL / "exemplos" / "exemplos_iou.pdf",
    "exemplos_cenas.pdf": REL / "exemplos" / "exemplos_cenas.pdf",
}


# ------------------------------------------------------------------ formatação

def ler(nome):
    with open(REL / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v, casas=2):
    """0.4344 → '0,43'; negativos com sinal de menos tipográfico."""
    s = f"{abs(float(v)):.{casas}f}".replace(".", ",")
    return f"$-${s}" if float(v) < 0 and s.strip("0,") else s


def inteiro(v):
    """1380 → '1.380' (separador de milhar brasileiro)."""
    return f"{int(v):,}".replace(",", ".")


def pct(v, casas=0, sinal=False):
    x = float(v) * 100
    s = f"{abs(x):.{casas}f}".replace(".", ",")
    if x < 0 and s.strip("0,"):
        return f"$-${s}\\%"
    return ("+" if sinal and s.strip("0,") else "") + s + r"\%"


def custo(v):
    return "local" if float(v) == 0 else num(v, 4)


def negrito_melhor(textos, valores, maior=True):
    """Põe em negrito as células cujo valor exibido empata com o melhor da coluna (None = ignorar)."""
    validos = [(t, v) for t, v in zip(textos, valores) if v is not None]
    if not validos:
        return textos
    alvo = (max if maior else min)(validos, key=lambda tv: tv[1])[0]
    return [rf"\textbf{{{t}}}" if v is not None and t == alvo else t for t, v in zip(textos, valores)]


def config(modelo_texto, estrategia=None):
    """'Moondream 2 · T0 (original)' → 'Moondream 2 $\\cdot$ T0 (original)'."""
    s = modelo_texto.replace("(Carla)", "(original)").replace(" · ", r" $\cdot$ ")
    return s + (rf" $\cdot$ {estrategia}" if estrategia else "")


def colunas_negrito(linhas, regras):
    """linhas: lista de listas de (texto, valor). regras: {índice: 'max'|'min'}. Devolve linhas de texto."""
    cols = list(zip(*linhas))
    saida = []
    for j, col in enumerate(cols):
        textos = [t for t, _ in col]
        if j in regras:
            textos = negrito_melhor(textos, [v for _, v in col], regras[j] == "max")
        saida.append(textos)
    return [list(r) for r in zip(*saida)]


def tabela(rotulo, legenda, spec, cabecalho, corpo, nota=None, tamanho=r"\small", largura=None, sep=None):
    """Monta um ambiente table completo (legenda acima, como pede o template SBC)."""
    amb = "tabularx" if largura else "tabular"
    abre = rf"\begin{{tabularx}}{{{largura}}}{{{spec}}}" if largura else rf"\begin{{tabular}}{{{spec}}}"
    linhas = [
        "% Gerado por scripts/exportar_artigo.py — não edite à mão; rode o script de novo.",
        r"\begin{table}[htb]",
        r"\centering",
        tamanho,
        rf"\caption{{{legenda}}}",
        rf"\label{{tab:{rotulo}}}",
    ]
    if sep is None and not largura:
        sep = "4pt"  # tabelas numéricas: colunas mais justas para caber em 15 cm
    if sep:
        linhas.append(rf"\setlength{{\tabcolsep}}{{{sep}}}")
    linhas += [abre, r"\hline"]
    linhas += cabecalho
    linhas.append(r"\hline")
    for ln in corpo:
        linhas.append(ln if isinstance(ln, str) else " & ".join(ln) + r" \\")
    linhas += [r"\hline", rf"\end{{{amb}}}"]
    if nota:
        linhas += [r"\par\smallskip", rf"\parbox{{\linewidth}}{{\footnotesize {nota}}}"]
    linhas.append(r"\end{table}")
    texto = "\n".join(linhas) + "\n"
    (TABELAS / f"{rotulo}.tex").write_text(texto, encoding="utf-8")
    print(f"  tabelas/{rotulo}.tex")


# ------------------------------------------------------------------ tabelas de resultados

CAB_METRICAS = [
    r" & & \multicolumn{4}{c}{Por caixa} & & \\ \cline{3-6}",
    r"Modelo $\cdot$ texto & Est. & P & R & F1 @0,5 & F1 @0,3 & F1 img & US\$/img \\",
]


def linhas_metricas(rows):
    linhas = []
    for r in rows:
        pago = float(r["custo_usd_img"]) > 0
        linhas.append([
            (config(r["modelo_texto"]), None), (r["estrategia"], None),
            (num(r["precisao"]), float(r["precisao"])), (num(r["recall"]), float(r["recall"])),
            (num(r["f1"]), float(r["f1"])), (num(r["f1_iou03"]), float(r["f1_iou03"])),
            (num(r["f1_imagem"]), float(r["f1_imagem"])),
            (custo(r["custo_usd_img"]), float(r["custo_usd_img"]) if pago else None),
        ])
    return colunas_negrito(linhas, {2: "max", 3: "max", 4: "max", 5: "max", 6: "max", 7: "min"})


def etapa1_resumo(resumo):
    rows = sorted([r for r in resumo if r["conjunto"] == "piloto"], key=lambda r: -float(r["f1"]))
    tabela(
        "etapa1_resumo",
        r"Etapa 1: anotação automática no piloto (120 imagens, 113 objetos). Precisão (P), recall (R) "
        r"e F1 por caixa com IoU $\geq$ 0,5 e $\geq$ 0,3, F1 por imagem e custo por imagem. "
        r"Em negrito, o melhor valor de cada coluna.",
        "l c c c c c c c", CAB_METRICAS, linhas_metricas(rows),
        nota=r"E1: pergunta $\rightarrow$ detecção, uma classe por vez; E2: só detecção, uma classe por vez; "
             r"E3: todas as classes numa chamada (JSON); E4: imagem inteira mais recortes 2$\times$2; "
             r"E4R: só os recortes. ``local'': Moondream 2 rodando na máquina, sem custo de API.",
    )


def selecao(resumo):
    rows = [r for r in resumo if r["conjunto"] == "sel20"
            and (not r["modelo_texto"].startswith("Moondream")
                 or (r["estrategia"] == "E1" and r["rodada"] in ("A-01", "A-03")))]
    rows.sort(key=lambda r: -float(r["f1"]))
    linhas = []
    for r in rows:
        pago = float(r["custo_usd_img"]) > 0
        linhas.append([
            (config(r["modelo_texto"]), None), (r["estrategia"], None),
            (r["tp"], None), (r["fp"], None), (r["fn"], None),
            (num(r["precisao"]), float(r["precisao"])), (num(r["recall"]), float(r["recall"])),
            (num(r["f1"]), float(r["f1"])), (num(r["f1_imagem"]), float(r["f1_imagem"])),
            (custo(r["custo_usd_img"]), float(r["custo_usd_img"]) if pago else None),
        ])
    tabela(
        "selecao",
        r"Comparação dos modelos nas 20 imagens de seleção (17 objetos). F1 por caixa com IoU $\geq$ 0,5. "
        r"Em negrito, o melhor valor de cada coluna.",
        "l c r r r c c c c c",
        [r" & & & & & \multicolumn{3}{c}{Por caixa} & & \\ \cline{6-8}",
         r"Modelo $\cdot$ texto & Est. & TP & FP & FN & P & R & F1 & F1 img & US\$/img \\"],
        colunas_negrito(linhas, {5: "max", 6: "max", 7: "max", 8: "max", 9: "min"}),
        nota=r"Amostra pequena: serve só para ordenar os modelos. No Gemini, E3 e E1 empatam em F1, "
             r"mas E1 reenvia a imagem a cada classe e custa cerca de 14 vezes mais.",
    )


def etapa1_classes(por_classe, t0_ids):
    escolha = [("Moondream 2 · T0 (original)", "E1"), ("Moondream 2 · T2", "E1"),
               ("Gemini · T2", "E3"), ("Gemini · T2", "E4"), ("Gemini · T2", "E4R")]
    idx = {(r["modelo_texto"], r["estrategia"], r["classe"]): r for r in por_classe if r["conjunto"] == "piloto"}
    sem_prompt = {nome for cid, nome in C5.items() if cid not in t0_ids}
    linhas = []
    for mt, est in escolha:
        cel = [(config(mt, est), None)]
        for c in CLASSES + ["Total"]:
            r = idx[(mt, est, c)]
            if "T0" in mt and c in sem_prompt:
                cel.append((r"--$^{*}$", None))
            else:
                cel.append((num(r["f1"]), float(r["f1"])))
        linhas.append(cel)
    tabela(
        "etapa1_classes",
        r"F1 por caixa e por classe no piloto (IoU $\geq$ 0,5). Em negrito, o melhor valor de cada coluna.",
        "l c c c c c c",
        [r"Configuração & " + " & ".join(CAB_CLASSES) + r" & Total \\"],
        colunas_negrito(linhas, {j: "max" for j in range(1, 7)}),
        nota=r"$^{*}$ O texto T0 (original) não tem prompt para placa irregular nem para sobra de construção; "
             r"no trabalho original, sobra estava somada a entulho.",
    )


def pergunta(perg):
    # Versão condensada (mesmas linhas da seção 5.1 do RELATORIO.md); a tabela completa está em pergunta.csv.
    escolha = [("A-01", "Entulho"), ("A-01", "Galhada"), ("A-01", "Lixo"),
               ("A-03", "Entulho"), ("A-03", "Sobra de construção"),
               ("A-03", "Placa irregular"),
               ("A-07", "Galhada"), ("A-07", "Lixo"),
               ("A-05", "Lixo")]
    idx = {(r["rodada"], r["classe"]): r for r in perg}
    corpo, anterior = [], None
    for rod, cl in escolha:
        r = idx[(rod, cl)]
        modelo = config(r["modelo_texto"]) + (" (20 img.)" if rod in ("A-05", "A-06", "A-07", "A-08") else "")
        if anterior and modelo != anterior:
            corpo.append(r"\hline")
        corpo.append([modelo if modelo != anterior else "", cl, pct(r["sim_quando_existe"]),
                      pct(r["sim_quando_nao_existe"]), r["tp_perdidos"], r["fp_removidos"]])
        anterior = modelo
    tabela(
        "pergunta",
        r"Pergunta prévia (E1): porcentagem de respostas ``sim'' nas imagens que contêm e nas que não contêm "
        r"a classe, acertos perdidos e falsos positivos removidos pelo filtro em relação a E2 (seleção de linhas).",
        "l l c c c c",
        [r"Modelo $\cdot$ texto & Classe & \begin{tabular}[b]{@{}c@{}}``Sim'' com\\a classe\end{tabular} & "
         r"\begin{tabular}[b]{@{}c@{}}``Sim'' sem\\a classe\end{tabular} & \begin{tabular}[b]{@{}c@{}}Acertos\\perdidos\end{tabular} & \begin{tabular}[b]{@{}c@{}}FP\\removidos\end{tabular} \\"],
        corpo, tamanho=r"\footnotesize",
        nota=r"Um bom filtro diz ``sim'' quando a classe existe e ``não'' quando não existe. "
             r"A pergunta original (T0) não pede resposta ``sim ou não'', e o Moondream 2 responde ``Yes, there is\ldots'' "
             r"mesmo sem a classe na imagem. Tabela completa em \texttt{experimentos/R-02-relatorio-c5/pergunta.csv}.",
    )


def por_classe_simples(rows, rotulo, legenda, nota=None):
    """Tabela por classe (TP, FP, FN, P, R, F1@0,5, F1@0,3, F1 img) com linha Total separada."""
    classes = [r for r in rows if r["classe"] != "Total"]
    total = next(r for r in rows if r["classe"] == "Total")

    def cel(r):
        return [(r["classe"], None), (inteiro(r["tp"]), None), (inteiro(r["fp"]), None), (inteiro(r["fn"]), None),
                (num(r["precisao"]), float(r["precisao"])), (num(r["recall"]), float(r["recall"])),
                (num(r["f1"]), float(r["f1"])), (num(r["f1_iou03"]), float(r["f1_iou03"])),
                (num(r["f1_imagem"]), float(r["f1_imagem"]))]
    corpo = colunas_negrito([cel(r) for r in classes], {j: "max" for j in range(4, 9)})
    corpo += [r"\hline", [t for t, _ in cel(total)]]
    tabela(
        rotulo, legenda, "l r r r c c c c c",
        [r" & & & & \multicolumn{4}{c}{Por caixa} & \\ \cline{5-8}",
         r"Classe & TP & FP & FN & P & R & F1 @0,5 & F1 @0,3 & F1 img \\"],
        corpo, nota=nota,
    )


def externo(ext):
    por_classe_simples(
        ext, "externo",
        r"Validação externa do Gemini $\cdot$ T2 $\cdot$ E3 nas 1.537 imagens de treino e validação fora do piloto. "
        r"Em negrito, a melhor classe em cada coluna.",
        nota=r"Os prompts foram escolhidos olhando só o piloto; o F1 total por caixa (0,43) é igual ao do piloto.",
    )


def etapa2(e2):
    totais = [r for r in e2 if r["classe"] == "Total"]
    linhas = []
    for r in totais:
        m50 = (num(r["map50"], 3), float(r["map50"])) if r["map50"] else ("--", None)
        m95 = (num(r["map50_95"], 3), float(r["map50_95"])) if r["map50_95"] else ("--", None)
        linhas.append([(r["abordagem"], None),
                       (num(r["precisao"]), float(r["precisao"])), (num(r["recall"]), float(r["recall"])),
                       (num(r["f1"]), float(r["f1"])), (num(r["f1_iou03"]), float(r["f1_iou03"])),
                       (num(r["f1_imagem"]), float(r["f1_imagem"])), m50, m95])
    tabela(
        "etapa2",
        r"Etapa 2: desempenho no conjunto de teste manual (281 imagens de 17 vídeos fora do treino). "
        r"Em negrito, o melhor valor de cada coluna.",
        "l c c c c c c c",
        [r" & \multicolumn{4}{c}{Por caixa} & & & \\ \cline{2-5}",
         r"Abordagem & P & R & F1 @0,5 & F1 @0,3 & F1 img & mAP50 & mAP50-95 \\"],
        colunas_negrito(linhas, {j: "max" for j in range(1, 8)}),
        nota=r"YOLO11n treinado com a mesma divisão e os mesmos hiperparâmetros nos dois casos. "
             r"O mAP só se aplica ao YOLO, porque o VLM não devolve confiança por caixa. "
             r"O mAP é dado com 3 casas para permitir as razões citadas no texto (88\% e 90\%).",
    )


def etapa2_classes(e2):
    abordagens = list(dict.fromkeys(r["abordagem"] for r in e2))
    idx = {(r["abordagem"], r["classe"]): r for r in e2}
    linhas = [[(a, None)] + [(num(idx[(a, c)]["f1"]), float(idx[(a, c)]["f1"])) for c in CLASSES + ["Total"]]
              for a in abordagens]
    tabela(
        "etapa2_classes",
        r"F1 por caixa e por classe no conjunto de teste (IoU $\geq$ 0,5). Em negrito, o melhor valor de cada coluna.",
        "l c c c c c c",
        [r"Abordagem & " + " & ".join(CAB_CLASSES) + r" & Total \\"],
        colunas_negrito(linhas, {j: "max" for j in range(1, 7)}),
    )


def esforco(esf):
    escolha = [("Gemini · T2", "E3"), ("Gemini · T2", "E4R"), ("Gemini · T2", "E4"),
               ("Moondream 2 · T2", "E1"), ("Moondream 2 · T0 (original)", "E1")]
    idx = {(r["rodada"], r["estrategia"]): r for r in esf}
    linhas = []
    for mt, est in escolha:
        r = idx[(mt, est)]
        linhas.append([
            (config(mt, est), None),
            (num(r["rev_s_img_principal"], 1), float(r["rev_s_img_principal"])),
            (num(r["man_s_img_principal"], 1), None),
            (pct(r["economia_principal"], 1, sinal=True), float(r["economia_principal"])),
            (f"{pct(r['economia_min'], sinal=True)} a {pct(r['economia_max'], sinal=True)}", None),
        ])
    tabela(
        "esforco",
        r"Simulação do esforço de revisão humana no piloto: tempo para revisar a pré-anotação e para anotar "
        r"do zero, em segundos por imagem, e economia relativa (positiva = revisar é mais rápido).",
        "l c c c c",
        [r"Configuração & \begin{tabular}[b]{@{}c@{}}Revisar\\(s/img)\end{tabular} & \begin{tabular}[b]{@{}c@{}}Anotar do zero\\(s/img)\end{tabular} & "
         r"Economia & \begin{tabular}[b]{@{}c@{}}Faixa nos 3\\cenários de tempo\end{tabular} \\"],
        colunas_negrito(linhas, {1: "min", 3: "max"}),
        nota=r"Cenário principal: verificar 3,5\,s, ajustar 10,2\,s, apagar 5,0\,s, desenhar 10,2\,s e abrir a "
             r"imagem 7,8\,s (tempos da literatura). A faixa vai do pior ao melhor dos três cenários de tempo "
             r"(principal, otimista e pessimista).",
    )


def criterio(crit):
    def ordem(r):
        return (0 if r["modelo_texto"].startswith("Gemini") else 1, r["modelo_texto"], r["estrategia"])
    corpo = []
    anterior = None
    for r in sorted(crit, key=ordem):
        grupo = r["modelo_texto"].split(" · ")[0]
        if anterior and grupo != anterior:
            corpo.append(r"\hline")
        anterior = grupo
        n = r["classes"]
        sim = {"True": r"\textbf{Sim}", "False": "Não"}
        corpo.append([config(r["modelo_texto"], r["estrategia"]), f"{r['recall_imagem_07']}/{n}",
                      f"{r['f1_caixa_04_iou05']}/{n}", f"{r['f1_caixa_04_iou03']}/{n}",
                      sim[r["passa_iou05"]], sim[r["passa_iou03"]]])
    tabela(
        "criterio",
        r"Critério de seguir ou parar, definido antes dos resultados: recall por imagem $\geq$ 0,7 \textbf{e} "
        r"F1 por caixa $\geq$ 0,4 em pelo menos 3 das 5 classes. Número de classes que atingem cada limiar no piloto.",
        "l c c c c c",
        [r" & & \multicolumn{2}{c}{F1 por caixa $\geq$ 0,4} & \multicolumn{2}{c}{Passa?} \\ \cline{3-6}",
         r"Configuração & \begin{tabular}[b]{@{}c@{}}Recall por\\imagem $\geq$ 0,7\end{tabular} & IoU 0,5 & IoU 0,3 & IoU 0,5 & IoU 0,3 \\"],
        corpo,
    )


# ------------------------------------------------------------------ prompts

# Traduções (português) das frases dos YAML. Indexadas pelo texto em inglês: se um YAML mudar,
# o script falha em vez de publicar uma tradução desatualizada.
TRAD = {
    "rubble pile": "monte de escombros",
    "pile of, dry leaves, tree branches or cut vegetetation": "monte de folhas secas, galhos ou vegetação cortada",
    "trash on the ground": "lixo no chão",
    "pile of rubble": "monte de entulho",
    "pile of tree branches": "monte de galhos",
    "traffic sign": "placa de trânsito",
    "pile of construction materials": "monte de material de construção",
    "pile of broken bricks and demolition rubble": "monte de tijolos quebrados e entulho de demolição",
    "pile of cut tree branches and dry leaves": "monte de galhos cortados e folhas secas",
    "garbage bags and household trash on the ground": "sacos de lixo e lixo doméstico no chão",
    "tilted or damaged traffic sign on a pole": "placa de trânsito inclinada ou danificada num poste",
    "pile of sand, gravel or stacked bricks for construction":
        "monte de areia, brita ou tijolos empilhados para construção",
    "broken bricks": "tijolos quebrados", "pile of debris": "monte de detritos", "pile of dirt": "monte de terra",
    "pile of branches": "monte de galhos", "dry leaves": "folhas secas",
    "cut palm leaves": "folhas de palmeira cortadas", "pile of cut vegetation": "monte de poda",
    "garbage bag": "saco de lixo", "litter": "lixo espalhado",
    "street name sign": "placa de nome de rua", "tilted sign": "placa inclinada",
    "pile of sand": "monte de areia", "pile of gravel": "monte de brita", "stacked bricks": "tijolos empilhados",
    "covered pile of materials": "monte de material coberto",
    # perguntas (sem o sufixo "Answer only yes or no.")
    "Is there a pile of loose construction debris on the ground, such as broken bricks, rubble, broken concrete, "
    "sand or gravel?": "Há um monte de entulho de construção solto no chão, como tijolos quebrados, escombros, "
                       "concreto quebrado, areia ou cascalho?",
    "Is there a pile of tree branches or dry leaves?": "Há um monte de galhos ou folhas secas?",
    "Are there trash bags or household waste on the ground or sidewalk?":
        "Há sacos de lixo ou resíduos domésticos no chão ou na calçada?",
    "Is there a pile of construction rubble or demolition debris on the ground?":
        "Há um monte de entulho de obra ou de demolição no chão?",
    "Is there a pile of cut tree branches or dry leaves on the ground?":
        "Há um monte de galhos cortados ou folhas secas no chão?",
    "Are there trash bags or household garbage on the ground or sidewalk?":
        "Há sacos de lixo ou lixo doméstico no chão ou na calçada?",
    "Is there a tilted, bent or damaged traffic sign?": "Há uma placa de trânsito inclinada, torta ou danificada?",
    "Is there a pile of construction materials, such as sand, gravel or stacked bricks, on the street or sidewalk?":
        "Há um monte de material de construção, como areia, brita ou tijolos empilhados, na rua ou na calçada?",
    "Is there a pile of broken bricks, demolition rubble or dumped dirt on the sidewalk, street or vacant lot?":
        "Há um monte de tijolos quebrados, entulho de demolição ou terra despejada na calçada, na rua ou em "
        "terreno baldio?",
    "Is there a pile of cut tree branches, palm leaves or dry leaves left on the sidewalk or street?":
        "Há um monte de galhos cortados, folhas de palmeira ou folhas secas deixado na calçada ou na rua?",
    "Are there garbage bags or household trash left on the ground, sidewalk or next to a pole?":
        "Há sacos de lixo ou lixo doméstico deixados no chão, na calçada ou junto a um poste?",
    "Is there a traffic sign or street name sign that is tilted, bent or damaged?":
        "Há uma placa de trânsito ou de nome de rua inclinada, torta ou danificada?",
    "Is there a pile of sand, gravel, stacked bricks or other construction materials stored on the street or "
    "sidewalk?": "Há um monte de areia, brita, tijolos empilhados ou outros materiais de construção guardados "
                 "na rua ou na calçada?",
}
# Descrições visuais do T2 (entram no prompt dos modelos de linguagem na E3), por ID de classe.
TRAD_DESCRICAO = {
    2: "Monte de resíduo de construção ou demolição despejado na calçada, na rua ou em terreno baldio: tijolos "
       "quebrados, pedaços de concreto, telhas, entulho misturado ou montes de terra.",
    3: "Monte de galhos cortados, folhas de palmeira, restos de poda ou folhas secas deixados na calçada, no "
       "meio-fio ou na rua. Plantas vivas e arbustos não estão incluídos.",
    4: "Sacos de lixo, muitas vezes de plástico preto, resíduo doméstico, caixas ou objetos descartados deixados "
       "no chão, na calçada ou junto a postes e muros, fora de uma lixeira adequada.",
    5: "Placa de trânsito ou de nome de rua num poste, inclinada, torta, danificada ou instalada em local "
       "inadequado. A caixa inclui a placa e o poste.",
    6: "Materiais de construção guardados na rua ou na calçada: montes de areia ou brita, tijolos ou blocos novos "
       "empilhados, às vezes cobertos com lona, perto de obras.",
}
SUFIXO = " Answer only yes or no."
NOTA_C5 = (r"Só as 5 classes da taxonomia C5; os prompts de água servida e de buraco na rua existem nos arquivos, "
           r"mas essas classes foram retiradas da avaliação.")


def carregar_prompts():
    textos = {}
    for t, arq in [("T0", "T0-original.yaml"), ("T1", "T1-corrigido.yaml"),
                   ("T2", "T2-descritivo.yaml"), ("T3", "T3-subtipos.yaml")]:
        dados = yaml.safe_load((PROMPTS / arq).read_text(encoding="utf-8"))
        textos[t] = {c["id"]: c for c in dados["classes"]}
    return textos


def tr(s):
    if s not in TRAD:
        raise KeyError(f"Sem tradução para {s!r}: atualize TRAD em exportar_artigo.py")
    return TRAD[s]


def prompts(textos):
    corpo = []
    for cid, nome in C5.items():
        if corpo:
            corpo.append(r"\hline")
        for i, t in enumerate(["T0", "T1", "T2", "T3"]):
            c = textos[t].get(cid)
            if c is None:
                en, pt = r"\textit{sem prompt}", r"\textit{sobra contada como entulho}" if cid == 6 else "--"
            else:
                en = "; ".join(c["deteccao"])
                pt = "; ".join(tr(f) for f in c["deteccao"])
            corpo.append([nome if i == 0 else "", t, en, pt])
    tabela(
        "prompts",
        r"Frases de detecção por classe e por texto de prompt (inglês, como enviado ao modelo, e tradução). "
        r"T0: prompts originais, sem correção; T1: frase curta corrigida; T2: frase específica, acompanhada de "
        r"uma descrição visual (Tabela~\ref{tab:prompts_descricao}); T3: vários subtipos curtos, unidos na mesma classe.",
        r">{\raggedright\arraybackslash}p{2.6cm} c >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}X",
        [r"Classe & Texto & Frase(s) de detecção (inglês) & Tradução \\"],
        corpo, tamanho=r"\footnotesize", largura=r"\textwidth",
        nota=NOTA_C5 + r" No T0, a frase de galhada mantém os erros do original (vírgula solta e ``vegetetation'').",
    )


def prompts_descricao(textos):
    corpo = [[nome, textos["T2"][cid]["descricao"], TRAD_DESCRICAO[cid]] for cid, nome in C5.items()]
    corpo = [x for par in zip(corpo, [r"\hline"] * len(corpo)) for x in par][:-1]
    tabela(
        "prompts_descricao",
        r"Descrição visual de cada classe no texto T2, enviada junto com a frase de detecção aos modelos de "
        r"linguagem (Gemini e Qwen3-VL). O Moondream 2 recebe só a frase de detecção.",
        r">{\raggedright\arraybackslash}p{2.6cm} >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}X",
        [r"Classe & Descrição (inglês) & Tradução \\"],
        corpo, tamanho=r"\footnotesize", largura=r"\textwidth",
        nota=r"As descrições foram escritas a partir de recortes do gabarito manual. " + NOTA_C5,
    )


def prompts_perguntas(textos):
    for cid in C5:  # o T3 reaproveita as perguntas do T1
        if textos["T3"][cid]["pergunta"] != textos["T1"][cid]["pergunta"]:
            raise ValueError(f"Pergunta do T3 difere do T1 na classe {cid}: ajuste a tabela de perguntas")
    corpo = []
    for cid, nome in C5.items():
        if corpo:
            corpo.append(r"\hline")
        linhas = []
        for t, rot in [("T0", "T0"), ("T1", "T1, T3"), ("T2", "T2")]:
            c = textos[t].get(cid)
            if c is None:
                continue
            en = c["pergunta"]
            base = en[:-len(SUFIXO)] if en.endswith(SUFIXO) else en
            linhas.append([rot, base + (r"$^{\dagger}$" if en.endswith(SUFIXO) else ""), tr(base)])
        for i, ln in enumerate(linhas):
            corpo.append([nome if i == 0 else ""] + ln)
    tabela(
        "prompts_perguntas",
        r"Pergunta prévia por classe e por texto (estratégia E1), em inglês e traduzida.",
        r">{\raggedright\arraybackslash}p{2.6cm} c >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}X",
        [r"Classe & Texto & Pergunta (inglês) & Tradução \\"],
        corpo, tamanho=r"\footnotesize", largura=r"\textwidth",
        nota=r"$^{\dagger}$ Seguida de ``Answer only yes or no.'' (``Responda apenas sim ou não.''). "
             r"A pergunta original (T0) não tem esse pedido. " + NOTA_C5,
    )


# ------------------------------------------------------------------ dataset

def contar_rotulos(pasta, nomes):
    obj, vazias = collections.Counter(), 0
    for n in nomes:
        arq = pasta / f"{n}.txt"
        linhas = [ln.split() for ln in arq.read_text().splitlines() if ln.strip()] if arq.exists() else []
        vazias += not linhas
        obj.update(int(ln[0]) for ln in linhas)
    return obj, vazias


def dataset():
    with open(DIVISAO, encoding="utf-8") as f:
        div = list(csv.DictReader(f))
    with open(PILOTO / "subconjunto.csv", encoding="utf-8") as f:
        pil = list(csv.DictReader(f))
    grupos = {"train": [], "val": [], "test": []}
    videos = collections.defaultdict(set)
    for r in div:
        grupos[r["split"]].append(r["nome"])
        videos[r["split"]].add(r["video"])
    colunas = []  # (imagens, vídeos, sem anotação, contagem)
    for s in ["train", "val", "test"]:
        obj, vaz = contar_rotulos(DATASET / "labels", grupos[s])
        colunas.append((len(grupos[s]), len(videos[s]), vaz, obj))
    obj, vaz = contar_rotulos(DATASET / "labels", [r["nome"] for r in div])
    colunas.append((len(div), len({r["video"] for r in div}), vaz, obj))
    obj, vaz = contar_rotulos(PILOTO / "labels", [r["quadro"] for r in pil])
    colunas.append((len(pil), len({r["video"] for r in pil}), vaz, obj))

    corpo = [["Imagens"] + [inteiro(c[0]) for c in colunas],
             ["Vídeos"] + [inteiro(c[1]) for c in colunas],
             ["Imagens sem anotação"] + [inteiro(c[2]) for c in colunas],
             r"\hline",
             r"\multicolumn{6}{l}{\textit{Objetos por classe (taxonomia C5)}} \\"]
    for cid, nome in C5.items():
        corpo.append([nome] + [inteiro(c[3][cid]) for c in colunas])
    corpo.append(r"\hline")
    corpo.append([r"\textbf{Total C5}"] + [rf"\textbf{{{inteiro(sum(c[3][k] for k in C5))}}}" for c in colunas])
    corpo.append([r"Retiradas (água servida e buraco)"] + [inteiro(c[3][0] + c[3][1]) for c in colunas])
    total_c5 = sum(colunas[3][3][k] for k in C5)
    total_7 = sum(colunas[3][3].values())
    tabela(
        "dataset",
        r"Conjunto de dados: imagens, vídeos e objetos anotados por classe em cada divisão. A divisão é por vídeo "
        r"(nenhum vídeo aparece em mais de um conjunto). O piloto é um subconjunto do dataset completo.",
        "l r r r r r",
        [r"& Treino & Validação & Teste & Total & Piloto \\"],
        corpo,
        nota=rf"Imagens 1920$\times$1080 extraídas dos vídeos, sem aumento de dados. A taxonomia C5 cobre "
             rf"{inteiro(total_c5)} dos {inteiro(total_7)} objetos anotados "
             rf"({100 * total_c5 / total_7:.0f}\%); as caixas de água servida e de buraco foram descartadas, "
             r"e as imagens que só tinham essas classes continuam no conjunto, agora sem objetos.",
    )


# ------------------------------------------------------------------ figuras

def largura_pdf_bp(arq: Path) -> float:
    m = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", arq.read_bytes())
    if not m:
        raise ValueError(f"MediaBox não encontrada em {arq}")
    x0, _, x1, _ = map(float, m.groups())
    return x1 - x0


def figuras():
    FIGURAS.mkdir(parents=True, exist_ok=True)
    for destino, origem in FIGS.items():
        shutil.copy2(origem, FIGURAS / destino)
        w = largura_pdf_bp(origem)
        cm = w / 72 * 2.54
        aviso = "" if w <= LARGURA_TEXTO_BP + 0.5 else "  ← maior que \\textwidth: use width=\\textwidth"
        print(f"  imagens/resultados/{destino}: {cm:.1f} cm de largura ({100 * w / LARGURA_TEXTO_BP:.0f}% "
              f"de \\textwidth){aviso}")


def main():
    TABELAS.mkdir(parents=True, exist_ok=True)
    resumo, por_classe = ler("etapa1_resumo.csv"), ler("etapa1_por_classe.csv")
    e2 = ler("etapa2_teste.csv")
    textos = carregar_prompts()
    print("Tabelas:")
    etapa1_resumo(resumo)
    etapa1_classes(por_classe, set(textos["T0"]))
    selecao(resumo)
    pergunta(ler("pergunta.csv"))
    externo(ler("externo_por_classe.csv"))
    etapa2(e2)
    etapa2_classes(e2)
    esforco(ler("esforco.csv"))
    criterio(ler("criterio.csv"))
    prompts(textos)
    prompts_descricao(textos)
    prompts_perguntas(textos)
    dataset()
    print("Figuras:")
    figuras()


if __name__ == "__main__":
    main()
