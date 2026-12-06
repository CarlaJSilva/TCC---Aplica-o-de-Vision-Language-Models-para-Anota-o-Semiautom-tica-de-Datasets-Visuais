#!/usr/bin/env python3
"""Pranchas de conferência das detecções do Gemini (T2 · E3) nas imagens SEM nenhuma anotação.

Nenhuma inferência: lê as previsões já gravadas e o gabarito manual.
  - piloto (120):      experimentos/A-09-gemini-T2-piloto/labels-E3     (mesma rodada das métricas do piloto)
  - treino + val:      experimentos/C-01-gemini-T2-treino-val/labels-E3 (sem as imagens do piloto)
  - teste (281):       experimentos/C-02-gemini-T2-teste/labels-E3
Cada imagem entra uma única vez (prioridade: piloto > teste > treino/val). Seleciona as imagens cujo .txt do
gabarito está vazio e lista as caixas previstas nas classes C5 (IDs originais 2, 3, 4, 5, 6).

Saídas em experimentos/B-05-imagens-sem-rotulo/:
  caixas.csv              — id, imagem, classe, x, y, w, h (YOLO normalizado), área (fração e px), origem
  pranchas/*.png          — recortes com contexto (~2,5× a caixa, 4:3, mín. 300 px), 12 por prancha, por classe

Uso:
    uv run scripts/exploratorios/conferir_sem_rotulo.py
"""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from anotacao.classes import NOMES, PARA_C5
from anotacao.yolo import ler_pasta
from anotacao import caminhos as C

IMAGENS = C.DS02_IMAGENS
SAIDA = C.experimento("B-05")
PRANCHAS = SAIDA / "pranchas"

FONTES = {
    "piloto": C.experimento("A-09") / "labels-E3",
    "teste": C.experimento("C-02") / "labels-E3",
    "treino_val": C.experimento("C-01") / "labels-E3",
}
SPLIT = {"train": "treino", "val": "val", "test": "teste"}
CURTO = {2: "Entulho", 3: "Galhada", 4: "Lixo", 5: "Placa irregular", 6: "Sobra de construção"}
ARQ_CLASSE = {2: "entulho", 3: "galhada", 4: "lixo", 5: "placa", 6: "sobra"}
COR = {2: (230, 90, 20), 3: (40, 200, 40), 4: (240, 40, 200), 5: (30, 160, 255), 6: (255, 210, 0)}

LARG, ALT = 1920, 1080
CEL_W, CEL_H, LEGENDA = 520, 390, 34      # célula 4:3 + faixa de legenda
COLS, LINHAS = 4, 3
FATOR, MIN_LADO = 2.5, 300
FONTE = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONTE_N = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def coletar():
    """[(imagem, origem, caixas C5)] para as imagens sem rótulo, sem duplicar imagens."""
    gt = ler_pasta(C.DS02_LABELS)
    sem_rotulo = {n for n, b in gt.items() if not b}
    piloto = {p.stem for p in C.DS03_LABELS.glob("*.txt")}
    with open(C.DS05_DIVISAO) as f:
        split = {r["nome"]: SPLIT[r["split"]] for r in csv.DictReader(f)}
    vistas, saida = set(), []
    for fonte, pasta in FONTES.items():
        for nome, caixas in ler_pasta(pasta).items():
            if nome in vistas:
                continue
            if fonte != "piloto" and nome in piloto:
                continue                      # piloto só pela rodada da etapa 1
            vistas.add(nome)
            if nome not in sem_rotulo:
                continue
            origem = "piloto" if nome in piloto else split[nome]
            saida.append((nome, origem, [c for c in caixas if c.classe in PARA_C5]))
    return sorted(saida), len(sem_rotulo), len(vistas)


def recorte(c):
    """Janela 4:3 em px com ~2,5× a caixa, mínimo de 300 px no menor lado, deslocada para dentro da imagem."""
    bw, bh = c.w * LARG, c.h * ALT
    w = max(bw * FATOR, bh * FATOR * 4 / 3, MIN_LADO * 4 / 3)
    h = w * 3 / 4
    if w > LARG or h > ALT:
        w, h = min(w, LARG), min(h, ALT)
    cx, cy = c.xc * LARG, c.yc * ALT
    x0 = min(max(0, cx - w / 2), LARG - w)
    y0 = min(max(0, cy - h / 2), ALT - h)
    return int(round(x0)), int(round(y0)), int(round(x0 + w)), int(round(y0 + h))


def celula(img, c, ident, fonte, fonte_n):
    x0, y0, x1, y1 = recorte(c)
    rec = img.crop((x0, y0, x1, y1))
    esc = min(CEL_W / rec.width, CEL_H / rec.height)
    rec = rec.resize((max(1, round(rec.width * esc)), max(1, round(rec.height * esc))), Image.LANCZOS)
    cel = Image.new("RGB", (CEL_W, CEL_H + LEGENDA), (25, 25, 25))
    ox, oy = (CEL_W - rec.width) // 2, (CEL_H - rec.height) // 2
    cel.paste(rec, (ox, oy))
    d = ImageDraw.Draw(cel)
    bx0, by0, bx1, by1 = c.xyxy()
    caixa = [ox + (bx0 * LARG - x0) * esc, oy + (by0 * ALT - y0) * esc,
             ox + (bx1 * LARG - x0) * esc, oy + (by1 * ALT - y0) * esc]
    d.rectangle(caixa, outline=(0, 0, 0), width=5)
    d.rectangle(caixa, outline=COR[c.classe], width=3)
    d.rectangle([0, CEL_H, CEL_W, CEL_H + LEGENDA], fill=(245, 245, 245))
    d.text((8, CEL_H + 5), f"#{ident:03d}", font=fonte_n, fill=(0, 0, 0))
    d.text((88, CEL_H + 5), CURTO[c.classe], font=fonte, fill=(0, 0, 0))
    d.text((CEL_W - 8, CEL_H + 5), f"{round(c.w * LARG)}×{round(c.h * ALT)} px", font=fonte,
           fill=(90, 90, 90), anchor="ra")
    return cel


def main():
    imagens, n_sem_rotulo, n_total = coletar()
    linhas = []
    for nome, origem, caixas in imagens:
        for c in caixas:
            linhas.append((c.classe, nome, origem, c))
    linhas.sort(key=lambda t: (t[0], t[1], t[3].xc, t[3].yc))   # por classe, depois imagem
    SAIDA.mkdir(parents=True, exist_ok=True)
    PRANCHAS.mkdir(parents=True, exist_ok=True)
    for p in PRANCHAS.glob("*.png"):
        p.unlink()

    with open(SAIDA / "caixas.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "imagem", "classe_id", "classe", "x", "y", "w", "h", "area_frac", "area_px",
                    "origem", "prancha"])
        por_classe = {}
        for i, (k, nome, origem, c) in enumerate(linhas, 1):
            por_classe.setdefault(k, []).append((i, nome, c))
            n_prancha = (len(por_classe[k]) - 1) // (COLS * LINHAS) + 1
            w.writerow([f"{i:03d}", nome, k, NOMES[k], f"{c.xc:.6f}", f"{c.yc:.6f}", f"{c.w:.6f}", f"{c.h:.6f}",
                        f"{c.w * c.h:.6f}", round(c.w * LARG * c.h * ALT), origem,
                        f"{ARQ_CLASSE[k]}_{n_prancha:02d}.png"])

    fonte, fonte_n = ImageFont.truetype(FONTE, 20), ImageFont.truetype(FONTE_N, 20)
    cache = {}
    for k, itens in por_classe.items():
        for p in range(0, len(itens), COLS * LINHAS):
            lote = itens[p:p + COLS * LINHAS]
            folha = Image.new("RGB", (COLS * CEL_W + (COLS + 1) * 6, LINHAS * (CEL_H + LEGENDA) + (LINHAS + 1) * 6),
                              (255, 255, 255))
            for j, (ident, nome, c) in enumerate(lote):
                if nome not in cache:
                    cache.clear()
                    cache[nome] = Image.open(IMAGENS / f"{nome}.jpg").convert("RGB")
                cel = celula(cache[nome], c, ident, fonte, fonte_n)
                folha.paste(cel, (6 + (j % COLS) * (CEL_W + 6), 6 + (j // COLS) * (CEL_H + LEGENDA + 6)))
            folha.save(PRANCHAS / f"{ARQ_CLASSE[k]}_{p // (COLS * LINHAS) + 1:02d}.png", optimize=True)

    com_det = sum(1 for _, _, cx in imagens if cx)
    print(f"imagens únicas: {n_total}; sem rótulo: {n_sem_rotulo}; sem rótulo com detecção C5: {com_det}")
    print(f"caixas C5: {len(linhas)} — " + ", ".join(f"{CURTO[k]}: {len(v)}" for k, v in por_classe.items()))
    for o in ("piloto", "treino", "val", "teste"):
        sel = [t for t in linhas if t[2] == o]
        print(f"  {o}: {len(sel)} caixas em {len({t[1] for t in sel})} imagens")
    if (SAIDA / "julgamento.csv").exists():
        resumir()


def wilson(k, n, z=1.96):
    """Intervalo de confiança de Wilson (95%) para a proporção k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    meia = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centro - meia, centro + meia


def resumir(tp_piloto=48, fp_piloto=60):
    """Junta caixas.csv com o julgamento visual (julgamento.csv) e grava resumo.csv."""
    with open(SAIDA / "caixas.csv") as f:
        caixas = {r["id"]: r for r in csv.DictReader(f)}
    with open(SAIDA / "julgamento.csv") as f:
        julg = {r["id"]: r["julgamento"] for r in csv.DictReader(f)}
    faltam = set(caixas) - set(julg)
    if faltam:
        print(f"julgamento incompleto: faltam {len(faltam)} caixas")
        return
    cats = ("objeto_real", "erro_vlm", "ambiguo")
    linhas = []
    for k in [*CURTO, None]:
        ids = [i for i, r in caixas.items() if k is None or int(r["classe_id"]) == k]
        cont = {c: sum(julg[i] == c for i in ids) for c in cats}
        n = len(ids)
        lo, hi = wilson(cont["objeto_real"], n)
        linhas.append(dict(classe=CURTO[k] if k is not None else "Total", caixas=n, **cont,
                           p_objeto_real=f"{cont['objeto_real'] / n:.3f}", ic95_inf=f"{lo:.3f}", ic95_sup=f"{hi:.3f}",
                           p_erro_vlm=f"{cont['erro_vlm'] / n:.3f}", p_ambiguo=f"{cont['ambiguo'] / n:.3f}"))
    with open(SAIDA / "resumo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    print("\nclasse                 n   real  erro  amb   p_real [IC95 Wilson]")
    for r in linhas:
        print(f"{r['classe']:<20} {r['caixas']:>4} {r['objeto_real']:>5} {r['erro_vlm']:>5} {r['ambiguo']:>4}"
              f"   {r['p_objeto_real']} [{r['ic95_inf']}, {r['ic95_sup']}]")
    for o in ("piloto", "treino", "val", "teste"):
        ids = [i for i, r in caixas.items() if r["origem"] == o]
        print(f"  {o}: " + ", ".join(f"{c} {sum(julg[i] == c for i in ids)}" for c in cats) + f" (de {len(ids)})")
    # precisão por caixa do Gemini no piloto (C5) contando os objeto_real como acertos
    piloto = [i for i, r in caixas.items() if r["origem"] == "piloto"]
    real = sum(julg[i] == "objeto_real" for i in piloto)
    amb = sum(julg[i] == "ambiguo" for i in piloto)
    p0 = tp_piloto / (tp_piloto + fp_piloto)
    p1 = (tp_piloto + real) / (tp_piloto + fp_piloto)
    p2 = (tp_piloto + real + amb) / (tp_piloto + fp_piloto)
    print(f"\npiloto: {len(piloto)} caixas sem rótulo — objeto_real {real}, ambíguo {amb}: ids {', '.join(piloto)}")
    print(f"precisão piloto C5: original {p0:.3f}; com objeto_real como TP {p1:.3f}; "
          f"com objeto_real+ambíguo como TP {p2:.3f}")


if __name__ == "__main__":
    main()
