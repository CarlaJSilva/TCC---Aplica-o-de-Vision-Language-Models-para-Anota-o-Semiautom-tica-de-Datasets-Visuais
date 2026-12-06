#!/usr/bin/env python3
"""Seleciona um subconjunto equilibrado por classe de um dataset YOLO em pasta única.

- Entrada: <raiz>/{images,labels} em pasta única (saída de juntar_splits.py).
- Escolha gulosa: a cada passo, pega uma imagem que contenha a classe com menos imagens até agora,
  limitando quantas imagens vêm do mesmo vídeo.
- Copia imagens e labels para <saida>/{images,labels} e grava <saida>/subconjunto.csv.

Uso:
    uv run scripts/selecionar_subconjunto.py dados/DS-02-dataset-unificado dados/DS-03-piloto --n 100 --negativas 20
"""
import argparse
import collections
import csv
import random
import re
import shutil
from pathlib import Path

NOMES = ["agua_servida", "buraco_na_rua", "entulho_de_construcao", "galhada",
         "lixo_local_inapropriado", "placa_irregular", "sobra_de_construcao"]


def video(nome):
    return re.split(r"_mp4-", nome, flags=re.I)[0]


def carregar(raiz):
    por_quadro = {}
    for img in sorted((raiz / "images").iterdir()):
        if img.name.startswith("."):
            continue
        lab = raiz / "labels" / f"{img.stem}.txt"
        classes = {int(l.split()[0]) for l in lab.read_text().splitlines() if l.strip()}
        por_quadro[img.stem] = dict(img=img, lab=lab, video=video(img.name), classes=classes)
    return por_quadro


def selecionar(por_quadro, n, negativas, max_por_video, seed):
    """n imagens com objetos (equilibradas por classe) + `negativas` imagens sem rótulo."""
    rng = random.Random(seed)
    quadros = sorted(por_quadro)
    rng.shuffle(quadros)
    escolhidos, cont_classe, cont_video = [], collections.Counter(), collections.Counter()

    def livres(cond):
        return [q for q in quadros if q not in escolhidos and cond(por_quadro[q])
                and cont_video[por_quadro[q]["video"]] < max_por_video]

    def pegar(q):
        escolhidos.append(q)
        cont_classe.update(por_quadro[q]["classes"])
        cont_video[por_quadro[q]["video"]] += 1

    for _ in range(n):
        alvo = min(range(len(NOMES)), key=lambda c: (cont_classe[c], c))
        cand = livres(lambda r: alvo in r["classes"]) or livres(lambda r: r["classes"])
        if not cand:
            raise SystemExit("Candidatos esgotados; aumente --max-por-video.")
        pegar(cand[0])
    for _ in range(negativas):
        cand = livres(lambda r: not r["classes"])
        if not cand:
            raise SystemExit("Imagens sem rótulo esgotadas; aumente --max-por-video.")
        pegar(cand[0])
    return escolhidos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raiz", type=Path)
    ap.add_argument("saida", type=Path)
    ap.add_argument("--n", type=int, default=100, help="Imagens com objetos.")
    ap.add_argument("--negativas", type=int, default=20, help="Imagens sem rótulo.")
    ap.add_argument("--max-por-video", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    por_quadro = carregar(args.raiz)
    escolhidos = selecionar(por_quadro, args.n, args.negativas, args.max_por_video, args.seed)

    (args.saida / "images").mkdir(parents=True, exist_ok=True)
    (args.saida / "labels").mkdir(parents=True, exist_ok=True)
    inst = collections.Counter()
    with open(args.saida / "subconjunto.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quadro", "arquivo", "video", "classes"])
        for q in escolhidos:
            r = por_quadro[q]
            shutil.copy2(r["img"], args.saida / "images" / r["img"].name)
            shutil.copy2(r["lab"], args.saida / "labels" / r["lab"].name)
            for l in r["lab"].read_text().splitlines():
                if l.strip():
                    inst[int(l.split()[0])] += 1
            w.writerow([q, r["img"].name, r["video"], " ".join(map(str, sorted(r["classes"])))])
    (args.saida / "classes.txt").write_text("\n".join(NOMES) + "\n")

    imgs = collections.Counter(c for q in escolhidos for c in por_quadro[q]["classes"])
    sem = sum(not por_quadro[q]["classes"] for q in escolhidos)
    print(f"{len(escolhidos)} imagens ({len(escolhidos) - sem} com objetos, {sem} sem rótulo) "
          f"de {len({por_quadro[q]['video'] for q in escolhidos})} vídeos")
    print(f"{'classe':<25}{'imagens':>8}{'instâncias':>12}")
    for c, nome in enumerate(NOMES):
        print(f"{nome:<25}{imgs[c]:>8}{inst[c]:>12}")


if __name__ == "__main__":
    main()
