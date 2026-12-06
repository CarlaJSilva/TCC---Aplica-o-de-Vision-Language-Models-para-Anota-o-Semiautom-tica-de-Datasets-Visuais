#!/usr/bin/env python3
"""Divide o dataset único em treino/validação/teste agrupando por vídeo de origem.

Nenhum vídeo aparece em mais de um split. Entre `--tentativas` sorteios de vídeos, escolhe o que tem o
menor pior desvio das proporções-alvo (em número de imagens e em instâncias de cada classe).
O vídeo é o prefixo do nome antes de "_mp4-"; vídeos homônimos (sufixo __2) ficam juntos, o que é
conservador (nunca vaza).

Uso:
    uv run scripts/dividir_por_video.py dados/DS-02-dataset-unificado dados/DS-05-divisao-por-video/divisao.csv
"""
import argparse
import collections
import csv
import random
import re
from pathlib import Path

from anotacao.classes import NOMES
from anotacao.yolo import ler_pasta

SPLITS = ("train", "val", "test")


def video(nome: str) -> str:
    return re.split(r"_mp4-", nome, flags=re.I)[0]


def perfil(imagens, rotulos):
    """Contagem de imagens e de instâncias por classe de um conjunto de imagens."""
    k = collections.Counter(imagens=len(imagens))
    for n in imagens:
        k.update(f"c{b.classe}" for b in rotulos[n])
    return k


def desvio(atribuicao, por_video, rotulos, alvo):
    total = perfil(list(rotulos), rotulos)
    chaves = ["imagens"] + [f"c{c}" for c in range(len(NOMES))]
    desvios = []
    for s, frac in zip(SPLITS, alvo):
        imgs = [n for v, sp in atribuicao.items() if sp == s for n in por_video[v]]
        p = perfil(imgs, rotulos)
        desvios += [abs(p[k] / total[k] - frac) for k in chaves if total[k]]
    # pior desvio domina; a soma desempata
    return max(desvios) + 0.01 * sum(desvios)


def dividir(rotulos, alvo=(0.7, 0.15, 0.15), tentativas=3000, seed=42):
    por_video = collections.defaultdict(list)
    for n in sorted(rotulos):
        por_video[video(n)].append(n)
    videos = sorted(por_video)
    rng = random.Random(seed)
    melhor, melhor_erro = None, float("inf")
    n_img = len(rotulos)
    for _ in range(tentativas):
        rng.shuffle(videos)
        atribuicao, acum = {}, 0
        for v in videos:
            frac = acum / n_img
            atribuicao[v] = "train" if frac < alvo[0] else "val" if frac < alvo[0] + alvo[1] else "test"
            acum += len(por_video[v])
        if len(set(atribuicao.values())) < 3:
            continue
        e = desvio(atribuicao, por_video, rotulos, alvo)
        if e < melhor_erro:
            melhor, melhor_erro = dict(atribuicao), e
    return {n: melhor[video(n)] for n in rotulos}, melhor_erro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path, help="Pasta com images/ e labels/.")
    ap.add_argument("saida", type=Path, help="CSV nome,video,split.")
    ap.add_argument("--tentativas", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rotulos = ler_pasta(args.dataset / "labels")
    divisao, erro = dividir(rotulos, tentativas=args.tentativas, seed=args.seed)

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.saida, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nome", "video", "split"])
        for n in sorted(divisao):
            w.writerow([n, video(n), divisao[n]])

    # verificação e resumo
    vids = collections.defaultdict(set)
    for n, s in divisao.items():
        vids[video(n)].add(s)
    assert all(len(s) == 1 for s in vids.values()), "vídeo em mais de um split"
    total = perfil(list(rotulos), rotulos)
    print(f"desvio total: {erro:.3f} | vídeos: {len(vids)} | nenhum vídeo em mais de um split")
    print(f"{'':<25}" + "".join(f"{s:>14}" for s in SPLITS))
    linhas = [("imagens", "imagens")] + [(nome, f"c{c}") for c, nome in enumerate(NOMES)]
    for rot, k in linhas:
        cel = []
        for s in SPLITS:
            p = perfil([n for n, sp in divisao.items() if sp == s], rotulos)
            cel.append(f"{p[k]:>6} ({p[k] / total[k]:>4.0%})")
        print(f"{rot:<25}" + "".join(f"{c:>14}" for c in cel))
    sem = {s: sum(1 for n, sp in divisao.items() if sp == s and not rotulos[n]) for s in SPLITS}
    print(f"{'sem rótulo':<25}" + "".join(f"{sem[s]:>14}" for s in SPLITS))
    print(f"vídeos por split: " + ", ".join(f"{s}={sum(1 for v in vids.values() if s in v)}" for s in SPLITS))


if __name__ == "__main__":
    main()
