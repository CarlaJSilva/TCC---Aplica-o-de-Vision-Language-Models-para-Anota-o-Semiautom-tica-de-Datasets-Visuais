#!/usr/bin/env python3
"""Desfaz a divisão train/valid/test de uma exportação YOLO do Roboflow numa pasta única.

- Remove o hash do Roboflow do nome: <quadro>.jpg / <quadro>.txt.
- Nomes de quadro repetidos que sejam imagens diferentes (vídeos homônimos) recebem sufixo __2, __3...
- Imagens com bytes idênticos são mantidas uma única vez.
- Grava <saida>/manifesto.csv (nome novo, arquivo original, split do Roboflow).

Uso:
    uv run scripts/juntar_splits.py dados/DS-01-roboflow-fullres dados/DS-02-dataset-unificado
"""
import argparse
import csv
import hashlib
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raiz", type=Path)
    ap.add_argument("saida", type=Path)
    args = ap.parse_args()

    (args.saida / "images").mkdir(parents=True, exist_ok=True)
    (args.saida / "labels").mkdir(parents=True, exist_ok=True)
    vistos_md5, usados, n_ident = set(), set(), 0
    with open(args.saida / "manifesto.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nome", "arquivo_roboflow", "split_roboflow"])
        for split in ("train", "valid", "test"):
            for img in sorted((args.raiz / split / "images").iterdir()):
                if img.name.startswith("."):
                    continue
                md5 = hashlib.md5(img.read_bytes()).hexdigest()
                if md5 in vistos_md5:
                    n_ident += 1
                    continue
                vistos_md5.add(md5)
                base = img.name.split(".rf.")[0]
                nome, k = base, 2
                while nome in usados:
                    nome, k = f"{base}__{k}", k + 1
                usados.add(nome)
                shutil.copy2(img, args.saida / "images" / f"{nome}{img.suffix}")
                shutil.copy2(args.raiz / split / "labels" / f"{img.stem}.txt", args.saida / "labels" / f"{nome}.txt")
                w.writerow([nome, img.name, split])
    shutil.copy2(args.raiz / "data.yaml", args.saida / "data_roboflow.yaml")
    print(f"{len(usados)} imagens em {args.saida} | idênticas descartadas: {n_ident}")


if __name__ == "__main__":
    main()
