#!/usr/bin/env python3
"""Treina um YOLO11n com a divisão por vídeo e avalia no teste MANUAL.

- train/val usam os labels de `--labels-treino` (manuais ou gerados por VLM);
- test usa sempre `--labels-teste` (gabarito manual), para que todos os modelos sejam comparados no
  mesmo conjunto;
- imagem sem arquivo em `--labels-treino` entra como fundo (sem objetos) e é contada;
- aumento de dados: o padrão do Ultralytics (inclui espelhamento horizontal fliplr=0.5), só no treino.

Saídas em <saida>/: dados/ (estrutura YOLO com links para as imagens), treino/ (run do Ultralytics),
config.json e teste_por_classe.csv.

Uso:
    uv run --group yolo scripts/treinar_yolo.py --labels-treino dados/DS-02-dataset-unificado/labels \
        --saida experimentos/D-01-yolo-rotulos-manuais
"""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path

from anotacao import caminhos as C
from anotacao.classes import NOMES



def montar_dados(divisao: Path, imagens: Path, labels_treino: Path, labels_teste: Path, destino: Path) -> dict:
    if destino.exists():
        shutil.rmtree(destino)
    sem_label = {"train": 0, "val": 0}
    contagem = {"train": 0, "val": 0, "test": 0}
    with open(divisao) as f:
        for linha in csv.DictReader(f):
            nome, split = linha["nome"], linha["split"]
            img = imagens / f"{nome}.jpg"
            (destino / split / "images").mkdir(parents=True, exist_ok=True)
            (destino / split / "labels").mkdir(parents=True, exist_ok=True)
            os.symlink(img.resolve(), destino / split / "images" / img.name)
            origem = (labels_teste if split == "test" else labels_treino) / f"{nome}.txt"
            alvo = destino / split / "labels" / f"{nome}.txt"
            if origem.exists():
                shutil.copy2(origem, alvo)
            elif split == "test":
                raise FileNotFoundError(f"gabarito de teste ausente: {origem}")
            else:
                alvo.write_text("")
                sem_label[split] += 1
            contagem[split] += 1
    yaml_txt = (f"path: {destino.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
                f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NOMES)))
    (destino / "data.yaml").write_text(yaml_txt)
    return {"imagens": contagem, "sem_label_tratadas_como_fundo": sem_label}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--divisao", type=Path, default=C.DS05_DIVISAO)
    ap.add_argument("--imagens", type=Path, default=C.DS02_IMAGENS)
    ap.add_argument("--labels-treino", type=Path, required=True)
    ap.add_argument("--labels-teste", type=Path, default=C.DS02_LABELS)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--modelo", default=str(C.MODELOS / "yolo11n-coco-pretreinado.pt"))
    ap.add_argument("--epocas", type=int, default=100)
    ap.add_argument("--paciencia", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    from ultralytics import YOLO  # import tardio: só o treino precisa do grupo "yolo"

    args.saida.mkdir(parents=True, exist_ok=True)
    resumo = montar_dados(args.divisao, args.imagens, args.labels_treino, args.labels_teste, args.saida / "dados")
    config = {k: str(v) for k, v in vars(args).items()} | {"dados": resumo}
    (args.saida / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(json.dumps(resumo, ensure_ascii=False))

    modelo = YOLO(args.modelo)
    modelo.train(data=str(args.saida / "dados" / "data.yaml"), epochs=args.epocas, patience=args.paciencia,
                 imgsz=args.imgsz, batch=args.batch, seed=args.seed, deterministic=True, device=args.device,
                 project=str(args.saida.resolve()), name="treino", exist_ok=True, plots=True)

    # Pesos finais em modelos/<pasta do experimento>.pt
    destino = C.MODELOS / f"{args.saida.name}.pt"
    shutil.copy2(args.saida / "treino" / "weights" / "best.pt", destino)
    # Avaliação final no teste manual, em CPU (evita diferenças numéricas conhecidas do MPS na validação).
    melhor = YOLO(str(destino))
    r = melhor.val(data=str(args.saida / "dados" / "data.yaml"), split="test", imgsz=args.imgsz, device="cpu",
                   project=str(args.saida.resolve()), name="teste", exist_ok=True, plots=True)
    with open(args.saida / "teste_por_classe.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["classe", "precisao", "recall", "map50", "map50_95"])
        for i, c in enumerate(r.box.ap_class_index):
            w.writerow([NOMES[int(c)], f"{r.box.p[i]:.4f}", f"{r.box.r[i]:.4f}",
                        f"{r.box.ap50[i]:.4f}", f"{r.box.ap[i]:.4f}"])
        w.writerow(["total", f"{r.box.mp:.4f}", f"{r.box.mr:.4f}", f"{r.box.map50:.4f}", f"{r.box.map:.4f}"])
    print((args.saida / "teste_por_classe.csv").read_text())


if __name__ == "__main__":
    main()
