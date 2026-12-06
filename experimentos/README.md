# Experimentos

Cada execução fica em `experimentos/<LETRA>-<NN>-<título>/`, com `brutos.jsonl` (respostas brutas), `execucao.json` e `labels-E*/` (caixas em formato YOLO). Os códigos usados pelo `scripts/relatorio.py` (A-01 … A-09, C-01, C-02, D-01, D-02 etc.) estão listados no dicionário no início desse script.

Versione os `labels-E*/` e os CSVs de métricas; os `brutos.jsonl` e os treinos do Ultralytics ficam fora do git (ver `.gitignore`).
