"""Caminhos do projeto — o ÚNICO lugar do código com nomes de pastas.

Estrutura (ver README.md na raiz):
  anotacao/      este pacote
  prompts/       textos dos prompts (T0 a T3)
  scripts/       preparação dos dados, treino do detector, relatório e figuras
  dados/         conjuntos numerados DS-01 … (imagens fora do git; ver dados/README.md)
  experimentos/  experimentos numerados <LETRA>-<NN>-<titulo> (ver experimentos/README.md)
  modelos/       pesos treinados (<código do experimento>.pt), fora do git
  artigo/        tabelas e figuras exportadas para o artigo (geradas por scripts/exportar_artigo.py)
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

SRC = RAIZ  # caminhos relativos a arquivos de prompts (ex.: "prompts/T2-descritivo.yaml") partem da raiz
PROMPTS = RAIZ / "prompts"
DADOS = RAIZ / "dados"
EXPERIMENTOS = RAIZ / "experimentos"
MODELOS = RAIZ / "modelos"
ARTIGO = RAIZ / "artigo"

# Conjuntos de dados (ver dados/00-indice.md)
DS01 = DADOS / "DS-01-roboflow-fullres"         # exportação original do Roboflow (train/valid/test)
DS02 = DADOS / "DS-02-dataset-unificado"        # 1.917 imagens sem divisão
DS02_IMAGENS, DS02_LABELS = DS02 / "images", DS02 / "labels"
DS03 = DADOS / "DS-03-piloto"                   # piloto: 100 imagens com objetos + 20 sem rótulo
DS03_IMAGENS, DS03_LABELS = DS03 / "images", DS03 / "labels"
DS04_LISTA = DADOS / "DS-04-selecao-20" / "lista.txt"   # 20 imagens do piloto para seleção de modelo
DS05 = DADOS / "DS-05-divisao-por-video"
DS05_DIVISAO = DS05 / "divisao.csv"             # nome, video, split (train/val/test)
DS05_LISTAS = DS05 / "listas"                   # treino-val.txt, teste.txt, externo-1537.txt


def ler_lista(caminho: Path) -> list[str]:
    """Nomes de imagens (sem extensão), um por linha."""
    return [l.strip() for l in Path(caminho).read_text().splitlines() if l.strip()]


def experimento(codigo: str) -> Path:
    """Pasta do experimento pelo código (ex.: 'A-09' → experimentos/A-09-gemini-T2-piloto)."""
    achados = sorted(EXPERIMENTOS.glob(f"{codigo}-*"))
    if len(achados) != 1:
        raise FileNotFoundError(f"experimento {codigo}: esperado 1 pasta, achei {[p.name for p in achados]}")
    return achados[0]


def modelo(codigo: str) -> Path:
    """Pesos treinados do experimento (modelos/<pasta do experimento>.pt)."""
    return MODELOS / f"{experimento(codigo).name}.pt"
