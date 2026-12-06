"""Arquivos de prompts (formato provisório) e seu validador.

Cada arquivo é uma variação do eixo TEXTO (T0..T3). O eixo ESTRATÉGIA (E1 pergunta→detecção,
E2 só detecção, E3 todas as classes numa chamada, E4 recortes, E5 exemplos) é escolhido na hora de
anotar, não aqui.

Formato (YAML):

    texto: T1-corrigido               # identificador do conjunto de textos (eixo "texto")
    descricao: "..."                  # o que esta variação de texto testa
    original: false                   # true = cópia fiel do pipeline original (isenta das regras de estilo)
    area_minima: 0.001                # descarta caixas menores que esta fração da imagem
    classes:
      - id: 1                         # ID do gabarito (anotacao.classes.NOMES)
        nome: buraco_na_rua
        pergunta: "Is there ...? Answer only yes or no."   # opcional: filtro antes da detecção
        aprovar_se: "yes"             # resposta que libera a detecção
        deteccao: ["pothole"]         # 1+ frases nominais curtas (várias = subtipos unidos na classe)
        descricao: "..."              # opcional: descrição visual (usada em prompts de LLM)

Uso:
    uv run validar-prompts prompts/*.yaml
"""
import re
import sys
from pathlib import Path

import yaml

from .classes import NOMES

SUFIXO_PERGUNTA = "Answer only yes or no."
MAX_PALAVRAS_DETECCAO = 12


def carregar(caminho: Path) -> dict:
    dados = yaml.safe_load(Path(caminho).read_text())
    erros = validar(dados)
    if erros:
        raise ValueError(f"{caminho}:\n  " + "\n  ".join(erros))
    return dados


def _texto_ok(rotulo: str, t, erros: list[str], estilo: bool):
    if not isinstance(t, str) or not t.strip():
        erros.append(f"{rotulo}: texto vazio ou ausente")
        return
    if not estilo:
        return
    if t != t.strip() or "  " in t:
        erros.append(f"{rotulo}: espaços sobrando em {t!r}")
    if re.search(r"\s[,.?]|,,|,\S", t):
        erros.append(f"{rotulo}: pontuação malformada em {t!r}")
    if re.search(r"\b(of|the|a|an|or|and),", t):
        erros.append(f"{rotulo}: vírgula solta após conectivo em {t!r}")


def validar(dados) -> list[str]:
    """Lista de erros (vazia = válido)."""
    erros: list[str] = []
    if not isinstance(dados, dict):
        return ["arquivo não é um mapeamento YAML"]
    if not isinstance(dados.get("texto"), str) or not dados["texto"].strip():
        erros.append("'texto' ausente")
    original = dados.get("original", False)
    if not isinstance(original, bool):
        erros.append("'original' deve ser true/false")
    area = dados.get("area_minima", 0)
    if not isinstance(area, (int, float)) or not 0 <= area < 1:
        erros.append("'area_minima' deve estar em [0, 1)")
    classes = dados.get("classes")
    if not isinstance(classes, list) or not classes:
        return erros + ["'classes' deve ser uma lista não vazia"]

    ids = [c.get("id") for c in classes if isinstance(c, dict)]
    if len(ids) != len(set(ids)):
        erros.append(f"IDs repetidos: {ids}")
    if not original and sorted(ids) != list(range(len(NOMES))):
        erros.append(f"conjunto de textos não original deve cobrir as {len(NOMES)} classes; tem {sorted(ids)}")

    for c in classes:
        if not isinstance(c, dict):
            erros.append(f"classe malformada: {c!r}")
            continue
        cid = c.get("id")
        r = f"classe {cid}"
        if not isinstance(cid, int) or not 0 <= cid < len(NOMES):
            erros.append(f"{r}: id fora de 0..{len(NOMES) - 1}")
            continue
        if c.get("nome") != NOMES[cid]:
            erros.append(f"{r}: nome {c.get('nome')!r} diferente do gabarito {NOMES[cid]!r}")
        det = c.get("deteccao")
        if not isinstance(det, list) or not det:
            erros.append(f"{r}: 'deteccao' deve ser lista não vazia")
        else:
            for t in det:
                _texto_ok(f"{r} deteccao", t, erros, not original)
                if not original and isinstance(t, str) and len(t.split()) > MAX_PALAVRAS_DETECCAO:
                    erros.append(f"{r}: deteccao com mais de {MAX_PALAVRAS_DETECCAO} palavras: {t!r}")
        if "pergunta" in c and c["pergunta"] is not None:
            _texto_ok(f"{r} pergunta", c["pergunta"], erros, not original)
            if c.get("aprovar_se") not in ("yes", "no"):
                erros.append(f"{r}: 'aprovar_se' deve ser 'yes' ou 'no'")
            if not original and isinstance(c["pergunta"], str) and not c["pergunta"].endswith(SUFIXO_PERGUNTA):
                erros.append(f"{r}: pergunta deve terminar com {SUFIXO_PERGUNTA!r}")
        if "descricao" in c and c["descricao"] is not None:
            _texto_ok(f"{r} descricao", c["descricao"], erros, not original)
    return erros


def main(argv=None):
    arquivos = argv if argv is not None else sys.argv[1:]
    if not arquivos:
        sys.exit("uso: validar-prompts arquivo.yaml [...]")
    falhou = False
    for a in arquivos:
        erros = validar(yaml.safe_load(Path(a).read_text()))
        print(f"{'OK  ' if not erros else 'ERRO'} {a}")
        for e in erros:
            print(f"     - {e}")
        falhou |= bool(erros)
    sys.exit(1 if falhou else 0)


if __name__ == "__main__":
    main()
