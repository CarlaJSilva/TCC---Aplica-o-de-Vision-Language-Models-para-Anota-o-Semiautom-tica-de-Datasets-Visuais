"""Classes do gabarito DetectaCanaã. O índice é o ID usado nos labels YOLO (ordem do data.yaml)."""

NOMES = [
    "agua_servida",
    "buraco_na_rua",
    "entulho_de_construcao",
    "galhada",
    "lixo_local_inapropriado",
    "placa_irregular",
    "sobra_de_construcao",
]

# Agrupamento final em 4 classes: água servida (0) e placa irregular (5) saem; entulho (2) e sobra (6) se juntam.
NOMES_4 = ["buraco_na_rua", "entulho_ou_sobra", "galhada", "lixo_local_inapropriado"]
PARA_4 = {1: 0, 2: 1, 6: 1, 3: 2, 4: 3}

# Taxonomia adotada no trabalho (usada no artigo): as 7 classes originais sem água servida (0) e buraco (1),
# sem mesclar nenhuma classe. Caixas de água e buraco são descartadas do gabarito e das previsões.
NOMES_C5 = ["entulho_de_construcao", "galhada", "lixo_local_inapropriado", "placa_irregular", "sobra_de_construcao"]
PARA_C5 = {2: 0, 3: 1, 4: 2, 5: 3, 6: 4}

# Registro das taxonomias: nome → (mapa de IDs originais → novos IDs, nomes)
TAXONOMIAS = {
    "7": ({i: i for i in range(len(NOMES))}, NOMES),
    "4": (PARA_4, NOMES_4),
    "c5": (PARA_C5, NOMES_C5),
}
