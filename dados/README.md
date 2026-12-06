# Dados

As **imagens não são publicadas**: mostram pessoas e placas de veículos de Canaã dos Carajás (PA). Para reproduzir os experimentos é preciso ter o conjunto de dados localmente (solicitação aos autores).

Estrutura esperada pelo código (`anotacao/caminhos.py`):

| Pasta | Conteúdo | Como é gerada |
|---|---|---|
| `DS-01-roboflow-fullres/` | exportação original do Roboflow (`train/valid/test`) | exportação manual |
| `DS-02-dataset-unificado/` | 1.917 imagens (`images/`, `labels/`) numa pasta só | `scripts/juntar_splits.py` |
| `DS-03-piloto/` | piloto: 100 imagens com objetos + 20 sem rótulo | `scripts/selecionar_subconjunto.py` |
| `DS-04-selecao-20/lista.txt` | 20 imagens do piloto usadas na triagem | lista versionada |
| `DS-05-divisao-por-video/` | `divisao.csv` (nome, vídeo, split) e `listas/` (`treino-val.txt`, `teste.txt`, `externo-1537.txt`) | `scripts/dividir_por_video.py` + listas versionadas |

Podem (e devem) ser versionados: `divisao.csv`, `subconjunto.csv`, `manifesto.csv`, as listas `.txt` e os rótulos `labels/*.txt`, que são pequenos e não contêm imagens.
