# Anotação semiautomática de conjuntos de dados visuais com Vision-Language Models

Código do artigo *Aplicação de Vision-Language Models para Anotação Semiautomática de Datasets Visuais*.

O trabalho avalia VLMs (Moondream 2, Qwen3-VL-235B-A22B Instruct e Gemini 3.8 Flash) como fonte de anotações de caixas delimitadoras para detecção de irregularidades urbanas (entulho, galhada, lixo em local inapropriado, placa irregular e sobra de construção) em imagens de Canaã dos Carajás (PA), e responde a três perguntas:

1. Quão próximas da anotação manual ficam as caixas geradas por um VLM?
2. Essas caixas podem substituir os rótulos manuais no treino de um detector (YOLO11n)?
3. Usadas como pré-anotação, elas reduzem o esforço de revisão humana (simulação)?

## Estrutura

```
anotacao/      pacote: chamada dos modelos, estratégias E1–E4R, métricas, simulação de esforço
prompts/       textos T0–T3 (YAML) e tabela de revisão (TABELA.md)
scripts/       preparação dos dados, treino/avaliação do YOLO, relatório e figuras
  exploratorios/   análises que não entram no artigo (taxonomias alternativas, conferência das imagens sem rótulo)
dados/         conjuntos de dados (imagens NÃO versionadas; ver dados/README.md)
experimentos/  saídas de cada execução (ver experimentos/README.md)
modelos/       pesos treinados (fora do git)
```

## Instalação

Requer Python 3.12 ou 3.13 e o [uv](https://docs.astral.sh/uv/).

```bash
uv sync                        # núcleo (numpy, pillow, pyyaml)
uv sync --group yolo           # treino e avaliação do YOLO11n, relatório e figuras
uv sync --group moondream      # execução local do Moondream 2
```

Para Qwen3-VL e Gemini (via [OpenRouter](https://openrouter.ai)), copie `.env.example` para `.env` e preencha `OPENROUTER_API_KEY`.

## Testar o framework com as suas imagens

As imagens do artigo não são publicadas, então o caminho principal é usar um conjunto próprio. O que **você deve fornecer**:

| O quê | Obrigatório? | Formato |
|---|---|---|
| Imagens | sim | uma pasta com arquivos `.jpg`, `.jpeg` ou `.png` (o nome do arquivo, sem extensão, identifica a imagem) |
| Classes e textos dos prompts | sim | um arquivo YAML em `prompts/` (modelo: `prompts/T2-descritivo.yaml`) e a lista de classes em `anotacao/classes.py` |
| Chave do OpenRouter | só para Qwen3-VL e Gemini | `OPENROUTER_API_KEY` no `.env` (o Moondream 2 roda local e não precisa de chave) |
| Anotação manual (gabarito) | só para avaliar, simular a revisão e treinar o YOLO | um `.txt` por imagem, com o mesmo nome, uma caixa por linha: `classe x_centro y_centro largura altura`, valores normalizados em 0–1 (formato YOLO) |
| Divisão treino/validação/teste | só para treinar o YOLO | CSV `nome,video,split`, gerado por `scripts/dividir_por_video.py` |

### 1. Defina as classes

Edite a lista `NOMES` em `anotacao/classes.py`: a posição de cada nome é o ID usado nos arquivos YOLO. Depois copie `prompts/T2-descritivo.yaml` e ajuste, para cada classe, o `id`, o `nome` (idêntico ao de `NOMES`) e os textos em inglês:

```yaml
texto: meu-texto
descricao: Prompts do meu conjunto de dados.
area_minima: 0.001          # descarta caixas menores que 0,1% da imagem
classes:
  - id: 0
    nome: minha_classe      # igual a NOMES[0]
    pergunta: "Is there a ... ? Answer only yes or no."   # usada na estratégia E1
    aprovar_se: "yes"
    deteccao: ["short noun phrase"]                       # frase de detecção (T1, T2 e T3)
    descricao: "Detailed visual description."             # enviada aos modelos de API na estratégia E3
```

Valide o arquivo (o validador exige que todas as classes de `NOMES` estejam no YAML):

```bash
uv run validar-prompts prompts/meu-texto.yaml
```

> As taxonomias `c5` e `4` de `--agrupamento` são específicas do conjunto do artigo. Com classes próprias, use o padrão (`7`, isto é, todas as classes de `NOMES`).

### 2. Anote um teste pequeno

Comece com poucas imagens e um teto de gasto para conferir o resultado antes de rodar tudo:

```bash
# Moondream 2, local (estratégias E1 e E2)
uv run --group moondream anotar --modelo moondream2 --texto prompts/meu-texto.yaml \
    --imagens minhas_imagens --saida experimentos/teste-moondream --limite 5

# Gemini ou Qwen3-VL, via API (estratégia E3: todas as classes numa chamada)
uv run anotar --modelo gemini-flash --modo conjunta --texto prompts/meu-texto.yaml \
    --imagens minhas_imagens --saida experimentos/teste-gemini --limite 5 --teto-usd 1
```

Modelos disponíveis: `moondream2`, `qwen3-vl`, `gemini-flash`. Para as estratégias E4/E4R (recortes), acrescente `--recortes 2` ao modo `conjunta`. A saída fica em `experimentos/<nome>/`: `brutos.jsonl` (respostas dos modelos) e `labels-E1/`, `labels-E2/` ou `labels-E3/` (caixas em formato YOLO). Para ver as caixas sobre as imagens:

```bash
uv run visualizar --imagens minhas_imagens --gt meu_gabarito/labels \
    --pred gemini=experimentos/teste-gemini/labels-E3 --saida visualizacoes
```

### 3. (Opcional) Avalie contra o seu gabarito

```bash
uv run avaliar --gt meu_gabarito/labels --pred experimentos/teste-gemini/labels-E3
```

Imprime precisão, recall e F1 por classe, por caixa e por imagem (IoU 0,5; use `--iou 0.3` para o limiar mais tolerante).

### 4. (Opcional) Simule o esforço de revisão

```bash
uv run python -m anotacao.esforco --gt meu_gabarito/labels --saida esforco.csv experimentos/teste-gemini
```

Calcula o tempo estimado para revisar as pré-anotações contra anotar do zero, nos três cenários de tempos por ação do artigo (principal, otimista e pessimista).

### 5. (Opcional) Treine um detector com os rótulos gerados

```bash
uv run scripts/dividir_por_video.py minhas_imagens_e_labels dados/divisao.csv   # pasta com images/ e labels/
uv run --group yolo scripts/treinar_yolo.py --divisao dados/divisao.csv --imagens minhas_imagens \
    --labels-treino experimentos/teste-gemini/labels-E3 --labels-teste meu_gabarito/labels \
    --saida experimentos/yolo-rotulos-gemini --device cpu
```

Coloque os pesos `yolo11n.pt` do COCO em `modelos/yolo11n-coco-pretreinado.pt` (ou use `--modelo`). `dividir_por_video.py` agrupa os quadros pelo prefixo do nome antes de `_mp4-`; se os seus arquivos seguem outra convenção, ajuste a função que extrai o vídeo.

## Reproduzir os experimentos do artigo

Exige o conjunto de dados original (imagens, gabarito, `divisao.csv` e listas em `dados/`; ver `dados/README.md`), disponível por solicitação à autora. Os scripts de `scripts/` (`juntar_splits.py`, `selecionar_subconjunto.py`, `dividir_por_video.py`, `treinar_yolo.py`, `avaliar_yolo.py`, `relatorio.py`, `exportar_artigo.py`) refazem, na ordem, a preparação dos dados, o treino e as tabelas e figuras. Os códigos dos experimentos (A-01 a A-09, C-01, C-02, D-01…) estão no início de `scripts/relatorio.py`.

## Observações

- Os modelos acessados por API (Qwen3-VL, Gemini) mudam de versão e de preço; as execuções do artigo usaram temperatura 0 e, no Gemini, raciocínio no nível baixo.
- Moondream 2 foi usado na revisão `2025-06-21` (`vikhyatk/moondream2`).
- O treino do YOLO usou semente 0, modo determinístico e aceleração MPS (Apple Silicon). Use `--device cpu` ou `--device 0` em outros ambientes.
- As imagens mostram pessoas e placas de veículos e não são publicadas.
