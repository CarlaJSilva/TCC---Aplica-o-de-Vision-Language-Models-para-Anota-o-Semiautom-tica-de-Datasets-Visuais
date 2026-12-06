# Textos dos prompts (inglês → português)

Eixo TEXTO: T0 original original · T1 corrigido curto · T2 descritivo · T3 subtipos.
O eixo ESTRATÉGIA (E1, E2, E3, E4, E4R) é independente e descrito no artigo.

Fonte de verdade: os arquivos `.yaml` desta pasta. Esta tabela é para revisão e para o artigo.
Todas as perguntas terminam com "Answer only yes or no." (omitido abaixo, exceto no T0-original, que não tem).

## T0-original (original, sem correções — 4 classes)

| Classe | Pergunta | Detecção |
|---|---|---|
| Buraco na rua | Is there a pothole in the road? (Há um buraco na rua?) | pothole (buraco) |
| Entulho | Is there a pile of loose construction debris on the ground, such as broken bricks, rubble, broken concrete, sand or gravel? (Há um monte de entulho solto no chão, como tijolos quebrados, escombros, concreto quebrado, areia ou cascalho?) | rubble pile (monte de escombros) |
| Galhada | Is there a pile of tree branches or dry leaves? (Há um monte de galhos ou folhas secas?) | pile of, dry leaves, tree branches or cut vegetetation *(com erros originais)* |
| Lixo | Are there trash bags or household waste on the ground or sidewalk? (Há sacos de lixo ou resíduos domésticos no chão ou na calçada?) | trash on the ground (lixo no chão) |

## T1-corrigido (mesma estrutura, 7 classes)

| Classe | Pergunta | Detecção |
|---|---|---|
| Água servida | Is there a puddle of standing water on the street? (Há uma poça de água parada na rua?) | puddle of water (poça d'água) |
| Buraco na rua | Is there a pothole in the road? (Há um buraco na rua?) | pothole (buraco) |
| Entulho | Is there a pile of construction rubble or demolition debris on the ground? (Há um monte de entulho de obra ou de demolição no chão?) | pile of rubble (monte de entulho) |
| Galhada | Is there a pile of cut tree branches or dry leaves on the ground? (Há um monte de galhos cortados ou folhas secas no chão?) | pile of tree branches (monte de galhos) |
| Lixo | Are there trash bags or household garbage on the ground or sidewalk? (Há sacos de lixo ou lixo doméstico no chão ou na calçada?) | trash on the ground (lixo no chão) |
| Placa irregular | Is there a tilted, bent or damaged traffic sign? (Há uma placa de trânsito inclinada, torta ou danificada?) | traffic sign (placa de trânsito) |
| Sobra de construção | Is there a pile of construction materials, such as sand, gravel or stacked bricks, on the street or sidewalk? (Há um monte de material de construção, como areia, brita ou tijolos empilhados, na rua ou na calçada?) | pile of construction materials (monte de material de construção) |

## T2-descritivo (frase descritiva + descrição visual)

| Classe | Detecção | Descrição visual (resumo em português) |
|---|---|---|
| Água servida | puddle of muddy standing water on the street | Água suja parada ou escorrendo na via, na sarjeta ou junto ao meio-fio; poças marrons ou cinzas em ruas de terra ou asfalto. |
| Buraco na rua | pothole or hole in the road surface | Buraco, afundamento ou trecho quebrado do pavimento, em asfalto ou terra, com bordas rachadas e às vezes com água. |
| Entulho | pile of broken bricks and demolition rubble | Resíduo de obra ou demolição despejado na calçada, rua ou terreno: tijolos quebrados, pedaços de concreto, telhas, entulho misturado ou montes de terra. |
| Galhada | pile of cut tree branches and dry leaves | Monte de galhos cortados, folhas de palmeira, poda ou folhas secas na calçada, meio-fio ou rua; plantas vivas não contam. |
| Lixo | garbage bags and household trash on the ground | Sacos de lixo (muitas vezes pretos), resíduo doméstico, caixas ou objetos descartados no chão, calçada ou junto a postes e muros, fora de lixeira. |
| Placa irregular | tilted or damaged traffic sign on a pole | Placa de trânsito ou de nome de rua inclinada, torta, danificada ou mal instalada; a caixa inclui a placa e o poste. |
| Sobra de construção | pile of sand, gravel or stacked bricks for construction | Material de construção guardado na rua ou calçada: montes de areia ou brita, tijolos ou blocos empilhados, às vezes cobertos com lona, perto de obras. |

Perguntas do T2 seguem a mesma ideia da descrição (ver `T2-descritivo.yaml`).

## T3-subtipos (várias frases curtas, unidas na mesma classe; perguntas do T1-corrigido)

| Classe | Subtipos |
|---|---|
| Água servida | puddle of water (poça d'água) · muddy puddle (poça de lama) · wet patch on the road (mancha molhada na via) |
| Buraco na rua | pothole (buraco) · hole in the road (buraco na via) · broken asphalt (asfalto quebrado) |
| Entulho | pile of rubble (monte de entulho) · broken bricks (tijolos quebrados) · pile of debris (monte de detritos) · pile of dirt (monte de terra) |
| Galhada | pile of branches (monte de galhos) · dry leaves (folhas secas) · cut palm leaves (folhas de palmeira cortadas) · pile of cut vegetation (monte de poda) |
| Lixo | garbage bag (saco de lixo) · trash on the ground (lixo no chão) · litter (lixo espalhado) |
| Placa irregular | traffic sign (placa de trânsito) · street name sign (placa de nome de rua) · tilted sign (placa inclinada) |
| Sobra de construção | pile of sand (monte de areia) · pile of gravel (monte de brita) · stacked bricks (tijolos empilhados) · covered pile of materials (material coberto) |

## Pontos para a revisão

1. **Água servida × buraco**: o gabarito tem buracos cheios de água e poças sem buraco. As duas classes vão se confundir; é esperado e vira análise de erro.
2. **Entulho × sobra**: separados pela ideia de *quebrado/descartado* (entulho) × *material novo guardado* (sobra). "pile of dirt" foi para entulho porque montes de terra aparecem anotados assim.
3. **Placa irregular**: as anotações parecem incluir placas comuns inclinadas. Se o gabarito marcar qualquer placa, "traffic sign" acerta; se marcar só as irregulares, gera falsos positivos — a pergunta ("tilted, bent or damaged") é o filtro.
