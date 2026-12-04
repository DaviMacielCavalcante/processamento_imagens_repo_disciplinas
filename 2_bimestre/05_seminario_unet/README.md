# Seminário – Tema 5: Segmentação semântica com U-Net

Enunciado: [pdi_cc8_2bim_seminario_cnn.pdf](pdi_cc8_2bim_seminario_cnn.pdf)

Registro das verificações feitas durante o desenvolvimento do notebook: [DESENVOLVIMENTO.md](DESENVOLVIMENTO.md)

- Entrega dos arquivos no Classroom: até 23h59 de 03/12/2026
- Apresentação: 04/12/2026, de 10 a 15 minutos

## Dataset

**Histopathology Non-Melanoma Skin Cancer Segmentation Dataset** (Universidade de Queensland)

- Página do dataset (UQ eSpace): https://espace.library.uq.edu.au/view/UQ:8be4bd0
- DOI: https://doi.org/10.14264/8be4bd0
- Artigo que descreve o dataset: Thomas, S. M.; Lefevre, J. G.; Baxter, G.; Hamilton, N. A. (2021). *Non-melanoma skin cancer segmentation for histopathology dataset*. Data in Brief. https://doi.org/10.1016/j.dib.2021.107587

### Como citar (slide de fontes)

> Thomas, S., & Hamilton, N. (2021). *Histopathology Non-Melanoma Skin Cancer Segmentation Dataset* [Data set]. The University of Queensland. https://doi.org/10.14264/8be4bd0

Montada a partir dos metadados oficiais do DOI. O registro lista Simon Thomas duas vezes como autor, o que parece erro de cadastro, por isso ele aparece só uma vez aqui.

### Conteúdo

- 290 lâminas de pele coradas com H&E: carcinoma basocelular (140), espinocelular (60) e intraepidérmico (90).
- Imagens em TIF (RGB, comprimidas em LZW) e máscaras em PNG (RGB, uma cor por classe), marcadas à mão em 12 classes. Uma exceção: a imagem da lâmina `BCC_3` vem com 4 canais (RGBA), com a transparência em 255 em todos os pixels. O canal extra não carrega informação e é descartado na leitura (`[..., :3]`). A legenda de cores está em `data/12_class_Palette.tif`.
- O notebook usa as listas fornecidas com o dataset. Nos arquivos locais, há 231 lâminas de treino (`train_files.txt`), 28 de validação (`validation_files.txt`) e 31 de teste (`test_files.txt`). Os três conjuntos têm IDs de lâmina distintos.

O notebook lê os dados de `dados/`, dentro desta pasta. É a pasta `data/` do download, renomeada e só com as partes usadas no projeto:

```text
dados/
├── 10x/
│   ├── Images/   BCC_1.tif, SCC_33.tif, ...
│   └── Masks/    BCC_1.png, SCC_33.png, ...
├── 12_class_Palette.tif
├── train_files.txt
├── validation_files.txt
└── test_files.txt
```

### Versão usada: 10x

As lâminas foram digitalizadas com aumento óptico de 10×. Os nomes das pastas indicam o fator de redução digital em relação à imagem original. A pasta `10x` reduz cada lado por um fator de 10. [Artigo do dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC8627989/)

As imagens vêm em quatro resoluções (tamanho mediano das lâminas):

| Versão | Tamanho típico (altura × largura) | Espaço em disco |
| --- | --- | --- |
| 1x (original) | 7696 × 9184 | 27 GB |
| 2x | 3848 × 4592 | 7,8 GB |
| 5x | 1539 × 1836 | 1,4 GB |
| **10x** | **769 × 918** | **393 MB** |

Usamos a **10x**:

- As máscaras contornam regiões do tecido. A versão reduzida preserva o contexto dessas regiões e diminui o custo do treino.
- A 10x treina cerca de 4 vezes mais rápido que a 5x. Uma época de treino leva cerca de 8 segundos numa RTX 4060 Ti.
- Na 10x, um recorte de 512×512 cobre cerca de 3,4 mm de tecido (1 pixel ≈ 6,7 µm). Esse contexto ajuda a distinguir os três tipos de carcinoma.

As pastas `1x`, `2x`, `5x` e `MarginData` não são usadas e podem ser apagadas para liberar espaço.

### Classes

Cada cor da máscara vira um número de classe antes do treino. O fundo vem primeiro, seguido pelas camadas da pele, outras estruturas e os três carcinomas. As porcentagens foram conferidas sobre os 360.954.081 pixels das 290 máscaras 10x, atribuindo a cada pixel a cor mais próxima da paleta, como no notebook.

| Nº | Classe | Sigla | Cor (RGB) | % dos pixels |
| --- | --- | --- | --- | --- |
| 0 | Fundo | BKG | 0, 0, 0 | 58,6% |
| 1 | Queratina | KER | 248, 123, 168 | 2,1% |
| 2 | Epiderme | EPI | 73, 0, 106 | 0,6% |
| 3 | Derme papilar | PAP | 236, 85, 157 | 1,7% |
| 4 | Derme reticular | RET | 181, 9, 130 | 19,8% |
| 5 | Hipoderme | HYP | 254, 246, 242 | 9,3% |
| 6 | Glândulas | GLD | 108, 0, 115 | 0,4% |
| 7 | Folículos pilosos | FOL | 216, 47, 148 | 0,2% |
| 8 | Inflamação | INF | 145, 1, 122 | 2,8% |
| 9 | Carcinoma basocelular | BCC | 127, 255, 255 | 1,1% |
| 10 | Carcinoma espinocelular | SCC | 127, 255, 142 | 2,4% |
| 11 | Carcinoma intraepidérmico | IEC | 255, 127, 127 | 1,0% |

- **De onde vêm as cores:** contando os pixels das 290 máscaras 10x, só 12 cores somam 99,99% do total. A cor exata de cada classe foi lida no pixel central de cada quadrado da legenda (`data/12_class_Palette.tif`, imagem RGBA). As 12 cores da legenda batem exatamente com as 12 cores dominantes das máscaras. Para conferir: na legenda, os quadrados da coluna da esquerda estão na coluna 65 e os da direita na 282, nas linhas 57, 142, 231, 324, 420 e 512, de cima para baixo.
- **Cores fora da legenda:** as máscaras têm cerca de 3.200 outras cores, que somam só 0,01% dos pixels. São sobras das bordas, criadas quando as máscaras foram reduzidas. Na conversão, cada uma vira a cor da legenda mais próxima.
- **Desbalanceamento:** o fundo ocupa 59% dos pixels e os folículos só 0,2%. É por isso que a perda usa Dice junto com a entropia cruzada.

## Licença

**Permitted reuse with commercial use restriction**: https://guides.library.uq.edu.au/research-and-teaching-staff/data-deposit-checklist/license-reuse-noncommercial#s-lg-box-wrapper-25741028

- Uso permitido apenas para fins não comerciais.
- É obrigatório citar o dataset com a citação completa que aparece na página do UQ eSpace. Ela vai no slide de fontes.
- A licença não trata de redistribuição. Não subir o dataset no Classroom nem no GitHub: enviar só o código, a indicação de onde baixar e as imagens de resultado.
- O download tem mais de 10 GB. Extrair **fora do repositório** e copiar para `dados/` só o que o notebook usa (estrutura em [Conteúdo](#conteúdo)). A pasta `dados/` está no `.gitignore` e não vai para o git.

## Dependências

| Pacote | Para quê |
| --- | --- |
| `torch` e `torchvision` | Criar e treinar a U-Net. |
| `segmentation-models-pytorch` | U-Net pronta, com o encoder já pré-treinado no ImageNet. Com só 290 lâminas, isso faz bastante diferença. |
| `scikit-image` | Ler as imagens TIF e as máscaras PNG. Traz `numpy` e `pillow` junto. |
| `imagecodecs` | Descompactar os TIF, que estão comprimidos em LZW. Sem ele, o `scikit-image` não consegue abri-los. |
| `matplotlib` | Mostrar lado a lado a lâmina, a máscara real e a máscara prevista. |
| `ipykernel` | Rodar os notebooks no VS Code usando o ambiente do uv. |
| `optuna` | Buscar automaticamente os melhores hiperparâmetros de treino. Não é usado no notebook final; ver [Trabalho futuro](#trabalho-futuro-otimização-dos-hiperparâmetros-optuna). |
| `plotly` | Gerar os gráficos do Optuna (histórico das tentativas e importância de cada hiperparâmetro). Também ficou para o trabalho futuro. |
| `tqdm` | Barra de progresso nos laços demorados, como a carga das lâminas. |
| `ipywidgets` | Permite ao `tqdm.auto` desenhar a barra gráfica dentro do notebook. |

Todas já estão no `pyproject.toml` da raiz do repositório. Para instalar, na raiz:

```bash
uv sync
```

O download tem alguns GB, porque o `torch` vem com as bibliotecas da GPU.

## Arquitetura

U-Net do `segmentation-models-pytorch` com encoder ResNet34 pré-treinado no ImageNet.

Caminho de um recorte pela rede. Cada caixa mostra o tamanho da imagem (altura × largura) e o número de canais (filtros):

```text
 DESCIDA (encoder: ResNet34)                     SUBIDA (decoder)

 entrada 512×512 · 3 (RGB)                       saída 512×512 · 12 classes
       │                                                 ▲
       ▼                                           512×512 · 16
 256×256 · 64   ─────────── ponte ───────────►   256×256 · 32
       ▼                                                 ▲
 128×128 · 64   ─────────── ponte ───────────►   128×128 · 64
       ▼                                                 ▲
  64×64 · 128   ─────────── ponte ───────────►    64×64 · 128
       ▼                                                 ▲
  32×32 · 256   ─────────── ponte ───────────►    32×32 · 256
       ▼                                                 ▲
  16×16 · 512   ───────────── fundo ─────────────────────┘
```

Na descida, a imagem encolhe pela metade a cada nível e o número de filtros cresce. Na subida acontece o contrário. As pontes (skip connections) levam os detalhes de cada nível direto para o lado oposto.

### Escolhas

- **Entrada em recortes de 512×512 da versão 10x.** As lâminas têm tamanhos diferentes, e cada lote de treino precisa de imagens do mesmo tamanho. Lâminas com menos de 512 pixels de lado são completadas com fundo (classe 0). O lado do recorte precisa ser múltiplo de 32, porque a imagem é dividida por 2 cinco vezes.
- **Encoder pré-treinado.** Os pesos do ImageNet fornecem filtros iniciais de bordas e texturas. A configuração de treino usada coube em uma GPU de 8 GB.
- **Saída com 12 canais de logits**, um por classe, incluindo o fundo. Cada pixel recebe a classe com a nota mais alta.
- **Entropia cruzada + Dice.** A primeira compara as classes pixel a pixel. O segundo dá ao treino um sinal de sobreposição por classe. Detalhes e fontes em [Justificativas e fontes](#justificativas-e-fontes).
- **Métrica: IoU por classe**, para mostrar o acerto em cada tecido em vez de um número geral que esconde os erros nas classes pequenas.

### Diferenças em relação à U-Net original (Ronneberger et al., 2015)

- O original aprendia tudo do zero. Aqui o encoder já vem pré-treinado.
- No original, a saída era menor que a entrada (572 → 388 pixels). Aqui ela sai do mesmo tamanho.
- O original subia com convolução transposta. Aqui sobe com interpolação seguida de convolução.
- Aqui há 5 reduções de tamanho, contra 4 no original.

## Treino e resultados

| Item | Valor |
| --- | --- |
| Otimizador | Adam, taxa de aprendizado 1e-4 |
| Lote | Até 8 recortes de 512×512. A cada época, o carregador embaralha as 231 lâminas e sorteia um recorte de cada uma (29 lotes). |
| Sementes | 9, 23 e 69. Cada uma inicializa uma nova U-Net e um novo otimizador. |
| Épocas | 61 por semente. Os pesos salvos são os da última época de cada rodada. |

- **Avaliação na lâmina inteira.** Cada imagem 10x é preenchida até múltiplos de 32 e passa inteira pela rede. Os logits e a máscara são recortados de volta antes de medir a perda e a IoU. Para cada classe, a IoU divide a interseção pela união acumuladas sobre todas as lâminas do conjunto. O mIoU é a média das classes com união positiva, incluindo o fundo quando presente. A perda é a média por lâmina.
- **Validação e teste após o treino.** Os pesos finais são definidos pelo número fixo de épocas. As três rodadas usam a mesma divisão de lâminas, e o desvio entre sementes descreve a variação observada nesse protocolo.

Os três modelos arquivados foram reavaliados nas mesmas divisões. Os valores abaixo são média ± desvio padrão amostral das três sementes.

| Conjunto | Lâminas | mIoU | Perda |
| --- | ---: | ---: | ---: |
| Validação | 28 | 0,607 ± 0,023 | 0,576 ± 0,035 |
| Teste | 31 | 0,623 ± 0,025 | 0,544 ± 0,038 |

No teste, o fundo teve IoU de 0,983 ± 0,001 e a derme reticular de 0,837 ± 0,005. Entre os carcinomas, os valores foram 0,585 ± 0,056 para BCC, 0,647 ± 0,028 para SCC e 0,474 ± 0,130 para IEC. Folículos obtiveram 0,231 ± 0,197.

As sementes 9 e 23 arredondam para o mesmo mIoU no teste (0,608). Na classe de folículos, obtiveram 0,347 e 0,004, respectivamente.

A [tabela completa e a origem das métricas](DESENVOLVIMENTO.md#experimento-com-três-sementes) estão no registro de desenvolvimento. O pacote de resultados traz a curva das três sementes e os exemplos de previsão de BCC_10, SCC_4 e IEC_37.

## Justificativas e fontes

### Função de perda: entropia cruzada + Dice

```python
cross_entropy = nn.CrossEntropyLoss()
dice = smp.losses.DiceLoss(mode="multiclass")
perda = cross_entropy(saida, classes) + dice(saida, classes)
```

Por que essa combinação:

- **Sobreposição e classificação por pixel.** A entropia cruzada dá um sinal pixel a pixel, em um conjunto no qual o fundo ocupa 58,6% dos pixels. O Dice multiclasse acrescenta uma medida normalizada de sobreposição por classe.
- **Não tem parâmetros extras para ajustar.** As alternativas que também atacam o desbalanceamento acrescentam escolhas (pesos, γ, α e β).
- **É a perda padrão da nnU-Net**, referência em segmentação médica: L_total = L_dice + L_CE (Isensee et al.).
- **Relação com a métrica.** Para um mesmo par de máscaras binárias, Dice = 2·IoU / (1 + IoU). A perda usa predições contínuas durante o treino, e a IoU do relatório usa as classes após o `argmax`.

Alternativas consideradas:

| Perda | Por que não foi a escolhida |
| --- | --- |
| Entropia cruzada sozinha | Dominada pelo fundo; as classes pequenas ficam em segundo plano. |
| Entropia cruzada com pesos por classe | Os pesos precisam ser escolhidos. Com os folículos em 0,2% dos pixels, o peso deles fica enorme e o treino oscila. |
| Focal | Acrescenta o parâmetro γ, que precisaria ser ajustado. |
| Dice ou Jaccard (IoU) sozinhos | Instáveis, principalmente no começo do treino. |
| Lovász | Otimiza a IoU diretamente, mas converge devagar desde o início; costuma ser usada para refinar uma rede já treinada. |
| Tversky | Acrescenta dois parâmetros (α e β) para pesar falsos positivos e falsos negativos. |

### Funções de ativação

Não houve escolha a fazer: as ativações vêm da arquitetura, e foram conferidas dentro do modelo criado.

| Onde | Ativação | Por quê |
| --- | --- | --- |
| Descida (ResNet34) | ReLU | Os pesos pré-treinados foram aprendidos com ReLU; trocar a ativação invalidaria o pré-treino. |
| Subida (decoder) | ReLU | Padrão da biblioteca e da U-Net original. |
| Saída | nenhuma (notas cruas, os *logits*) | A softmax é aplicada **dentro** das perdas. |

- **A softmax não fica no modelo** (o padrão do `smp.Unet` é `activation=None`) porque a `nn.CrossEntropyLoss` espera as notas não normalizadas e aplica a softmax por conta própria, junto com o logaritmo, o que evita problemas numéricos. O `DiceLoss` faz o mesmo com `from_logits=True`. Uma softmax no modelo seria aplicada duas vezes e pioraria o treino sem dar erro.
- **Na previsão**, a classe de cada pixel é o `argmax` das 12 notas. A softmax só é necessária para mostrar probabilidades, como num mapa de confiança da rede.

### Fontes

- Ronneberger, O.; Fischer, P.; Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI. <https://arxiv.org/abs/1505.04597>
  - ReLU: cada bloco tem duas convoluções 3×3, "each followed by a rectified linear unit (ReLU)".
  - Softmax com entropia cruzada: "pixel-wise soft-max over the final feature map combined with the cross entropy loss function".
- Isensee, F. et al. (2018). *nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation*. <https://arxiv.org/abs/1809.10486>
  - Perda de treino definida como L_total = L_dice + L_CE. A versão publicada é Isensee, F. et al. (2021), *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods.
- Documentação do PyTorch, `nn.CrossEntropyLoss`: a entrada são as notas não normalizadas de cada classe. <https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html>
- Documentação do `segmentation-models-pytorch`: `DiceLoss` (parâmetros `mode` e `from_logits`) e o padrão `activation=None` do `Unet`. <https://smp.readthedocs.io/en/latest/>

Não encontramos qual perda os autores do dataset (Thomas et al., 2021) usaram.

## Salvar e carregar a rede treinada

Execute o [notebook](unet.ipynb) de cima para baixo com o kernel na pasta do seminário. `TRAIN = True` treina os três modelos. Para a demonstração, extraia só as pastas dos modelos na pasta do seminário e defina `TRAIN = False` na célula de configuração.

```bash
tar -xzf modelo_e_imagens_trabalho_claudio.tar.gz \
  modelo_unet_pele_seed9/ modelo_unet_pele_seed23/ modelo_unet_pele_seed69/
```

Cada pasta guarda a configuração (`config.json`), os pesos (`model.safetensors`) e as 61 perdas de treino (`loss.json`). Com `TRAIN = False`, o notebook carrega os três modelos, lê as listas e imagens em `dados/`, avalia validação e teste, gera as figuras e grava `resultados_seeds.json`.

- O notebook seleciona a GPU quando há CUDA e usa a CPU nas demais máquinas.
- A implementação atual consulta a configuração e a normalização ImageNet da ResNet34. Na primeira execução em uma máquina sem cache, prepare a demonstração com acesso ao Hugging Face.
- Os pesos ficam fora do Git. O pacote de resultados contém os três modelos e as figuras.

## Trabalho futuro: otimização dos hiperparâmetros (Optuna)

Planejado, mas não feito: não houve tempo antes da entrega. O treino usou valores fixos (Adam com taxa de aprendizado 1e-4 e lote de 8). O plano fica registrado como próximo passo.

Mesma abordagem do projeto [`autotuning_cnn`](https://github.com/DaviMacielCavalcante/autotuning_cnn): 20 tentativas com `TPESampler` + `MedianPruner` e objetivo `min(val_loss)`.

Diferença em relação ao projeto anterior, que usava Keras: em PyTorch, a poda das tentativas ruins vai direto no laço de treino, sem callback.

```python
for epoch in range(epochs):
    treinar_uma_epoca(...)
    val_loss = avaliar(...)
    trial.report(val_loss, epoch)
    if trial.should_prune():
        raise optuna.TrialPruned()
```

Entre uma tentativa e outra, liberar a GPU com `del model` e `torch.cuda.empty_cache()`, que faz o papel do `keras.backend.clear_session()`.

### Espaço de busca

| Hiperparâmetro | Valores |
| --- | --- |
| `learning_rate` | 1e-4 a 3e-3 (escala log) |
| `weight_decay` | 1e-6 a 1e-3 (escala log) |
| `batch_size` | 4, 8 ou 16, o que couber na GPU |
| `decoder_use_norm` | `batchnorm` ou `layernorm` |
| `decoder_attention_type` | nenhuma ou `scse` |

### Cuidados (lições do `autotuning_cnn`)

- **Embaralhar os recortes,** para evitar o esquecimento catastrófico do projeto anterior (§30i do `APRENDIZADO.md`). O `DataLoader` do treino já usa `shuffle=True`.
- **BatchNorm com batch pequeno.** O lote de 8 recortes de 512×512 coube na GPU de 8 GB, mas é pequeno para o BatchNorm, que fica instável (§25). Por isso o batch e o tipo de normalização estão no espaço de busca.
- **Não ajustar o peso entre entropia cruzada e Dice.** Se a composição da loss mudar entre tentativas, o `val_loss` deixa de ser comparável.
- **Comparação justa.** U-Net padrão contra a vencedora do Optuna, 3 execuções de cada, com o mesmo critério de parada (§31 e §30b).
- **Separar por lâmina.** Recortes da mesma lâmina nunca podem cair no treino e na validação ao mesmo tempo, senão o resultado sai inflado. Usar a divisão que vem com o dataset, que já é por lâmina.
- **Ordem.** A U-Net padrão já está treinada e salva. O Optuna viria depois, com as imagens reduzidas e poucas épocas por tentativa.
