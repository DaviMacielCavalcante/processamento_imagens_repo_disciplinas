# Desenvolvimento do notebook `unet.ipynb`

Registro das verificações que deram certo durante o desenvolvimento do notebook. As decisões de projeto e as informações do dataset estão no [README.md](README.md).

Os passos 23 a 25 registram a rodada preliminar de um modelo. A seção [Experimento com três sementes](#experimento-com-três-sementes) traz os pesos e resultados do experimento atual.

## 27/11/2026

### 1. GPU

- **Teste:** `torch.cuda.is_available()` e `torch.cuda.get_device_name(0)`.
- **Resultado:** `True`, com a placa `NVIDIA GeForce RTX 4060 Ti`.
- O `device` usa a GPU quando ela existe e cai para a CPU quando não existe, para o notebook rodar em qualquer computador da equipe.

### 2. Listas de divisão

- **Teste:** `read_list` nos três arquivos de divisão.
- **Resultado:** 231 lâminas de treino, 28 de validação e 31 de teste, com os nomes limpos (por exemplo, `['SCC_33', 'BCC_101', 'BCC_122', 'IEC_15']`).
- Os três arquivos não têm linhas vazias nem espaços sobrando.

### 3. Leitura de uma máscara

- **Teste:** `io.imread(Path(MASKS_PATH) / f"{train_list[0]}.png")`, com a lâmina `SCC_33`.
- **Resultado:** formato `(763, 599, 3)`, tipo `uint8`.

### 4. Conversão de cor para classe

- **Teste:** `masks_for_classes(test_mask)` na máscara da `SCC_33`.
- **Resultado:** formato `(763, 599)`, com as classes `[0, 1, 3, 8, 10]`: fundo, queratina, derme papilar, inflamação e carcinoma espinocelular.
- Faz sentido: a `SCC_33` é uma lâmina de carcinoma espinocelular e não aparece nenhum dos outros dois cânceres (classes 9 e 11).

### 5. Conferência da conversão

A conferência faz o caminho de volta: `PALETA[classes]` reconstrói a máscara colorida a partir das classes, e o resultado é comparado com a máscara original.

- **Visual:** máscara original e reconstruída desenhadas lado a lado. As duas ficaram idênticas.
- **Numérica:** `(reconstruida == test_mask).all(axis=-1).mean()` deu **0,99997**. Os 0,003% restantes são os pixels de borda cuja cor não estava na paleta e foi trocada pela mais próxima. Este número foi calculado fora do notebook, com o mesmo código.

### 6. Carga de uma amostra de lâminas

- **Teste:** `load_images_list(train_list[:3])`, que lê as imagens e as máscaras, converte as máscaras e devolve uma lista de pares `(imagem, classes)`, com barra de progresso do `tqdm`.
- **Resultado:**
  - 3 pares;
  - no primeiro par, imagem `(763, 599, 3)` e classes `(763, 599)`;
  - classes `[0, 1, 3, 8, 10]`, as mesmas do teste da `SCC_33`. Isso confirma que a ordem dos pares segue a ordem dos nomes.

### 7. Conferência visual do par imagem–máscara

- **Teste:** a lâmina, a máscara reconstruída com `PALETA[classes]` e as duas sobrepostas (máscara com `alpha=0.4`), lado a lado, no primeiro par da amostra (`SCC_33`).
- **Resultado:** o contorno do tecido acompanha as regiões coloridas, e os buracos da lâmina caem no fundo da máscara. A máscara corresponde à imagem.

### 8. Carga dos três conjuntos

- **Teste:** `load_images_list` em `train_list`, `test_list` e `validation_list`.
- **Resultado:**
  - 231 pares de treino, 31 de teste e 28 de validação;
  - nos três conjuntos, todas as imagens têm a mesma altura e largura do seu mapa de classes (`all(img.shape[:2] == cls.shape for img, cls in ...)` deu `True` para treino, teste e validação).

### 9. Preenchimento das lâminas menores que 512

- **Teste:** `random_cut(train[200][0], train[200][1])`, com a lâmina `IEC_3` (386 × 281), que tem os dois lados menores que 512. A imagem é completada com 255 (branco do vidro) e as classes com 0 (fundo), embaixo e à direita.
- **Resultado:** imagem `(512, 512, 3)` e classes `(512, 512)`.

### 10. Sorteio da posição e recorte (teste fora da função)

- **Teste:** com a lâmina `BCC_70` (`train[175]`, 276 × 630) já preenchida, 5 sorteios de `y` e `x` com `rng.integers(0, tamanho - 512 + 1)` e o mesmo fatiamento `[y : y + 512, x : x + 512]` na imagem e nas classes.
- **Resultado:**
  - depois do preenchimento, a lâmina ficou com `(512, 630)`;
  - o `y` foi sempre 0, porque a altura é exatamente 512 e só existe uma posição vertical;
  - o `x` variou dentro da faixa possível, de 0 a 118 (saíram 50, 103, 114, 34 e 13);
  - todos os recortes saíram com `(512, 512, 3)` e `(512, 512)`.

## 28/11/2026

### 11. Recorte aleatório completo (`random_cut`)

- **Teste:** a função agora preenche, sorteia a posição com o `rng` recebido como parâmetro e recorta a imagem e as classes com a mesma fatia de `cutsize`. Foi chamada 3 vezes com a `BCC_70` (`train[175]`), e cada recorte foi desenhado com a lâmina, a máscara e a sobreposição.
- **Resultado:**
  - os três recortes saíram em posições horizontais diferentes;
  - a borda completada aparece embaixo, branca na lâmina e preta (fundo) na máscara;
  - na sobreposição, a máscara continua encaixada no tecido: os ninhos de carcinoma basocelular caem sobre as estruturas arredondadas da lâmina.

### 12. Classe do `Dataset` (estrutura e `__len__`)

- **Teste:** a classe herda de `torch.utils.data.Dataset`; o `__init__` guarda os pares, o `rng` e o `cutsize`, e o `__len__` devolve o número de pares. Criada com os pares de treino.
- **Resultado:** `len(dataset)` deu **231**.

### 13. `__getitem__` do `Dataset`

- **Teste:** `dataset[175]` (`BCC_70`). O método pega o par, passa pela `random_cut` e converte os recortes em tensores: imagem com `permute(2, 0, 1)` e `.float() / 255`; classes com `.long()`.
- **Resultado:**
  - imagem: `torch.Size([3, 512, 512])`, `torch.float32`, valores de 0,0235 a 1,0 (o 1,0 vem da borda branca completada);
  - classes: `torch.Size([512, 512])`, `torch.int64`, valores `[0, 1, 2, 3, 4, 8, 9, 10, 11]`, exatamente as classes presentes na `BCC_70`.
- As classes 10 (SCC) e 11 (IEC) numa lâmina de carcinoma basocelular vêm da própria marcação do dataset, não da conversão: esses pixels têm exatamente as cores da paleta. A `BCC_70` tem uma região de IEC (cerca de 6 mil pixels) e só 8 pixels de SCC.

### 14. Normalização ImageNet no `Dataset`

- **Teste:** no `__init__`, a média e o desvio de cada canal vêm de `smp.encoders.get_preprocessing_params("resnet34")`, no formato `(3, 1, 1)`. No `__getitem__`, depois do `/ 255`, a imagem passa por `(valor - média) / desvio`. Testado com `dataset[175]` (`BCC_70`).
- **Resultado:** imagem de **-1,93 a 2,64**, com o mesmo formato e tipo de antes; classes inalteradas.
- Os dois extremos batem com a conta:
  - o máximo vem do branco da borda no canal azul: `(1 - 0,406) / 0,225 = 2,64`;
  - o mínimo vem do valor mais escuro da lâmina (6/255 ≈ 0,0235) no canal verde: `(0,0235 - 0,456) / 0,224 = -1,93`.

### 15. `DataLoader` do treino

- **Teste:** `DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)` e o primeiro lote com `next(iter(train_loader))`.
  - `num_workers=0`: os dados já estão na memória, e com processos paralelos cada um receberia uma cópia do `rng` no mesmo estado, gerando recortes repetidos.
- **Resultado:**
  - imagens: `torch.Size([8, 3, 512, 512])`;
  - classes: `torch.Size([8, 512, 512])`;
  - `len(train_loader)` deu **29**: 28 lotes de 8 e um último de 7.

## 30/11/2026

### 16. `Dataset` de validação (lâmina inteira)

- **Decisão:** avaliar cada lâmina inteira, sem recorte nem sorteio, para a nota de validação não variar com a posição do recorte. Medido antes: a maior lâmina de validação e teste (`IEC_61`) usa 1,83 GB da GPU para passar pela U-Net.
- **Teste:** `SkinHistologyValidation(validation)[2]` (`IEC_61`, 2368 × 1855). O `__getitem__` completa cada lado até o próximo múltiplo de 32 (255 na imagem, 0 nas classes, com as mesmas faltas nas duas), aplica a mesma normalização do treino e devolve também o tamanho original.
- **Resultado:**
  - imagem: `torch.Size([3, 2368, 1856])`;
  - classes: `torch.Size([2368, 1856])`;
  - tamanho original: `(2368, 1855)`, usado depois para cortar a previsão de volta antes de calcular a nota.

### 17. `DataLoader` da validação

- **Teste:** `DataLoader(validation_dataset, batch_size=1, shuffle=False, num_workers=0)` e o primeiro lote com `next(iter(validation_loader))`. Uma lâmina por lote, porque as lâminas têm tamanhos diferentes e não podem ser empilhadas; sem embaralhar, porque a ordem não importa na avaliação.
- **Resultado:** primeiro lote com a `IEC_32` (1670 × 1273): imagem `(1, 3, 1696, 1280)`, classes `(1, 1696, 1280)` e o tamanho original como `[tensor([1670]), tensor([1273])]`; 28 lotes no total. A célula de teste foi apagada depois.

### 18. Modelo

- **Teste:** `smp.Unet("resnet34", encoder_weights="imagenet", classes=12).to(device)`. Os pesos do ImageNet (87,3 MB) foram baixados uma vez para o cache do Hugging Face e carregam depois sem internet. A rede tem 24,4 milhões de parâmetros.
- **Teste da saída:** um lote do `train_loader` passou pela rede em modo de avaliação (`model.eval()` e `torch.no_grad()`).
- **Resultado:** `torch.Size([8, 12, 512, 512])`, ou seja, 12 notas por pixel, uma por classe, para as 8 imagens do lote.

### 19. Função de perda

- **Teste:** `loss_fn(output, classes)` = `nn.CrossEntropyLoss()` + `smp.losses.DiceLoss(mode="multiclass")`, aplicada à saída da rede ainda não treinada (o lote do teste do modelo) e às classes do mesmo lote.
- **Resultado:** **3,64**. É o valor esperado para uma rede que ainda chuta: a entropia cruzada fica por volta de ln(12) ≈ 2,5, um pouco acima porque a parte não treinada da rede não dá notas iguais para todas as classes, e o Dice fica perto de 1. Serve de referência para ver a perda cair no treino.

### 20. Otimizador e passo de treino (decorar um lote)

- **Teste:** otimizador `Adam(model.parameters(), lr=0.0001)` e 20 passos de treino (`zero_grad`, previsão, perda, `backward`, `step`) sempre com o mesmo lote de 8 recortes. Se a rede não conseguir nem decorar um lote, algo está mal ligado entre dados, rede, perda e otimizador.
- **Resultado:** a perda caiu a cada passo, de **4,02 para 2,76**.
  - O primeiro valor (4,02) é maior que o 3,64 medido antes porque, em modo de treino, o BatchNorm usa as estatísticas do próprio lote, e não as médias guardadas do modo de avaliação.
  - O lote de 8 coube na GPU durante o treino: cerca de 5,5 GB em uso, de 8 GB.
- Depois deste teste, o modelo e o otimizador precisam ser recriados antes do treino de verdade, porque a rede decorou o lote.

## 03/12/2026

### 21. Lâmina com 4 canais (`BCC_3`)

- **Problema encontrado:** na primeira época completa, o `Dataset` falhou na normalização porque uma imagem chegou com 4 canais. Conferidas as 290 lâminas, só a `BCC_3` (`train[18]`) vem como RGBA, e o canal de transparência vale 255 em todos os pixels.
- **Correção:** a `load_images_list` lê as imagens com `io.imread(...)[..., :3]`, que descarta o canal extra e não muda nada nas lâminas RGB.

### 22. Uma época de treino (`train_one_epoch`)

- **Teste:** `train_one_epoch(model, train_loader, optimizer, loss_fn, device)`. A função percorre os 29 lotes, leva cada um para a GPU, faz o passo de treino e devolve a perda média da época.
- **Resultado:** a época passou pelas 231 lâminas sem erro, em **8 segundos** (3,48 lotes por segundo).

### 23. Treino de 61 épocas

- **Teste:** o modelo e o otimizador são criados juntos, no começo da célula do treino. O otimizador guarda referências aos pesos do modelo que existia quando ele foi criado. Criados juntos, o passo de treino com certeza atualiza a rede que está sendo treinada. A perda média é impressa a cada época.
- **Resultado:** a perda média caiu de **3,04** na primeira época para **0,40** na 61ª:

  | Época | 1    | 5    | 10   | 20   | 30   | 40   | 50   | 61   |
  | ----- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
  | Perda | 3,04 | 1,77 | 1,32 | 0,94 | 0,71 | 0,54 | 0,48 | 0,40 |

  - A queda é mais forte nas primeiras épocas e vai ficando mais lenta.
  - Há pequenas subidas de uma época para a outra, como de 0,92 para 0,94 entre as épocas 19 e 20, porque cada época sorteia recortes diferentes.
  - No fim, a perda ainda caía um pouco.
- O modelo treinado foi salvo em `modelo_unet_pele/`, que fica fora do Git.

### 24. Validação e teste: IoU por classe

- **Teste:** `validate(model, loader, loss_fn, device)`, escrita pelo João. A função prevê cada lâmina inteira, corta a previsão de volta ao tamanho original e soma interseção e união de cada classe em todas as lâminas do conjunto. O `test_loader` é igual ao `validation_loader`: mesma classe `SkinHistologyValidation`, lote de 1, sem embaralhar. Nenhum dos dois conjuntos foi usado no treino nem para escolher o modelo.
- **Resultado:**

  | Classe    | % dos pixels | IoU validação (28 lâminas) | IoU teste (31 lâminas) |
  | --------- | ------------ | -------------------------- | ---------------------- |
  | 0 BKG     | 58,6%        | 0,98                       | 0,98                   |
  | 1 KER     | 2,1%         | 0,72                       | 0,65                   |
  | 2 EPI     | 0,6%         | 0,58                       | 0,58                   |
  | 3 PAP     | 1,7%         | 0,45                       | 0,50                   |
  | 4 RET     | 19,9%        | 0,78                       | 0,85                   |
  | 5 HYP     | 9,3%         | 0,69                       | 0,79                   |
  | 6 GLD     | 0,4%         | 0,70                       | 0,70                   |
  | 7 FOL     | 0,2%         | 0,17                       | 0,19                   |
  | 8 INF     | 2,8%         | 0,50                       | 0,52                   |
  | 9 BCC     | 1,1%         | 0,72                       | 0,60                   |
  | 10 SCC    | 2,4%         | 0,72                       | 0,69                   |
  | 11 IEC    | 1,0%         | 0,49                       | 0,59                   |
  | **Média** |              | **0,63**                   | **0,64**               |
  | Perda     |              | 0,58                       | 0,53                   |

  - A validação e o teste dão resultados parecidos. Como nenhum dos dois foi usado no treino, os números valem como estimativa para lâminas novas.
  - A perda nos dois conjuntos (0,53 a 0,58) fica acima da perda do fim do treino (0,40), uma diferença normal entre lâminas vistas e não vistas.
  - O pior resultado é o dos folículos, a classe mais rara (0,2% dos pixels). A raridade sozinha não explica tudo: as glândulas (0,4%) chegam a 0,70.
  - A derme papilar (0,45 a 0,50) é uma faixa estreita entre a epiderme e a derme reticular. Nas classes finas, qualquer erro na borda pesa muito no IoU.
  - O fundo quase não erra (0,98): é a parte branca da lâmina, a mais fácil de separar.

### 25. Figuras: curva da perda e previsões no teste

- **Teste:** curva da perda das 61 épocas e, para três lâminas de teste (uma de cada câncer), a lâmina, a máscara real e a máscara prevista. A previsão é cortada ao tamanho original e pintada com a `PALETA`. O título mostra o IoU médio da lâmina. Tudo fica salvo em `figuras/`.
- **Resultado:**
  - `curva_perda.png`: a queda forte nas primeiras épocas e depois mais lenta, como na tabela do passo 23.
  - `predicao_BCC_10.png` (IoU médio 0,51): os dois focos de BCC aparecem no lugar certo, com contorno parecido com o real. A hipoderme e a derme reticular também batem.
  - `predicao_SCC_4.png` (IoU médio 0,41): a área de SCC e as ilhas de queratina dentro dela foram encontradas. Há confusão entre inflamação, glândulas e derme reticular, e uma pequena área marcada como IEC no topo, que não existe na máscara real.
  - `predicao_IEC_37.png` (IoU médio 0,61): a faixa de IEC ao longo da epiderme foi encontrada.
- O IoU médio de uma lâmina pesa igual todas as classes presentes nela. Por isso uma previsão que parece boa, como a da `BCC_10`, fica em 0,51: classes pequenas, como folículos e queratina, puxam a média para baixo.

### Medição preliminar: carregar o conjunto de treino

Feita fora do notebook, para planejar o próximo passo.

- **Teste:** ler as 231 lâminas de treino e converter as máscaras com a mesma conversão do notebook.
- **Resultado:**
  - cerca de **87 segundos**, a maior parte na conversão das máscaras;
  - cerca de **1,1 GB** de RAM (843 MB de imagens e 281 MB de mapas de classe);
  - todas as imagens têm a mesma altura e largura das suas máscaras.

## Experimento com três sementes

O pacote `modelo_e_imagens_trabalho_claudio.tar.gz` contém os checkpoints finais das sementes 9, 23 e 69, seus históricos de perda, a curva conjunta e as previsões de três lâminas por semente. Também inclui as figuras da rodada preliminar na raiz de `figuras/`. No pacote, as figuras do experimento atual estão em `figuras/seed9/`, `figuras/seed23/` e `figuras/seed69/`.

### Perda de treino

As perdas abaixo vêm dos arquivos `loss.json` do pacote. Cada arquivo contém 61 épocas. O gráfico mostra a queda da perda nas três rodadas, com pequenas oscilações entre épocas.

| Semente | Época 1 | Época 10 | Época 30 | Época 61 |
| --- | ---: | ---: | ---: | ---: |
| 9 | 2,6406 | 1,2616 | 0,6445 | 0,4210 |
| 23 | 3,0244 | 1,3810 | 0,7558 | 0,4397 |
| 69 | 2,5073 | 1,1556 | 0,6843 | 0,3670 |

No pacote, o gráfico está em `figuras/curvas_perda_seeds.png`.

### Avaliação na validação e no teste

Como o pacote veio sem `resultados_seeds.json`, as métricas a seguir foram recalculadas em CPU com a função `validate` do notebook, usando os pesos arquivados e as 28 lâminas de validação e 31 de teste. No ambiente sem cache do Hugging Face, a avaliação recuperou os parâmetros de normalização ImageNet da ResNet34 pelo TorchVision. A rede foi inicializada com `encoder_weights=None` nas cópias temporárias da configuração e recebeu todos os pesos treinados do checkpoint.

| Semente | mIoU validação | Perda validação | mIoU teste | Perda teste |
| --- | ---: | ---: | ---: | ---: |
| 9 | 0,588 | 0,613 | 0,608 | 0,578 |
| 23 | 0,600 | 0,571 | 0,608 | 0,550 |
| 69 | 0,632 | 0,543 | 0,651 | 0,503 |
| **Média ± desvio padrão** | 0,607 ± 0,023 | 0,576 ± 0,035 | 0,623 ± 0,025 | 0,544 ± 0,038 |

| Classe | IoU validação, média ± desvio padrão | IoU teste, média ± desvio padrão |
| --- | ---: | ---: |
| Fundo (BKG) | 0,985 ± 0,000 | 0,983 ± 0,001 |
| Queratina (KER) | 0,697 ± 0,030 | 0,645 ± 0,018 |
| Epiderme (EPI) | 0,565 ± 0,026 | 0,571 ± 0,029 |
| Derme papilar (PAP) | 0,473 ± 0,031 | 0,500 ± 0,001 |
| Derme reticular (RET) | 0,782 ± 0,013 | 0,837 ± 0,005 |
| Hipoderme (HYP) | 0,695 ± 0,014 | 0,773 ± 0,009 |
| Glândulas (GLD) | 0,607 ± 0,044 | 0,681 ± 0,015 |
| Folículos (FOL) | 0,084 ± 0,085 | 0,231 ± 0,197 |
| Inflamação (INF) | 0,527 ± 0,015 | 0,543 ± 0,017 |
| Basocelular (BCC) | 0,717 ± 0,044 | 0,585 ± 0,056 |
| Espinocelular (SCC) | 0,706 ± 0,011 | 0,647 ± 0,028 |
| Intraepidérmico (IEC) | 0,442 ± 0,054 | 0,474 ± 0,130 |

O desvio padrão é amostral, com três sementes sobre as mesmas divisões.

### Exemplos do conjunto de teste

Os valores vêm dos títulos das figuras originais. Cada linha descreve o **mIoU de uma lâmina**, calculado sobre as classes com união positiva na referência ou na previsão. A tabela anterior usa a IoU por classe acumulada em todas as lâminas.

| Lâmina | Semente 9 | Semente 23 | Semente 69 |
| --- | ---: | ---: | ---: |
| `BCC_10` | 0,60 | 0,66 | 0,55 |
| `SCC_4` | 0,37 | 0,39 | 0,41 |
| `IEC_37` | 0,54 | 0,55 | 0,53 |

Na semente 9, a imagem `BCC_10` mostra focos em ciano em regiões semelhantes nas duas máscaras. Em `SCC_4`, a previsão localiza a maior região verde, com diferenças em regiões internas e nas bordas. Em `IEC_37`, a região salmão acompanha a faixa anotada perto da borda com diferenças na largura e na continuidade. São exemplos qualitativos, uma lâmina por tipo de carcinoma.

### Próximos passos

- [ ] Medir a validação ao longo das épocas e comparar a escolha pelo mIoU com os pesos da época 61.
- [ ] Avaliar mais casos das classes menos representadas e verificar o desempenho em lâminas de outra origem.
