# Detecção de fraturas em radiografias de membros superiores com CNN

Rede neural convolucional em Python que classifica radiografias de membros superiores como "com fratura" ou "sem fratura", desenvolvida como Trabalho de Conclusão de Curso em Ciência da Computação na UNIPAC, em 2025.

O repositório tem duas versões. A **v1** é o modelo do TCC, com uma interface web. A **v2** revisita a avaliação: separa treino e teste por radiografia original, testa transfer learning e mede o desempenho em radiografias de outro hospital.

## O problema

Fraturas em braço, antebraço, punho e mão estão entre os atendimentos mais comuns em pronto-socorro. A leitura da radiografia depende de um profissional disponível, e em plantões cheios uma fratura pequena pode passar despercebida.

Um classificador automático pode funcionar como uma segunda leitura: ele sinaliza imagens suspeitas para priorizar a revisão médica. Este projeto explora essa ideia e, principalmente, o que é preciso para medir se um modelo assim funciona de verdade.

## Resumo dos resultados

| Como o modelo foi avaliado | CNN v1 (TCC) | EfficientNetB0 (v2) |
|---|---|---|
| Divisão aleatória, com vazamento de dados | 94,0% de acurácia | 99,3% de acurácia |
| Divisão por radiografia original, mesma base | 63,4% de acurácia | 72,8% de acurácia |
| Radiografias de mão de outro hospital (FracAtlas) | AUC 0,52 | AUC 0,51 |

A divisão aleatória produz números altos e falsos. Na avaliação correta, o transfer learning melhora o modelo em cerca de 9 pontos. Mesmo assim, em radiografias de outro hospital, os dois modelos acertam tanto quanto o acaso. Os detalhes estão em [Resultados](#resultados).

## Dados

### Base de treino

- **Base:** [Bone Fracture Detection using X-rays](https://www.kaggle.com/datasets/vuppalaadithyasairam/bone-fracture-detection-using-xrays), publicada no Kaggle por Vuppala Adithya Sairam.
- **Total:** 9.463 imagens JPG, em sua maioria com 224 x 224 pixels, em duas classes: `fractured` e `not fractured`.

| Pasta | Com fratura | Sem fratura | Total |
|---|---|---|---|
| `train` | 4.480 | 4.383 | 8.863 |
| `val` | 360 | 240 | 600 |

- **Aumento de dados já embutido:** as imagens são versões rotacionadas de poucas radiografias originais. Pelos nomes dos arquivos, `train` vem de 178 radiografias (112 com fratura e 66 sem) e `val` vem de 13 (9 com fratura e 4 sem).
- **Radiografias repetidas:** a v2 comparou as originais por hash perceptual e encontrou 6 pares que são a mesma radiografia com números diferentes, às vezes com contraste alterado. Um desses pares está ao mesmo tempo em `train` e em `val`. Descontados os pares, são **185 radiografias distintas**.

### Base de teste externo

- **Base:** [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012), de Abedeen, Rahman, Prottyasha, Ahmed, Chowdhury e Shatabda, licença CC BY 4.0, descrita no artigo [FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs](https://www.nature.com/articles/s41597-023-02432-4) (*Scientific Data*, 2023). São 4.083 radiografias de 3 hospitais de Bangladesh, rotuladas por região do corpo, fratura e material cirúrgico.
- **Uso neste projeto:** somente teste, nunca treino. Foram usadas as radiografias de mão e de ombro. A v2 confirmou por hash que nenhuma delas aparece na base de treino.
- **Arquivos com problema:** 28 imagens de mão e ombro estão truncadas na própria base e foram ignoradas.

As imagens das duas bases **não estão neste repositório**. Veja em [Como rodar](#como-rodar) como obtê-las.

## Abordagem

### v1 (TCC)

**Pré-processamento** (OpenCV): leitura em 3 canais, redimensionamento para 32 x 32 pixels e normalização para [0, 1]. Rótulos: `fractured` = 1, `not fractured` = 0.

**Arquitetura** (Keras, 314.690 parâmetros)

| Camada | Configuração |
|---|---|
| Entrada | 32 x 32 x 3 |
| Conv2D | 32 filtros 3 x 3, ReLU |
| MaxPooling2D | 2 x 2 |
| Conv2D | 64 filtros 3 x 3, ReLU |
| MaxPooling2D | 2 x 2 |
| Flatten | |
| Dense | 128 unidades, sem ativação (linear) |
| Dense | 2 unidades, softmax |

**Treino:** Adam (taxa de aprendizado 0,001), perda `sparse_categorical_crossentropy`, 5 épocas, lotes de 32 imagens. Divisão aleatória de `train` em 80% para treino e 20% para teste.

### v2

- **Validação cruzada por radiografia:** 5 partes com `StratifiedGroupKFold`. Todas as rotações de uma radiografia, e as radiografias repetidas, ficam na mesma parte. Cada parte tem cerca de 37 radiografias de teste.
- **Transfer learning:** EfficientNetB0 pré-treinada no ImageNet, congelada, recebe a imagem em 224 x 224 pixels e gera 1.280 características por imagem. Uma regressão logística (`C=1`, sem ajuste de hiperparâmetros) faz a classificação.
- **Comparação justa:** a arquitetura da v1 é treinada nas mesmas 5 partes. Os dois modelos também são avaliados com a divisão aleatória, só para medir o vazamento.
- **Grad-CAM:** mapas que mostram em que regiões da imagem a rede se baseia.
- **Teste externo:** os modelos treinados com a base inteira são aplicados à FracAtlas sem nenhum ajuste.

**Bibliotecas:** TensorFlow/Keras, OpenCV, NumPy, pandas, scikit-learn, Matplotlib, seaborn e Flask.

**Aplicação web:** `app.py` expõe uma API Flask que recebe a imagem, aplica o pré-processamento da v1 e devolve a classe e a probabilidade de fratura. A imagem é processada em memória e não é gravada em disco. A página `web/index.html` permite arrastar ou escolher a radiografia e mostra o resultado em relação ao limiar de 50%. A interface usa o modelo da v1.

## Resultados

### v1: teste do notebook do TCC (divisão aleatória)

| Métrica | Valor |
|---|---|
| Acurácia | 93,68% |
| Loss | 0,1630 |

| Classe | Precisão | Recall | F1 | Imagens |
|---|---|---|---|---|
| Sem fratura | 0,96 | 0,91 | 0,93 | 876 |
| Fratura | 0,92 | 0,96 | 0,94 | 897 |

Matriz de confusão (linhas = real, colunas = previsto): `[[799, 77], [35, 862]]`.

![Curvas de acurácia e loss no treino](docs/curvas_treino.png)

Esse número é otimista. Como a divisão foi aleatória sobre imagens rotacionadas, todas as 178 radiografias originais do teste também aparecem no treino, em outras rotações.

O artigo do TCC registra nove combinações de épocas (5, 10 e 20) e de percentual separado para teste (20%, 30% e 40%), com acurácias de 93% a 98%. Apenas o cenário de 5 épocas e 20% está no notebook deste repositório, e todos usaram a mesma divisão aleatória.

### v1: pasta `val`

O modelo publicado (`avaliar.py`) tem 82,67% de acurácia nas 600 imagens da pasta `val`:

| Classe | Precisão | Recall | F1 | Imagens |
|---|---|---|---|---|
| Sem fratura | 0,7615 | 0,8250 | 0,7920 | 240 |
| Fratura | 0,8765 | 0,8278 | 0,8514 | 360 |

![Matriz de confusão na pasta val](docs/matriz_confusao_val.png)

Esse número também é otimista, por outro motivo: as 600 imagens vêm de apenas 13 radiografias, que parecem ser mais fáceis que a média. Conforme a radiografia, o acerto varia de 55% a 100%. Uma das 13 também está no treino. Sem ela, a acurácia é 83,7%. A estimativa mais confiável para a arquitetura da v1 é a da validação cruzada da v2: **63,4%**.

### v2: validação cruzada por radiografia

Média ± desvio padrão nas 5 partes. Precisão, recall e F1 são da classe "com fratura".

| Divisão | Modelo | Acurácia | Precisão | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| Aleatória | CNN v1 | 0,940 ± 0,012 | 0,944 | 0,941 | 0,942 | 0,984 |
| Aleatória | EfficientNetB0 | 0,993 ± 0,001 | 0,994 | 0,993 | 0,993 | 1,000 |
| Por radiografia | CNN v1 | 0,634 ± 0,029 | 0,630 | 0,691 | 0,658 | 0,669 |
| Por radiografia | EfficientNetB0 | 0,728 ± 0,053 | 0,716 | 0,795 | 0,750 | 0,824 |

![Acurácia por divisão e modelo](docs/v2_comparacao.png)

Na divisão por radiografia, a EfficientNetB0 foi melhor que a CNN v1 em todas as 5 partes.

![Matrizes de confusão na divisão por radiografia](docs/v2_matrizes_confusao.png)

### v2: Grad-CAM

Os mapas foram gerados para 16 radiografias de teste, com um modelo que nunca as viu. As figuras não estão no repositório, porque mostram radiografias.

- A rede não se baseia nos marcadores de lado ("L", "R") nem nas etiquetas das imagens.
- Em várias fraturas óbvias, ela acerta olhando para as bordas da imagem ou para o punho, longe do ponto da fratura.
- Em uma fratura deslocada, o mapa cobre a região certa, mas a probabilidade de fratura saiu 0,00.
- Cerca de 33% da atenção cai no fundo preto, fora do corpo.

Os mapas têm resolução de 7 x 7 e a amostra é pequena, então servem como indício. Eles sugerem que a rede reconhece características gerais das imagens da base mais do que a fratura em si.

### v2: teste externo na FracAtlas

Modelos treinados com a base inteira do Kaggle, aplicados sem ajuste:

| Conjunto | Modelo | Imagens (com fratura) | AUC | Acurácia balanceada | Sensibilidade | Especificidade |
|---|---|---|---|---|---|---|
| Mão, sem material cirúrgico | CNN v1 | 1.235 (360) | 0,52 | 0,51 | 0,51 | 0,50 |
| Mão, sem material cirúrgico | EfficientNetB0 | 1.235 (360) | 0,51 | 0,49 | 0,64 | 0,34 |
| Ombro | CNN v1 | 98 (10) | 0,60 | 0,61 | 0,80 | 0,42 |
| Ombro | EfficientNetB0 | 98 (10) | 0,38 | 0,45 | 0,80 | 0,10 |
| Mão, com material cirúrgico | CNN v1 | 21 (21) | | | 0,71 | |
| Mão, com material cirúrgico | EfficientNetB0 | 21 (21) | | | 0,48 | |

Nas 1.235 radiografias de mão, os dois modelos ficam no nível do acaso (AUC 0,5). O ombro tem só 10 fraturas, pouco para concluir algo. Nas radiografias com material cirúrgico, a EfficientNetB0 detectou menos da metade das fraturas, então o metal não leva o modelo a responder "fratura".

### Teste com imagens da internet

Em 11 radiografias de membros superiores encontradas na internet (6 com fratura e 5 sem), que não estão no repositório:

| Modelo | Acertos |
|---|---|
| CNN v1 publicada (`modelo_fraturas.keras`) | 3 de 11 |
| Modelo usado na apresentação do TCC | 4 de 11 |
| EfficientNetB0 (v2, treinada com a base inteira) | 5 de 11 |

## Aprendizados e limitações

- **Vazamento de dados:** quando a base já vem aumentada, a divisão entre treino e teste precisa ser feita por radiografia original, não por arquivo. Com divisão aleatória, a v2 chegaria a 99,3%; na divisão correta, fica em 72,8%.
- **Verificar a base antes de confiar nela:** a base tinha radiografias repetidas com nomes diferentes, inclusive entre treino e validação, e a FracAtlas tem arquivos truncados. Nenhum desses problemas aparece sem uma verificação explícita.
- **Um conjunto de teste pequeno engana:** a pasta `val` indicava 82,7%, mas vinha de 13 radiografias. A validação cruzada com 185 radiografias mostrou 63,4%.
- **A demonstração também precisa de dados novos:** na apresentação do TCC, a maioria das imagens testadas na interface saiu da própria pasta de treino, e o modelo respondia com quase 100% de confiança.
- **Mudança de domínio:** um modelo que funciona na base em que foi treinado pode falhar completamente em radiografias de outro hospital. Com uma única fonte de 185 radiografias, nenhum dos dois modelos generalizou.
- **Confiança não é acerto:** os modelos erram com probabilidade alta, então o valor exibido na interface não indica se a resposta está certa.
- **Resolução e arquitetura da v1:** 32 x 32 pixels descartam detalhes finos, e a camada densa de 128 unidades ficou sem função de ativação.
- **Uso não clínico:** este é um projeto acadêmico. Os modelos não foram validados clinicamente e não devem ser usados para diagnóstico.

O histórico do trabalho e os próximos passos estão em [docs/historico-e-planejamento.md](docs/historico-e-planejamento.md).

## Como rodar

**Ambiente:** Python 3.12 (testado no Windows).

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

**Dados:** baixe a base no Kaggle e organize as pastas assim. A FracAtlas é opcional e só é usada na seção 8 do notebook da v2: baixe `FracAtlas.zip` no [figshare](https://doi.org/10.6084/m9.figshare.22363012) e extraia a pasta `FracAtlas` como `dataset/fracatlas`.

```
dataset/
├── train/
│   ├── fractured/
│   └── not fractured/
├── val/
│   ├── fractured/
│   └── not fractured/
└── fracatlas/          (opcional)
    ├── dataset.csv
    └── images/
```

Para usar outra pasta, defina a variável de ambiente `DATA_DIR`.

**Modelo pronto (v1):** baixe [`modelo_fraturas.keras`](https://github.com/thiagoraphael/deteccao-fraturas-raio-x-cnn/releases/latest/download/modelo_fraturas.keras) na página de [Releases](https://github.com/thiagoraphael/deteccao-fraturas-raio-x-cnn/releases) e salve em `modelo/`. Para usar outro arquivo, defina `MODEL_PATH`.

**Notebooks** (`pip install jupyter`):

- `notebooks/treinamento_cnn.ipynb`: treino da v1, como no TCC. O modelo é salvo em `modelo/`.
- `notebooks/v2_transfer_learning.ipynb`: validação cruzada, EfficientNetB0, Grad-CAM e testes externos. A primeira execução extrai as características em cerca de 3 minutos na CPU e guarda em `cache/`. As figuras do Grad-CAM vão para `resultados_locais/`. As duas pastas ficam fora do git.

**Avaliar a v1 na pasta `val`:**

```bash
python avaliar.py --modelo modelo/modelo_fraturas.keras --salvar-figura docs/matriz_confusao_val.png
```

**Interface web:**

```bash
python app.py
```

Acesse `http://127.0.0.1:5000`, arraste ou escolha uma radiografia e clique em Analisar. Para ativar o modo de depuração do Flask, defina `FLASK_DEBUG=1`.

## Autor

Thiago Raphael

- Site: [thiagoraphael.com.br](https://thiagoraphael.com.br)
- LinkedIn: [linkedin.com/in/thiagoraphaeljustiniano](https://www.linkedin.com/in/thiagoraphaeljustiniano)
