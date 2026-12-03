# Detecção de fraturas em radiografias de membros superiores com CNN

Rede neural convolucional em Python que classifica radiografias de membros superiores como "com fratura" ou "sem fratura", desenvolvida como Trabalho de Conclusão de Curso em Ciência da Computação na UNIPAC, em 2025.

## O problema

Fraturas em braço, antebraço, punho e mão estão entre os atendimentos mais comuns em pronto-socorro. A leitura da radiografia depende de um profissional disponível, e em plantões cheios uma fratura pequena pode passar despercebida.

Um classificador automático pode funcionar como uma segunda leitura: ele sinaliza imagens suspeitas para priorizar a revisão médica. Este projeto explora essa ideia com uma CNN simples e uma interface web onde o usuário envia uma radiografia e recebe a classificação com o nível de confiança.

## Dados

- **Base:** [Bone Fracture Detection using X-rays](https://www.kaggle.com/datasets/vuppalaadithyasairam/bone-fracture-detection-using-xrays), publicada no Kaggle por Vuppala Adithya Sairam.
- **Total:** 9.463 imagens JPG, em sua maioria com 224 x 224 pixels, divididas em duas classes: `fractured` e `not fractured`.
- **Divisão original da base:**

| Pasta | Com fratura | Sem fratura | Total |
|---|---|---|---|
| `train` | 4.480 | 4.383 | 8.863 |
| `val` | 360 | 240 | 600 |

- **Aumento de dados já embutido:** as imagens são versões rotacionadas de poucas radiografias originais. Pelos nomes dos arquivos, `train` vem de cerca de 178 radiografias (112 com fratura e 66 sem) e `val` vem de 13 (9 com fratura e 4 sem), sem sobreposição entre as duas pastas.
- **Divisão usada no treino:** o notebook usa só a pasta `train`, dividida aleatoriamente em 80% para treino (7.090 imagens) e 20% para teste (1.773 imagens), com `random_state=42`. A pasta `val` foi usada depois, como avaliação independente (veja Resultados).

As imagens **não estão neste repositório**. Para obtê-las, baixe a base na página do Kaggle (é preciso ter uma conta) e consulte a licença de uso lá.

## Abordagem

**Pré-processamento** (OpenCV)

- Leitura em 3 canais.
- Redimensionamento para 32 x 32 pixels.
- Normalização dos pixels para o intervalo [0, 1].
- Rótulos: `fractured` = 1, `not fractured` = 0.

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

**Treino**

- Otimizador Adam, taxa de aprendizado 0,001.
- Perda `sparse_categorical_crossentropy`.
- 5 épocas, lotes de 32 imagens.

**Bibliotecas:** TensorFlow/Keras, OpenCV, NumPy, pandas, scikit-learn, Matplotlib, seaborn e Flask (interface web).

**Aplicação web:** `app.py` expõe uma API Flask que recebe a imagem, aplica o mesmo pré-processamento e devolve a classe e a probabilidade de fratura. A imagem é processada em memória e não é gravada em disco. A página `web/index.html` permite arrastar ou escolher a radiografia e mostra o resultado com a probabilidade em relação ao limiar de 50%.

## Resultados

### Teste do notebook (divisão aleatória de `train`)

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

Acurácia de validação por época: 0,7795, 0,8754, 0,9137, 0,9301 e 0,9368.

### Avaliação independente (pasta `val`)

Esse número de 93,68% é otimista. Como a divisão foi aleatória sobre imagens rotacionadas, versões da mesma radiografia caíram no treino e no teste ao mesmo tempo: as 178 radiografias originais do teste também aparecem no treino. O modelo é avaliado, em parte, em imagens que já "viu".

Para medir o desempenho em radiografias novas, o mesmo modelo foi avaliado na pasta `val`, cujas radiografias originais não aparecem no treino (`avaliar.py`):

| Métrica | Valor |
|---|---|
| Acurácia | 82,67% |

| Classe | Precisão | Recall | F1 | Imagens |
|---|---|---|---|---|
| Sem fratura | 0,7615 | 0,8250 | 0,7920 | 240 |
| Fratura | 0,8765 | 0,8278 | 0,8514 | 360 |

![Matriz de confusão na pasta val](docs/matriz_confusao_val.png)

Esse é o número mais próximo do desempenho real, com a ressalva de que as 600 imagens vêm de apenas 13 radiografias originais. A média também esconde uma variação grande: conforme a radiografia original, o modelo acerta de 55% a 100% das rotações nas imagens com fratura e de 66% a 100% nas imagens sem fratura.

### Teste com imagens da internet

Para ver como o modelo se comporta fora da base, ele foi testado em 11 radiografias de membros superiores encontradas na internet (6 com fratura e 5 sem). Essas imagens não estão no repositório.

| Modelo | Com fratura | Sem fratura | Total |
|---|---|---|---|
| Modelo publicado (`modelo_fraturas.keras`) | 3 de 6 | 0 de 5 | 3 de 11 |
| Modelo usado na apresentação do TCC | 3 de 6 | 1 de 5 | 4 de 11 |

Os dois modelos praticamente não acertam fora da base. Quase todas as imagens sem fratura foram classificadas como fratura, muitas com probabilidade acima de 85%. A amostra é pequena, mas o resultado é claro o bastante para mostrar que o modelo não generaliza para imagens de outras fontes.

### Cenários testados no TCC

O artigo do TCC registra nove combinações de épocas e de percentual separado para teste. Apenas o cenário de 5 épocas e 20% está registrado no notebook deste repositório. Os demais valores vêm do artigo, usaram a mesma divisão aleatória e, portanto, têm o mesmo vazamento descrito acima.

| Épocas | Percentual para teste | Acurácia |
|---|---|---|
| 5 | 40% | 93% |
| 10 | 40% | 96% |
| 20 | 40% | 97% |
| 5 | 30% | 93% |
| 10 | 30% | 97% |
| 20 | 30% | 98% |
| 5 | 20% | 94% |
| 10 | 20% | 94% |
| 20 | 20% | 98% |

## Aprendizados e limitações

- **Vazamento de dados:** a principal lição do projeto. Quando a base já vem aumentada, a divisão entre treino e teste precisa ser feita por radiografia original, não por arquivo. A diferença entre 93,7% e 82,7% mostra o tamanho do efeito.
- **A demonstração também precisa de dados novos:** na apresentação do TCC, a maioria das imagens testadas na interface saiu da própria pasta de treino, e o modelo respondia com quase 100% de confiança. Ao testar com imagens da internet, o desempenho caiu para 4 acertos em 11. Uma demonstração só mostra o desempenho real quando usa imagens que o modelo nunca viu.
- **Generalização:** o modelo funciona razoavelmente em imagens parecidas com as da base (82,7%), mas não em radiografias de outras fontes (3 de 11). Ele erra com probabilidade alta, então o valor exibido na interface não indica se a resposta está certa.
- **Base pequena:** cerca de 191 radiografias originais no total. As rotações aumentam o volume, mas não a variedade de pacientes, equipamentos e tipos de fratura.
- **Desbalanceamento:** o treino é equilibrado (4.480 contra 4.383), mas na pasta `val` há 360 imagens com fratura contra 240 sem, e só 4 radiografias originais sem fratura.
- **Resolução baixa:** reduzir para 32 x 32 pixels descarta detalhes finos, justamente onde estão fraturas pequenas.
- **Arquitetura simples:** a camada densa de 128 unidades ficou sem função de ativação. Próximos passos naturais são incluir ReLU, Dropout, aumento de dados no próprio treino e testar transfer learning com redes pré-treinadas em resolução maior.
- **Uso não clínico:** este é um projeto acadêmico. O modelo não foi validado clinicamente e não deve ser usado para diagnóstico.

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

**Dados:** baixe a base no Kaggle e organize as pastas assim:

```
dataset/
├── train/
│   ├── fractured/
│   └── not fractured/
└── val/
    ├── fractured/
    └── not fractured/
```

Para usar outra pasta, defina a variável de ambiente `DATA_DIR`.

**Modelo pronto:** baixe [`modelo_fraturas.keras`](https://github.com/thiagoraphael/deteccao-fraturas-raio-x-cnn/releases/latest/download/modelo_fraturas.keras) na página de [Releases](https://github.com/thiagoraphael/deteccao-fraturas-raio-x-cnn/releases) e salve em `modelo/`. Para usar outro arquivo, defina `MODEL_PATH`.

**Treinar:** abra `notebooks/treinamento_cnn.ipynb` no Jupyter (`pip install jupyter`) e execute as células. O modelo é salvo em `modelo/`.

**Avaliar na pasta `val`:**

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
