# Histórico e planejamento

Registro do que foi feito ao transformar o TCC em projeto de portfólio e do que está planejado para as próximas versões.

## Histórico

### TCC (2024 e 2025)

- CNN de 32 x 32 pixels treinada na base do Kaggle, com divisão aleatória de 80% para treino e 20% para teste: 93,7% de acurácia.
- Interface web em Flask para enviar uma radiografia e ver o resultado.
- Na apresentação, a maioria das imagens demonstradas vinha da própria pasta de treino.

### v1: organização para publicação (dezembro de 2026)

- Auditoria da pasta: nenhum segredo ou caminho local no código. Ficaram fora do repositório as 9.463 radiografias, os 7 modelos salvos e uma imagem de resultado da interface.
- Notebook do TCC mantido com as saídas originais, exceto duas células que exibiam uma radiografia e o array de pixels.
- Caminhos configuráveis por variáveis de ambiente, `requirements.txt` com versões testadas, `.gitignore` e `avaliar.py` para avaliar qualquer modelo na pasta `val`.
- Correções:
  - O `cv2.imwrite` falhava sem aviso com acentos no caminho, e a interface mostrava o resultado antigo.
  - Havia uma linha solta no JavaScript da página.
  - O texto escrito sobre a imagem de resultado ficava cortado.
- Escolha do modelo publicado: dos 7 modelos salvos, o do notebook foi o melhor na pasta `val` (82,7%). Ele foi publicado como asset do Release v1.0.
- Descoberta do vazamento: a base tem 9.463 imagens, mas são rotações de cerca de 191 radiografias. A divisão aleatória coloca rotações da mesma radiografia no treino e no teste.
- Testes fora da base: 3 acertos em 11 imagens da internet. As capturas do artigo mostraram que a demonstração do TCC usava imagens do treino e o modelo `modelodataset.keras`.
- Interface web refeita:
  - Arrastar e soltar, resultado com probabilidade e limiar, tema escuro e aviso de uso não clínico.
  - A API passou a devolver a probabilidade e códigos de erro HTTP, e deixou de gravar as imagens recebidas em disco.

### v2: avaliação correta e transfer learning (dezembro de 2026)

- Índice da base por radiografia original. O hash perceptual encontrou 6 pares de radiografias repetidas com números diferentes, um deles entre `train` e `val`: são 185 radiografias distintas.
- Validação cruzada em 5 partes por radiografia (`StratifiedGroupKFold`):
  - CNN v1: 63,4% de acurácia (AUC 0,67).
  - EfficientNetB0 congelada com regressão logística: 72,8% (AUC 0,82).
  - Com divisão aleatória, os mesmos modelos dariam 94,0% e 99,3%.
- Correção da v1: o número publicado antes (82,7% na pasta `val`) vinha de só 13 radiografias, uma delas também presente no treino. A estimativa confiável é 63,4%.
- Grad-CAM, com figuras fora do repositório:
  - A rede não usa os marcadores de lado.
  - Ela costuma acertar olhando para regiões longe da fratura.
  - Cerca de um terço da atenção cai no fundo preto.
- Teste externo na FracAtlas (3 hospitais de Bangladesh), com nenhuma imagem em comum com a base de treino:
  - AUC de 0,51 a 0,52 em 1.235 radiografias de mão, ou seja, o nível do acaso.
  - O material cirúrgico não leva o modelo a responder "fratura".
  - 28 arquivos estão truncados na própria FracAtlas e foram ignorados.
- Conclusão: com uma única fonte de 185 radiografias, o modelo aprende as particularidades da base, não a fratura.

## Decisões em vigor

- Nenhuma radiografia é publicada no repositório, nem em figuras como as do Grad-CAM.
- Números só entram no README se tiverem saído de código executado. Nada estimado.
- O notebook do TCC fica intacto. Cada versão nova tem seu próprio notebook.
- A interface web continua usando o modelo da v1.

## Planejamento

### v3: treinar com várias fontes

O gargalo é a quantidade e a variedade de dados, não a arquitetura.

1. **Juntar as bases** do Kaggle e da FracAtlas (e, se a licença permitir, outras bases públicas de membros superiores) num índice único, com a fonte de cada imagem.
2. **Evitar vazamento dentro da FracAtlas:** a base não informa o paciente. Agrupar por hash perceptual e tratar as imagens com várias vistas (`multiscan`) com cuidado.
3. **Avaliar deixando uma fonte de fora:** treinar com uma base e testar na outra, nos dois sentidos, além da validação cruzada por radiografia dentro de cada base.
4. **Fine-tuning da EfficientNetB0** com aumento de dados no treino (rotação, zoom, brilho, contraste). Na CPU leva horas, então o plano é rodar no Google Colab com GPU.
5. **Repetir o Grad-CAM** para ver se a atenção passa a cair sobre a fratura.

### Melhorias menores

- Exportar o melhor modelo da v2 ou da v3 para o formato `.keras` e usá-lo na interface web, com o pré-processamento em 224 x 224 pixels.
- Calibrar as probabilidades, para que a interface mostre uma confiança mais próxima do acerto real.
- Mostrar no README um exemplo de Grad-CAM, se em algum momento for decidido publicar radiografias de bases públicas.

### Divulgação

- Post no LinkedIn com a sequência de números: 94% com vazamento, 63% (v1) e 73% (v2) na avaliação correta, e o nível do acaso em outro hospital.
