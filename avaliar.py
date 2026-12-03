"""Avalia um modelo treinado na pasta de validação da base (dataset/val).

As imagens de dataset/val vêm de radiografias originais que não aparecem em
dataset/train, então esta avaliação não sofre o vazamento de dados da divisão
aleatória feita no notebook.

Uso:
    python avaliar.py --modelo modelo/modelo_fraturas.keras
    python avaliar.py --modelo modelo/outro.keras --dados dataset/val --salvar-figura docs/matriz_confusao_val.png
"""
import argparse
import os

import cv2
import numpy as np
from keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

LABELS = {"not fractured": 0, "fractured": 1}  # mesma codificação do notebook
IMG_SIZE = (32, 32)


def carregar_imagens(pasta):
    x, y = [], []
    for nome_classe, rotulo in LABELS.items():
        dir_classe = os.path.join(pasta, nome_classe)
        for arquivo in sorted(os.listdir(dir_classe)):
            # np.fromfile + imdecode em vez de cv2.imread, que falha no Windows com acentos no caminho
            img = cv2.imdecode(np.fromfile(os.path.join(dir_classe, arquivo), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"Aviso: não foi possível ler {os.path.join(dir_classe, arquivo)}; arquivo ignorado")
                continue
            x.append(cv2.resize(img, IMG_SIZE) / 255.0)
            y.append(rotulo)
    return np.array(x), np.array(y)


def salvar_matriz(cm, caminho):
    import matplotlib.pyplot as plt
    import seaborn as sns

    nomes = ["Sem fratura", "Fratura"]
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=nomes, yticklabels=nomes, cbar=False)
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    print(f"Matriz de confusão salva em {caminho}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default=os.environ.get("MODEL_PATH", os.path.join("modelo", "modelo_fraturas.keras")))
    parser.add_argument("--dados", default=os.path.join(os.environ.get("DATA_DIR", "dataset"), "val"))
    parser.add_argument("--salvar-figura", default=None, help="caminho do PNG da matriz de confusão")
    args = parser.parse_args()

    x, y = carregar_imagens(args.dados)
    print(f"{len(y)} imagens em {args.dados} ({int(y.sum())} com fratura, {int((y == 0).sum())} sem fratura)")

    model = load_model(args.modelo)
    pred = np.argmax(model.predict(x, verbose=0), axis=1)

    cm = confusion_matrix(y, pred)
    print(f"\nModelo: {args.modelo}")
    print(f"Acurácia: {accuracy_score(y, pred):.4f}")
    print("Matriz de confusão (linhas = real, colunas = previsto; 0 = sem fratura, 1 = fratura):")
    print(cm)
    print(classification_report(y, pred, target_names=["sem fratura (0)", "fratura (1)"], digits=4))

    if args.salvar_figura:
        salvar_matriz(cm, args.salvar_figura)


if __name__ == "__main__":
    main()
