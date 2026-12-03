import os

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Configuração por variáveis de ambiente, com padrões relativos ao projeto
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "modelo", "modelo_fraturas.keras"))
WEB_DIR = os.path.join(BASE_DIR, "web")
IMG_SIZE = (32, 32)
MAX_UPLOAD_MB = 10

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# Carregar o modelo
model = load_model(MODEL_PATH)


def predict_fracture(image):
    """Aplica o mesmo pré-processamento do treino e devolve a probabilidade de fratura."""
    img_resized = cv2.resize(image, IMG_SIZE)
    img_normalized = img_resized / 255.0
    img_expanded = np.expand_dims(img_normalized, axis=0)

    pred = model.predict(img_expanded, verbose=0)[0]  # [prob. sem fratura, prob. fratura]
    return float(pred[1])


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify({"error": "Nenhuma imagem foi enviada."}), 400

    # A imagem é processada em memória e não é gravada em disco
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Não foi possível ler a imagem. Use JPG, PNG, BMP ou WebP."}), 400

    try:
        prob_fracture = predict_fracture(img)
    except Exception as e:
        return jsonify({"error": f"Erro ao analisar a imagem: {e}"}), 500

    fracture = prob_fracture >= 0.5
    return jsonify({
        "fracture": fracture,
        "result": "Fratura detectada" if fracture else "Nenhuma fratura detectada",
        "prob_fracture": prob_fracture,
        "confidence": prob_fracture if fracture else 1 - prob_fracture,
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": f"Imagem muito grande. O limite é {MAX_UPLOAD_MB} MB."}), 413


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
