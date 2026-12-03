import os

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Configuração por variáveis de ambiente, com padrões relativos ao projeto
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "modelo", "modelo_fraturas.keras"))
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
WEB_DIR = os.path.join(BASE_DIR, "web")
IMG_SIZE = (32, 32)

app = Flask(__name__)

# Carregar o modelo
model = load_model(MODEL_PATH)


def predict_fracture(image):
    img_resized = cv2.resize(image, IMG_SIZE)
    img_normalized = img_resized / 255.0
    img_expanded = np.expand_dims(img_normalized, axis=0)

    pred = model.predict(img_expanded, verbose=0)
    confidence = float(np.max(pred))  # Converter para float
    result = "Fratura detectada" if np.argmax(pred) == 1 else "Nenhuma fratura detectada"

    # Desenhar o resultado na imagem original
    label = f"{result} ({confidence:.2f})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, label, (10, 30), font, 1, (0, 0, 255), 2, cv2.LINE_AA)

    # Salvar a imagem resultante
    result_img_path = os.path.join(UPLOAD_DIR, "result.jpg")
    cv2.imwrite(result_img_path, image)

    return result, confidence, result_img_path


@app.route("/predict", methods=["POST"])
def upload_file():
    try:
        file = request.files["file"]
        img_array = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"result": "Erro ao decodificar a imagem."})

        result, confidence, result_img_path = predict_fracture(img)
        return jsonify({
            "result": result,
            "confidence": confidence,
            "result_img": f"/uploads/{os.path.basename(result_img_path)}",
        })
    except Exception as e:
        return jsonify({"result": f"Erro ao carregar a imagem: {str(e)}"})


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


if __name__ == "__main__":
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
