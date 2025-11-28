
from __future__ import annotations

from typing import Any, Dict, List

import joblib
from pathlib import Path

from flask import Flask, jsonify, request

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"

app = Flask(__name__)

# Load model at startup
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at {MODEL_PATH}. "
        "Run `python src/train_pipeline.py` first."
    )

model = joblib.load(MODEL_PATH)


@app.route("/health", methods=["GET"])
def health() -> Any:
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict() -> Any:
    if not request.is_json:
        return jsonify({"error": "Request content type must be application/json."}), 400

    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    samples: List[List[float]] = payload.get("samples")  # Expect a list of feature lists

    if not isinstance(samples, list) or not samples:
        return jsonify({"error": "'samples' must be a non-empty list of feature lists."}), 400

    try:
        preds = model.predict(samples)
        proba = model.predict_proba(samples)
    except Exception as exc:  # keep it generic but return safe error
        return jsonify({"error": "Failed to run prediction.", "details": str(exc)}), 400

    response = {
        "predictions": preds.tolist(),
        "probabilities": proba.tolist(),
    }
    return jsonify(response), 200


def main() -> None:
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
