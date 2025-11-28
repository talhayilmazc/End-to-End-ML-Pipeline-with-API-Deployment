
# End-to-End ML Pipeline with API Deployment

## 📌 Description

This project implements a **complete, end-to-end machine learning pipeline**:

1. **Synthetic data generation** for a binary classification problem  
2. **Train/test split** and preprocessing (scaling)  
3. **Model training** using a scikit-learn pipeline  
4. **Evaluation** on a held-out test set  
5. **Deployment** of the trained model behind a small **Flask REST API** for inference  

The goal is to show a clean, realistic structure for going from **raw data → trained model → HTTP API** in a
way that is simple enough for teaching and experimentation, but structured enough to scale into more serious work.

## 🏷️ Suggested GitHub Topics

`machine-learning` • `ml-pipeline` • `model-deployment` • `flask-api` • `scikit-learn` •  
`python-project` • `data-science` • `binary-classification` • `ml-engineering` • `end-to-end-ml`

---

## 🚀 Features

- `src/data_prep.py`  
  Generates a **synthetic binary classification dataset** and saves `data/train.csv` and `data/test.csv`.

- `src/train_pipeline.py`  
  Loads the training data, builds a **scikit-learn Pipeline** (StandardScaler + LogisticRegression),  
  trains the model, evaluates it on the test data, and saves the trained pipeline as `models/model.joblib`.

- `src/api.py`  
  Starts a **Flask REST API** which:
  - exposes `/health` for a basic health check  
  - exposes `/predict` (POST) to get model predictions for new samples

All code is kept intentionally focused and readable, so it can be used as a starting point for teaching,
learning or extending into more advanced ML systems.

---

## 📂 Project Structure

- `src/data_prep.py` – Synthetic data generation & train/test split  
- `src/train_pipeline.py` – Model training, evaluation & artifact saving  
- `src/api.py` – Flask inference API using the trained model  
- `data/` – Generated CSV files (`train.csv`, `test.csv`)  
- `models/` – Saved model pipeline (`model.joblib`)  
- `requirements.txt` – Python dependencies  
- `README.md` – Project overview, usage and topics

---

## 🔧 Installation & Setup

1. (Optional) Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 📊 Step 1 – Generate Data

```bash
python src/data_prep.py
```

This will create:

- `data/train.csv`
- `data/test.csv`

---

## 🤖 Step 2 – Train the ML Pipeline

```bash
python src/train_pipeline.py
```

This will:

- Train a **LogisticRegression** model wrapped in a **StandardScaler** pipeline  
- Evaluate it on the test set and print accuracy  
- Save the trained pipeline to `models/model.joblib`

---

## 🌐 Step 3 – Run the Inference API

```bash
python src/api.py
```

By default, the API will run on `http://127.0.0.1:5000`.

### Example Requests

```bash
# Health check
curl http://127.0.0.1:5000/health

# Example payload for /predict
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "samples": [
      [0.5, -1.2, 0.3, 1.1, 0.0, 0.8, -0.4, 0.9, -0.2, 1.3,
       0.1, -0.7, 0.6, 0.2, -0.5, 0.4, 0.0, -1.1, 0.7, -0.3]
    ]
  }'
```

The API returns a JSON response with predictions and class probabilities.

---

This repository is a compact, **production-inspired** example for demonstrating the
full journey from data to deployed machine learning model, and is suitable to mention
in a CV or portfolio as an end-to-end ML engineering project.
