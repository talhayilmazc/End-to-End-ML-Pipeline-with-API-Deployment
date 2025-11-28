
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

RANDOM_STATE = 42


def load_data():
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Train/test data not found. Run `python src/data_prep.py` first."
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    return X_train, X_test, y_train, y_test


def build_pipeline() -> Pipeline:
    """Create a simple sklearn pipeline: StandardScaler + LogisticRegression."""
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=300,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return pipeline


def train_and_evaluate():
    X_train, X_test, y_train, y_test = load_data()
    pipeline = build_pipeline()

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"[train_pipeline] Test accuracy: {acc:.4f}")

    model_path = MODELS_DIR / "model.joblib"
    joblib.dump(pipeline, model_path)
    print(f"[train_pipeline] Saved trained pipeline to {model_path.resolve()}")


def main():
    train_and_evaluate()


if __name__ == "__main__":
    main()
