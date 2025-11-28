
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def generate_data(
    n_samples: int = 2000,
    n_features: int = 20,
    test_size: float = 0.25,
) -> None:
    """Generate a synthetic binary classification dataset and save train/test CSVs."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=10,
        n_redundant=4,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        flip_y=0.02,
        class_sep=1.2,
        random_state=RANDOM_STATE,
    )

    feature_cols = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_cols)
    df["target"] = y

    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=RANDOM_STATE, stratify=df["target"]
    )

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[data_prep] Train data saved to {train_path.resolve()} (shape={train_df.shape})")
    print(f"[data_prep] Test data saved  to {test_path.resolve()} (shape={test_df.shape})")


def main() -> None:
    generate_data()


if __name__ == "__main__":
    main()
