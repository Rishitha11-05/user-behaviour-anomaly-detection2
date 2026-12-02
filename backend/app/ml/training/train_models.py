"""
train_models.py
---------------
Task 2: take 100 rows of the processed dataset and train several models.

Folder layout:
    datasets/
    |-- raw/features.csv
    |-- preprocessing/
    |-- processed/features_processed.csv
    |-- training/        <- this file lives here

The dataset is extremely imbalanced (444 malicious rows out of ~98k), so a
purely random sample of 100 rows would contain almost no positives. We
therefore build a balanced 100-row sample: 50 normal (label 0) + 50
malicious (label 1).

Run:  python train_models.py
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATASETS_DIR = Path(__file__).resolve().parents[4] / "data_sets"   # .../datasets
PROCESSED_PATH = DATASETS_DIR / "processed" / "features_processed.csv"

SAMPLE_SIZE = 100
RANDOM_STATE = 42
TARGET = "label"
# 'scenario' leaks the label (0 = normal, 1-3 = attack type); user/day are identifiers.
DROP_COLUMNS = ["user", "day", "scenario"]


def load_sample(path=PROCESSED_PATH, n=SAMPLE_SIZE) -> pd.DataFrame:
    """Load processed data and return a balanced sample of n rows."""
    df = pd.read_csv(path)
    half = n // 2
    sample = pd.concat([
        df[df[TARGET] == 0].sample(half, random_state=RANDOM_STATE),
        df[df[TARGET] == 1].sample(half, random_state=RANDOM_STATE),
    ])
    return sample.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def get_models() -> dict:
    """Models to train. Scale-sensitive ones are wrapped with StandardScaler."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def main():
    sample = load_sample()
    X = sample.drop(columns=[TARGET] + DROP_COLUMNS)
    y = sample[TARGET]
    print(f"Sample: {len(sample)} rows, {X.shape[1]} features, "
          f"class counts -> {y.value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows\n")

    results = []
    for name, model in get_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
        })
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        print(f"{name:<22} acc={results[-1]['Accuracy']:.2f}  "
              f"confusion [TN={tn} FP={fp} FN={fn} TP={tp}]")

    summary = pd.DataFrame(results).sort_values("F1", ascending=False).round(3)
    print("\n=== Model comparison (sorted by F1) ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()