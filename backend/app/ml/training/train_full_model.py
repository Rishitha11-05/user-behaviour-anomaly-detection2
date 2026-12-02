"""
train_full_model_annotated.py  (Task 3, explained)
--------------------------------------------------
Same code as train_full_model.py with a comment on every line.
Run:  python train_full_model_annotated.py
"""
# ---------------------------------------------------------------- IMPORTS ----
import time                                     # to measure how many seconds each model takes
from pathlib import Path                        # safe file/folder paths

import joblib                                   # saves a trained model to a file (and loads it back later)
import pandas as pd                             # tables / CSV reading
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier   # tree-team models + Isolation Forest (ADDED)
from sklearn.linear_model import LogisticRegression          # dividing-line model
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,   # grading tools
                             precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split   # two ways to split data (by row / by user)
from sklearn.naive_bayes import GaussianNB                   # probability model
from sklearn.neighbors import KNeighborsClassifier           # nearest-neighbour model
from sklearn.pipeline import make_pipeline                   # chains scaler + model into one object
from sklearn.preprocessing import StandardScaler             # puts columns on the same scale
from sklearn.svm import SVC                                  # Support Vector Machine
from sklearn.tree import DecisionTreeClassifier              # single decision tree
from sklearn.utils.class_weight import compute_sample_weight # gives each row an importance weight

# --------------------------------------------------------------- SETTINGS ----
DATASETS_DIR = Path(__file__).resolve().parents[4] / "data_sets"
PROCESSED_PATH = DATASETS_DIR / "processed" / "features_processed.csv"
MODELS_DIR = Path(__file__).resolve().parents[4] / "backend" / "app" / "ml" / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
ISOLATION_PATH = MODELS_DIR / "isolation_forest.joblib"

TARGET = "label"                                # column to predict: 0 normal, 1 malicious
DROP_COLUMNS = ["user", "day", "scenario"]      # hidden from the model (ids; 'scenario' would give away the answer)
RANDOM_STATE = 42                               # fixed seed -> same results every run
ISOLATION_NAME = "Isolation Forest (unsupervised)"   # ADDED: the name shown in the results table


# ------------------------------------------------ FUNCTION 1: the 7 models ----
def get_models() -> dict:                       # returns {name: model object}
    return {
        "Logistic Regression": make_pipeline(   # pipeline = scale first, then learn
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),   # class_weight="balanced": mistakes on the rare malicious class cost MORE
        "K-Nearest Neighbors": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),               # vote of 5 closest rows; n_jobs=-1 uses all CPU cores. No class_weight option exists
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(class_weight="balanced")),                                 # curved boundary; balanced weights
        "Naive Bayes": GaussianNB(),                                                         # no weighting option, no scaling needed
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", min_samples_leaf=2, random_state=RANDOM_STATE),         # min_samples_leaf=2: every end-leaf needs >=2 rows (stops memorising single rows)
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",         # 200 trees; each tree re-balances its own random sample
            n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),          # trees built in sequence; no class_weight, so we use sample weights below
    }


# ------------------------------------------------ FUNCTION 2: train one model ----
def fit_model(name, model, X_train, y_train):   # trains a single model and returns it
    if name == "Gradient Boosting":             # only this model needs special treatment
        model.fit(X_train, y_train, sample_weight=compute_sample_weight("balanced", y_train))   # each malicious row gets a big weight (~200x), each normal row a small one
    else:
        model.fit(X_train, y_train)             # FIT = the model learns from the training rows and their answers
    return model


# ---------------------------------------- FUNCTION 3: get a "how malicious" score ----
def get_scores(model, X):                       # a number per row: higher = more likely malicious
    if hasattr(model, "predict_proba"):         # most models can give a probability
        return model.predict_proba(X)[:, 1]     # column 1 = probability of class 1 (malicious)
    return model.decision_function(X)           # SVM has no probability by default; this distance-from-boundary score works instead


# ------------------------------------------------ FUNCTION 4: grade a model ----
def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)                # the model's 0/1 guesses on rows it never trained on
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()   # counts: TN normal ok, FP false alarm, FN missed attack, TP caught attack
    return {
        "Precision": precision_score(y_test, pred, zero_division=0),   # of rows flagged malicious, how many truly were
        "Recall": recall_score(y_test, pred, zero_division=0),         # of truly malicious rows, how many were caught
        "F1": f1_score(y_test, pred, zero_division=0),                 # balance of precision and recall
        "PR-AUC": average_precision_score(y_test, get_scores(model, X_test)),   # quality of the ranking, independent of the 0.5 cut-off
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


# ------------------------- ADDED FUNCTION: train the Isolation Forest ----
def train_isolation_forest(X_train, contamination):     # takes ONLY the inputs (no labels) and the expected share of unusual rows
    return IsolationForest(n_estimators=200,            # build 200 random "isolation trees"
                           contamination=contamination, # ~0.0045 = we expect about 0.45% of rows to be unusual
                           random_state=RANDOM_STATE,   # repeatable result
                           n_jobs=-1).fit(X_train)      # use all CPU cores; fit(X_train) = TRAINING without answers


# ------------------- ADDED FUNCTION: grade the Isolation Forest ----
def evaluate_isolation_forest(model, X_test, y_test) -> dict:
    pred = (model.predict(X_test) == -1).astype(int)    # model says -1 (unusual) or 1 (usual); -1 becomes 1 = malicious
    score = -model.score_samples(X_test)                # "how unusual" number per row; minus sign so higher = more unusual
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()   # the four outcome counts
    return {                                            # same scores as the other models
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "PR-AUC": average_precision_score(y_test, score),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


# ------------------------------------------------------ FUNCTION 5: main ----
def main():
    df = pd.read_csv(PROCESSED_PATH)            # load ALL 98,309 rows
    X = df.drop(columns=[TARGET] + DROP_COLUMNS)   # inputs: 32 feature columns
    y = df[TARGET]                              # answers: 0/1
    print(f"Whole dataset: {len(df):,} rows, {X.shape[1]} features, "      # {:,} adds thousands commas
          f"malicious = {int(y.sum())} ({y.mean():.2%})")                   # y.sum() = count of 1s; y.mean() = share of 1s

    X_train, X_test, y_train, y_test = train_test_split(   # split: 80% learn, 20% exam
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)        # stratify keeps the 0.45% malicious share in BOTH parts
    print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows "
          f"({int(y_test.sum())} malicious)\n")

    results, fitted = {}, {}                    # results = scores per model, fitted = trained model objects
    for name, model in get_models().items():    # go through the 7 models one by one
        start = time.time()                     # stopwatch start
        print(f"training {name} ...", end=" ", flush=True)   # end=" " keeps "done in" on the same line; flush shows it immediately
        fitted[name] = fit_model(name, model, X_train, y_train)      # TRAIN
        results[name] = evaluate(fitted[name], X_test, y_test)       # TEST on the 20% exam rows
        results[name]["Seconds"] = round(time.time() - start, 1)     # stopwatch stop
        print(f"done in {results[name]['Seconds']}s")

    # ---- ADDED: train and test the Isolation Forest ----
    start = time.time()                                  # stopwatch start
    print(f"training {ISOLATION_NAME} ...", end=" ", flush=True)
    iso = train_isolation_forest(X_train, contamination=float(y_train.mean()))   # TRAIN with inputs only; contamination = share of malicious rows
    results[ISOLATION_NAME] = evaluate_isolation_forest(iso, X_test, y_test)     # TEST on the 20% exam rows
    results[ISOLATION_NAME]["Seconds"] = round(time.time() - start, 1)           # stopwatch stop
    print(f"done in {results[ISOLATION_NAME]['Seconds']}s")

    table = pd.DataFrame(results).T.sort_values("F1", ascending=False)   # dict -> table; .T flips so models are rows; best F1 first
    for col in ["TN", "FP", "FN", "TP"]:
        table[col] = table[col].astype(int)     # show counts as whole numbers
    print("\n=== Results on the 20% test set (sorted by F1) ===")
    print(table.round(3).to_string())           # print the comparison table

    best_name = table.drop(index=ISOLATION_NAME).index[0]   # best of the 7 supervised models (Isolation Forest is not eligible)
    print(f"\nBest model: {best_name}")

    # Stricter check: test on users the model has NEVER seen
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)   # split so each user is entirely in train OR test
    tr, te = next(splitter.split(X, y, groups=df["user"]))                               # row positions for the two parts
    strict = fit_model(best_name, get_models()[best_name], X.iloc[tr], y.iloc[tr])       # train a fresh copy of the best model
    s = evaluate(strict, X.iloc[te], y.iloc[te])                                         # test it on unseen users
    print(f"Check on unseen USERS: precision={s['Precision']:.3f} "
          f"recall={s['Recall']:.3f} F1={s['F1']:.3f}  (usually lower = more realistic)")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)     # create the models folder if missing
    joblib.dump({"model": fitted[best_name], "features": list(X.columns), "name": best_name},   # save model + its column order + its name
                MODEL_PATH)
    joblib.dump({"model": iso, "features": list(X.columns), "name": ISOLATION_NAME}, ISOLATION_PATH)   # ADDED: save the Isolation Forest too
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved isolation forest to {ISOLATION_PATH}")


if __name__ == "__main__":                      # run only when this file is executed directly
    main()                                      # start everything