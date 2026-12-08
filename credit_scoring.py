"""
CodeAlpha ML Internship - Task 1: Credit Scoring Model
Predicts whether a loan applicant is a high credit risk using the
German Credit dataset (UCI Statlog, 1000 applicants, 20 attributes).

Run:  python credit_scoring.py
Outputs go to ./outputs (metrics, charts, saved model).
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42

COLUMNS = [
    "checking_account", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings", "employment_years", "installment_rate",
    "personal_status", "other_debtors", "residence_years", "property",
    "age", "other_installments", "housing", "existing_credits", "job",
    "dependents", "telephone", "foreign_worker", "target",
]


# ---------------------------------------------------------------- 1. Load
def load_data() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "german.data", sep=" ", header=None, names=COLUMNS)
    # Original coding: 1 = good, 2 = bad. We predict risk, so bad -> 1.
    df["high_risk"] = (df.pop("target") == 2).astype(int)
    # Replace the dataset's codes with readable labels for the key columns
    df["checking_account"] = df["checking_account"].map(
        {"A11": "negative balance", "A12": "0-200 DM", "A13": "200+ DM", "A14": "no account"})
    df["credit_history"] = df["credit_history"].map(
        {"A30": "no credits taken", "A31": "all paid at this bank", "A32": "existing paid duly",
         "A33": "past delays", "A34": "critical account"})
    df["savings"] = df["savings"].map(
        {"A61": "< 100 DM", "A62": "100-500 DM", "A63": "500-1000 DM", "A64": "1000+ DM", "A65": "unknown/none"})
    return df


# ------------------------------------------------- 2. Feature engineering
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["monthly_payment"] = df["credit_amount"] / df["duration_months"]
    df["payment_burden"] = df["monthly_payment"] * df["installment_rate"]
    df["credit_per_age"] = df["credit_amount"] / df["age"]
    df["poor_history"] = df["credit_history"].isin(["no credits taken", "all paid at this bank"]).astype(int)
    df["low_savings"] = df["savings"].isin(["< 100 DM", "unknown/none"]).astype(int)
    return df


def build_models(cat_cols, num_cols):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=10,
                                                class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                                class_weight="balanced_subsample",
                                                random_state=SEED, n_jobs=-1),
    }
    return {name: Pipeline([("prep", prep), ("model", m)]) for name, m in models.items()}


def main():
    df = add_features(load_data())
    y = df.pop("high_risk")
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    num_cols = df.select_dtypes("number").columns.tolist()
    print(f"Applicants: {len(df)}  |  features: {df.shape[1]}  |  high-risk share: {y.mean():.0%}")

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=SEED)

    # ----------------------------------------- 3. Train + evaluate models
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, probs, fitted = [], {}, {}
    for name, pipe in build_models(cat_cols, num_cols).items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        p = pipe.predict_proba(X_test)[:, 1]
        pred = (p >= 0.5).astype(int)
        probs[name], fitted[name] = p, pipe
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1-Score": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, p),
            "CV ROC-AUC (5-fold)": cv_auc.mean(),
        })

    results = pd.DataFrame(rows).set_index("Model").round(3)
    results.to_csv(OUT / "model_comparison.csv")
    print("\n", results.to_string())

    # choose by cross-validated AUC: more reliable than one 200-row test split
    best_name = results["CV ROC-AUC (5-fold)"].idxmax()
    best = fitted[best_name]
    joblib.dump(best, OUT / "best_credit_model.joblib")
    print(f"\nBest model by cross-validated ROC-AUC: {best_name}")

    # ---------------------------------------------------------- 4. Charts
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
    colors = {"Logistic Regression": "#1f6f8b", "Decision Tree": "#e58f3a", "Random Forest": "#3a9e5f"}

    # ROC curves
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, lw=2, color=colors[name], label=f"{name} (AUC = {results.loc[name, 'ROC-AUC']:.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curves on Test Set")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "roc_curves.png", dpi=200); plt.close(fig)

    # Metric comparison bars
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.26
    x = np.arange(len(metrics))
    for i, name in enumerate(results.index):
        ax.bar(x + (i - 1) * w, results.loc[name, metrics], w, label=name, color=colors[name])
    ax.set_xticks(x, metrics); ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title("Model Comparison (positive class = high risk)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "model_comparison.png", dpi=200); plt.close(fig)

    # Confusion matrix of best model
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (probs[best_name] >= 0.5).astype(int),
        display_labels=["Good credit", "High risk"], cmap="Greens", colorbar=False, ax=ax)
    ax.set_title(f"Confusion Matrix: {best_name}")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=200); plt.close(fig)

    # Feature importance (Random Forest)
    rf = fitted["Random Forest"]
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
    imp.index = (imp.index.str.replace("cat__", "").str.replace("num__", "")
                 .str.replace("_", " ").str.replace("checking account ", "checking: ")
                 .str.replace("credit history ", "history: ").str.replace("savings ", "savings: "))
    top = imp.sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(top.index, top.values, color="#3a9e5f")
    ax.set_title("Top 10 Features (Random Forest)"); ax.set_xlabel("Importance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "feature_importance.png", dpi=200); plt.close(fig)
    top.sort_values(ascending=False).round(4).to_csv(OUT / "top_features.csv", header=["importance"])

    # ------------------------------------------------- 5. Example prediction
    applicant = X_test.iloc[[0]]
    risk = best.predict_proba(applicant)[0, 1]
    print(f"\nExample applicant -> probability of high risk: {risk:.1%} "
          f"({'High risk' if risk >= 0.5 else 'Creditworthy'})")


if __name__ == "__main__":
    main()
