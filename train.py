from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, extract_features

DATA_PATH = Path("data/urls.csv")

def load_dataset(path: Path):
    df = pd.read_csv(path)
    urls = df["URL"].astype(str)

    # PhiUSIIL convention: 1 = legitimate, 0 = phishing -> flip so 1 = phishing
    y = (df["label"].astype(int) == 0).astype(int)

    if len(df) > 60000:
        sample = df.sample(n=60000, random_state=42)
        urls = sample["URL"].astype(str)
        y = y.loc[sample.index]

    X = pd.DataFrame([extract_features(u) for u in urls])[FEATURE_NAMES]
    return X, y

def main():
    X, y = load_dataset(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "logreg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "rf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    }

    best_name, best_model, best_f1 = None, None, -1.0
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        print(f"\n=== {name.upper()} | F1: {f1:.4f} | ROC-AUC: {auc:.4f} ===")
        print(classification_report(y_test, preds, digits=4))
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    joblib.dump({"model_name": best_name, "pipeline": best_model, "features": FEATURE_NAMES}, "model.pkl")
    print(f"\nSaved best model ({best_name}) to model.pkl")

    cm = confusion_matrix(y_test, best_model.predict(X_test))
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legit", "Phishing"], yticklabels=["Legit", "Phishing"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix ({best_name.upper()})")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    if best_name == "rf":
        imp = pd.Series(best_model.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=True)
        plt.figure(figsize=(7, 5))
        imp.tail(12).plot(kind="barh")
        plt.xlabel("Importance")
        plt.title("Top Lexical Features for Phishing Detection")
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=150)
        plt.close()

if __name__ == "__main__":
    main()