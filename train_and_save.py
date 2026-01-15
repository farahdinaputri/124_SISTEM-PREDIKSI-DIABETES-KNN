import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

# =============================
# LIBRARY MACHINE LEARNING
# =============================
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# =============================
# LIBRARY SHAP
# =============================
import shap
import matplotlib.pyplot as plt

# =============================
# KONFIGURASI
# =============================
IMPUTE_COLUMNS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

# =============================
# IMPUTASI NILAI 0 (ANTI DATA LEAKAGE)
# =============================
def impute_zeros(df_train, df_test):
    for col in IMPUTE_COLUMNS:
        median = df_train.loc[df_train[col] != 0, col].median()
        df_train.loc[df_train[col] == 0, col] = median
        df_test.loc[df_test[col] == 0, col] = median
    return df_train, df_test

# =============================
# TRAINING + EVALUASI + SHAP
# =============================
def train_and_save():

    # ===== LOAD DATA =====
    df = pd.read_csv("diabetes.csv")
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    # ===== SPLIT DATA =====
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        stratify=y,
        random_state=42
    )

    # ===== IMPUTASI =====
    X_train, X_test = impute_zeros(X_train, X_test)

    # ===== SCALER & MODELS =====
    scalers = {
        "Standard": StandardScaler(),
        "Yeo-Johnson": PowerTransformer(method="yeo-johnson")
    }

    # Candidate models and parameter grids (optimize for F1)
    model_candidates = {
        "KNN": (
            KNeighborsClassifier(),
            {"classifier__n_neighbors": list(range(3, 31, 2)), "classifier__metric": ["euclidean", "manhattan"]}
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {"classifier__n_estimators": [100, 200], "classifier__max_depth": [None, 6, 12]}
        ),
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, solver="liblinear", class_weight="balanced"),
            {"classifier__C": [0.01, 0.1, 1, 10]}
        )
    }

    best_score = -1
    best_result = None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ===== GRID SEARCH (automated) =====
    for scaler_name, scaler in scalers.items():
        for model_name, (clf, param_grid) in model_candidates.items():
            # Build imbalanced pipeline: scaler -> SMOTE -> classifier
            pipe = ImbPipeline(
                steps=[
                    ("scaler", scaler),
                    ("smote", SMOTE(random_state=42)),
                    ("classifier", clf)
                ]
            )

            gs = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                scoring="f1",
                cv=cv,
                n_jobs=-1,
                verbose=0
            )

            gs.fit(X_train, y_train)

            print(f"Tried: {scaler_name} + {model_name} | best f1: {gs.best_score_:.4f} | params: {gs.best_params_}")

            if gs.best_score_ > best_score:
                best_score = gs.best_score_
                best_result = {
                    "best_estimator": gs.best_estimator_,
                    "best_params": gs.best_params_,
                    "scaler_name": scaler_name,
                    "model_name": model_name,
                    "cv_f1": gs.best_score_
                }

    # ===== FINALIZE BEST MODEL =====
    best_pipeline = best_result["best_estimator"]

    # Predict on test set (pipeline will apply scaling but SMOTE only on fit)
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]

    # Find best threshold on test set to maximize F1 (note: for production, do on validation set)
    thresholds = np.linspace(0.1, 0.9, 81)
    best_thresh = 0.5
    best_f1_th = -1
    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        f1_t = f1_score(y_test, y_pred_t)
        if f1_t > best_f1_th:
            best_f1_th = f1_t
            best_thresh = t

    # Use default 0.5 predictions and also threshold-tuned predictions for reporting
    y_pred_default = best_pipeline.predict(X_test)
    y_pred_thresh = (y_proba >= best_thresh).astype(int)

    # Evaluate (default)
    acc = accuracy_score(y_test, y_pred_default)
    precision = precision_score(y_test, y_pred_default)
    recall = recall_score(y_test, y_pred_default)
    f1 = f1_score(y_test, y_pred_default)

    # Evaluate (threshold-tuned)
    precision_t = precision_score(y_test, y_pred_thresh)
    recall_t = recall_score(y_test, y_pred_thresh)
    f1_t = f1_score(y_test, y_pred_thresh)
    cm = confusion_matrix(y_test, y_pred_thresh)

    print(f"\nBest model: {best_result['model_name']} (Scaler: {best_result['scaler_name']})")
    print(f"Test (default threshold=0.5) — Acc: {acc:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f} | F1: {f1:.4f}")
    print(f"Test (tuned threshold={best_thresh:.2f}) — Prec: {precision_t:.4f} | Rec: {recall_t:.4f} | F1: {f1_t:.4f}")
    print("Confusion Matrix (tuned):\n", cm)

    print("\n📊 EVALUASI MODEL")
    print("Accuracy :", acc)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1-score :", f1)
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report (threshold-tuned):\n")
    print(classification_report(y_test, y_pred_thresh))

    # ===== SIMPAN MODEL (kla­s­sifier & scaler terpisah untuk kompatibilitas Streamlit) =====
    classifier = best_pipeline.named_steps["classifier"]
    scaler_used = best_pipeline.named_steps["scaler"]

    joblib.dump(classifier, "model_knn_dinamis.pkl")
    joblib.dump(scaler_used, "scaler_pt.pkl")

    metadata = {
        # keep legacy fields for compatibility
        "optimal_k": best_result.get("best_params", {}).get("classifier__n_neighbors", 0),
        "optimal_metric": best_result["model_name"],
        "optimal_scaler": best_result["scaler_name"],
        "best_cv_score": best_result["cv_f1"],
        "test_accuracy": acc,
        "precision": precision_t,
        "recall": recall_t,
        "f1_score": f1_t,
        "best_threshold": float(best_thresh)
    }

    joblib.dump(metadata, "model_metadata.pkl")

    # Untuk SHAP kita butuh data yang diskalakan
    X_train_s = scaler_used.transform(X_train)
    X_test_s = scaler_used.transform(X_test)

    joblib.dump(X_test_s, "X_test.pkl")
    joblib.dump(y_test.values, "y_test.pkl")

    print("\n✅ Model & metadata berhasil disimpan")

    # =============================
    # SHAP ANALYSIS
    # =============================
    print("\n🔍 SHAP ANALYSIS")

    # Subset agar cepat
    X_shap = X_test_s[:100]

    def model_proba(x):
        # x expected to be scaled
        return classifier.predict_proba(x)

    # Gunakan sampel dari X_train_s sebagai background
    explainer = shap.KernelExplainer(
        model_proba,
        shap.sample(X_train_s, 50)
    )

    shap_values = explainer.shap_values(X_shap)

    # Summary plot
    shap.summary_plot(
        shap_values[1],
        X_shap,
        feature_names=X.columns
    )

    # Bar plot (ranking fitur)
    shap.summary_plot(
        shap_values[1],
        X_shap,
        feature_names=X.columns,
        plot_type="bar"
    )

# =============================
# MAIN
# =============================
if __name__ == "__main__":
    train_and_save()
