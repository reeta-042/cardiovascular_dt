import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, classification_report

# lightgbm is the recommended model; falls back to sklearn's
# HistGradientBoostingClassifier if unavailable, so this still runs
# end to end.
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGB = False
    print("[!] lightgbm not available -- falling back to "
          "sklearn.HistGradientBoostingClassifier. Run "
          "`pip install lightgbm` for the intended model.")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("[!] shap not available -- falling back to permutation importance.")

from ehr.clinical_scores import bp_category
from training.features import build_longitudinal_features

MODEL_OUT = os.path.join(os.path.dirname(__file__), "..", "data", "hypertension_trajectory_model.joblib")

BP_STAGE_ORDER = ["Normal", "Elevated", "Hypertension Stage 1",
                   "Hypertension Stage 2", "Hypertensive Crisis"]


def make_labels(df_long: pd.DataFrame, observation_visits: int = 3) -> pd.DataFrame:
    """
    For each patient with more than `observation_visits` visits, uses the
    first N visits as the observation window (fed into feature engineering)
    and checks whether the BP category at the visit right after the window
    is worse than the category at the last visit IN the window.

    Returns a DataFrame: patient_id, progressed (0/1)
    """
    df_long = df_long.sort_values(["patient_id", "visit_date"])
    labels = []

    for pid, g in df_long.groupby("patient_id"):
        if len(g) <= observation_visits:
            continue
        window = g.iloc[:observation_visits]
        next_visit = g.iloc[observation_visits]

        last_cat = bp_category(window.iloc[-1]["sbp"], window.iloc[-1]["dbp"])
        next_cat = bp_category(next_visit["sbp"], next_visit["dbp"])

        last_rank = BP_STAGE_ORDER.index(last_cat) if last_cat in BP_STAGE_ORDER else 0
        next_rank = BP_STAGE_ORDER.index(next_cat) if next_cat in BP_STAGE_ORDER else 0

        labels.append({"patient_id": pid, "progressed": int(next_rank > last_rank)})

    return pd.DataFrame(labels)


def prepare_dataset(df_long: pd.DataFrame, observation_visits: int = 3):
    """Builds features from the observation window only + attaches labels."""
    df_long = df_long.sort_values(["patient_id", "visit_date"])

    # keep only patients with enough visits to have both an observation
    # window AND a following visit to check for progression against
    visit_counts = df_long.groupby("patient_id")["visit_date"].transform("count")
    eligible = df_long[visit_counts > observation_visits]

    # groupby().head(N) keeps patient_id as a normal column (unlike
    # groupby().apply(), which folds it into the index and is easy to
    # lose on reset_index -- that was the earlier bug here)
    windowed = eligible.groupby("patient_id", group_keys=False).head(observation_visits)

    features = build_longitudinal_features(windowed)
    labels = make_labels(df_long, observation_visits)

    dataset = features.merge(labels, on="patient_id", how="inner")
    return dataset


def train(dataset: pd.DataFrame):
    drop_cols = ["patient_id", "progressed", "sex"]  # sex handled separately (categorical)
    feature_cols = [c for c in dataset.columns if c not in drop_cols]

    X = dataset[feature_cols].copy()
    if "sex" in dataset.columns:
        X["sex_male"] = (dataset["sex"] == "M").astype(int)
    y = dataset["progressed"]
    groups = dataset["patient_id"]

    # patient-level split -- critical, prevents leakage across visits
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    if HAS_LGB:
        model = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
        )
    else:
        model = HistGradientBoostingClassifier(
            max_iter=300, max_depth=5, learning_rate=0.05,
            class_weight="balanced", random_state=42,
        )
    model.fit(X_train, y_train)

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"Hypertension progression model AUC: {auc:.3f}")

    # same reasoning as the stroke model: 0.5 is not the right operating
    # point when the outcome is imbalanced -- use a prevalence-matched
    # threshold to see whether the model actually separates classes
    prevalence_threshold = np.quantile(y_pred_proba, 1 - y_test.mean())
    print(f"Classification report @ prevalence-matched threshold "
          f"({prevalence_threshold:.3f}):")
    print(classification_report(y_test, (y_pred_proba >= prevalence_threshold).astype(int)))

    # Explainability: which longitudinal patterns drive the prediction
    # (e.g., is it the SBP trend slope? variability? BMI trend?)
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "hypertension_shap.png")
    if HAS_SHAP:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        plt.figure()
        shap.summary_plot(
            shap_values[1] if isinstance(shap_values, list) else shap_values,
            X_test, show=False
        )
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        print(f"SHAP summary saved to {out_path}")
    else:
        from sklearn.inspection import permutation_importance
        result = permutation_importance(
            model, X_test, y_test, n_repeats=10, random_state=42, scoring="roc_auc"
        )
        order = np.argsort(result.importances_mean)[::-1]
        plt.figure(figsize=(6, 4))
        plt.barh(np.array(X_test.columns)[order][:15][::-1],
                  result.importances_mean[order][:15][::-1])
        plt.xlabel("Permutation importance (mean AUC drop)")
        plt.title("Feature importances (fallback -- install shap for full explainability)")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        print(f"Permutation importance plot saved to {out_path}")

    joblib.dump(model, MODEL_OUT)
    print(f"Model saved to {MODEL_OUT}")
    return model


if __name__ == "__main__":
    # Replace with actual longitudinal OCR-derived data
    np.random.seed(42)
    rows = []
    for pid in range(1, 201):
        base_sbp = np.random.normal(125, 10)
        trend = np.random.choice([0, 0.5, 1.5, -0.5], p=[0.4, 0.3, 0.2, 0.1])
        n_visits = np.random.randint(4, 7)
        for v in range(n_visits):
            rows.append({
                "patient_id": pid,
                "visit_date": pd.Timestamp("2023-01-01") + pd.Timedelta(days=90 * v),
                "sbp": base_sbp + trend * v + np.random.normal(0, 4),
                "dbp": 80 + trend * v * 0.6 + np.random.normal(0, 3),
                "heart_rate": np.random.normal(75, 8),
                "total_chol": np.random.normal(195, 25),
                "hdl": np.random.normal(48, 10),
                "ldl": np.random.normal(120, 20),
                "glucose": np.random.normal(95, 15),
                "creatinine": np.random.normal(0.9, 0.2),
                "bmi": np.random.normal(27, 4),
                "age": np.random.randint(35, 75),
                "sex": np.random.choice(["M", "F"]),
                "smoker": np.random.choice([0, 1], p=[0.75, 0.25]),
                "diabetes": np.random.choice([0, 1], p=[0.85, 0.15]),
            })
    demo_long = pd.DataFrame(rows)

    dataset = prepare_dataset(demo_long, observation_visits=3)
    print(f"Dataset built: {len(dataset)} patients, "
          f"{dataset['progressed'].mean():.1%} progressed")
    train(dataset)
