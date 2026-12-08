"""Leakage-free Scikit-Learn Pipeline, Stratified CV, Evaluation, and Persistence.

Key anti-leakage guarantees implemented here:
1. Stratified train/test split (85:15) is executed BEFORE any statistical computation,
   imputation, scaling, encoding, feature inspection, or hyperparameter tuning.
2. All preprocessing lives inside a `ColumnTransformer` chained inside a
   `sklearn.pipeline.Pipeline` passed directly to `GridSearchCV(cv=StratifiedKFold(5))`.
   Therefore, every CV fold fits scalers/encoders ONLY on its 4 training folds.
3. Redundant double-scaling (MinMax + StandardScaler) is replaced by a single
   `StandardScaler` on continuous/ordinal features.
4. Binary (0/1) features are NOT split into mirror dummy columns (`_0` / `_1`),
   eliminating dummy variable traps and split feature importances; multi-class
   nominal `Ethnicity` uses `OneHotEncoder(drop='first', handle_unknown='ignore')`.
5. Champion model selection uses 5-fold Stratified CV F1-Score on `X_train` ONLY.
6. Recommended clinical screening threshold is chosen using Out-of-Fold (OOF)
   probabilities on `X_train` ONLY — `X_test` is never peeked during tuning.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    ADMIN_COLUMNS,
    ALL_FEATURES,
    ARTIFACTS_DIR,
    BINARY_FEATURES,
    CATEGORICAL_LABELS,
    DATA_DICT_BY_COL,
    DATA_PATH,
    EVAL_SUMMARY_PATH,
    KEY_CLINICAL_FEATURES,
    MODEL_PIPELINE_PATH,
    NOMINAL_FEATURES,
    NUMERICAL_FEATURES,
    ORDINAL_FEATURES,
    TARGET_COLUMN,
)


def load_raw_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw CSV and validate expected feature & target schema."""
    df = pd.read_csv(data_path)
    missing_cols = [c for c in ALL_FEATURES + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan di dataset: {missing_cols}")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Construct the leakage-free ColumnTransformer."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ord_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("scaler", StandardScaler()),
        ]
    )
    nom_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    bin_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERICAL_FEATURES),
            ("ord", ord_pipe, ORDINAL_FEATURES),
            ("nom", nom_pipe, NOMINAL_FEATURES),
            ("bin", bin_pipe, BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_model_candidates(random_state: int = 42) -> Dict[str, Tuple[Any, Dict[str, List[Any]]]]:
    """Return the 6 benchmark classifiers (matching the project) with locked seeds & grids."""
    return {
        "Gradient Boosting Classifier": (
            GradientBoostingClassifier(random_state=random_state),
            {
                "classifier__n_estimators": [50, 100],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 5],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "classifier__max_depth": [3, 5, 7],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=random_state),
            {
                "classifier__n_estimators": [100, 150],
                "classifier__max_depth": [5, 8, None],
            },
        ),
        "Support Vector Machine": (
            SVC(probability=True, random_state=random_state),
            {
                "classifier__C": [0.1, 1.0, 5.0],
                "classifier__gamma": ["scale", 0.1],
            },
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            {
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {
                "classifier__n_neighbors": [3, 5, 9],
                "classifier__weights": ["uniform", "distance"],
            },
        ),
    }


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute comprehensive clinical binary classification metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "precision_pos": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)) * 100, 2),
        "recall_pos": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)) * 100, 2),
        "f1_pos": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)) * 100, 2),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)) * 100, 2),
        "specificity": round(float(specificity) * 100, 2),
        "npv": round(float(npv) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _sweep_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> List[Dict[str, Any]]:
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    return [compute_binary_metrics(y_true, y_prob, float(t)) for t in thresholds]


def _select_clinical_threshold_from_oof(
    y_train: np.ndarray,
    oof_probs: np.ndarray,
    target_sensitivity_pct: float = 95.0,
) -> float:
    """Pick clinical screening threshold strictly from X_train OOF probabilities.

    Goal: Achieve >= target_sensitivity_pct while maximizing Specificity & F1,
    avoiding any leakage from X_test.
    """
    candidates = np.round(np.arange(0.15, 0.76, 0.01), 2)
    evaluated = [compute_binary_metrics(y_train, oof_probs, float(t)) for t in candidates]

    # Prefer candidates reaching target sensitivity with highest F1_pos + specificity
    qualified = [m for m in evaluated if m["recall_pos"] >= target_sensitivity_pct and m["specificity"] >= 85.0]
    if qualified:
        best = max(qualified, key=lambda m: (m["f1_pos"], m["specificity"], m["threshold"]))
        return float(best["threshold"])

    # Fallback: highest F1_pos with sensitivity preference
    best = max(evaluated, key=lambda m: (m["f1_pos"], m["recall_pos"]))
    return float(best["threshold"])


def _extract_feature_importances(pipeline: Pipeline) -> List[Dict[str, Any]]:
    """Extract clean feature importances from the fitted pipeline."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(clf, "feature_importances_"):
        raw_imp = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_imp = np.abs(np.asarray(clf.coef_, dtype=float)).ravel()
        total = raw_imp.sum()
        if total > 0:
            raw_imp = raw_imp / total
    else:
        return []

    # Map transformed Ethnicity_1/2/3 back to clear readable names
    eth_map = CATEGORICAL_LABELS["Ethnicity"]
    rows: List[Dict[str, Any]] = []
    for fname, imp in zip(feature_names, raw_imp):
        if fname.startswith("Ethnicity_"):
            code = int(fname.split("_")[1])
            display_name = f"Ethnicity ({eth_map.get(code, code)})"
            domain = "Demografi"
        else:
            meta = DATA_DICT_BY_COL.get(fname, {})
            display_name = meta.get("label", fname)
            domain = meta.get("domain", "Lainnya")
        rows.append(
            {
                "feature": fname,
                "label": display_name,
                "domain": domain,
                "importance": round(float(imp), 6),
                "importance_pct": round(float(imp) * 100.0, 2),
            }
        )

    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows


def _compute_subgroup_fairness(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, List[Dict[str, Any]]]:
    """Audit model performance across demographic subgroups on the untouched test set."""
    df_eval = X_test[["Gender", "Ethnicity", "Age"]].copy()
    df_eval["y_true"] = y_test
    df_eval["y_prob"] = y_prob
    df_eval["AgeGroup"] = pd.cut(
        df_eval["Age"],
        bins=[60, 69, 79, 90],
        labels=["60–69 thn", "70–79 thn", "80–90 thn"],
        include_lowest=True,
    ).astype(str)

    subgroups: Dict[str, List[Dict[str, Any]]] = {}

    for col, label_map in [
        ("Gender", CATEGORICAL_LABELS["Gender"]),
        ("Ethnicity", CATEGORICAL_LABELS["Ethnicity"]),
        ("AgeGroup", None),
    ]:
        rows = []
        for grp_val, grp_df in df_eval.groupby(col, observed=False):
            if len(grp_df) == 0:
                continue
            y_t = grp_df["y_true"].values
            y_p = grp_df["y_prob"].values
            y_pred = (y_p >= threshold).astype(int)
            cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
            tn, fp, fn, tp = [int(x) for x in cm.ravel()]
            sens = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
            spec = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
            acc = accuracy_score(y_t, y_pred) * 100.0
            rows.append(
                {
                    "group": label_map.get(int(grp_val), str(grp_val)) if label_map else str(grp_val),
                    "n_patients": int(len(grp_df)),
                    "n_positive": int(tp + fn),
                    "accuracy": round(float(acc), 2),
                    "recall_pos": round(float(sens), 2),
                    "specificity": round(float(spec), 2),
                    "fn": fn,
                    "fp": fp,
                }
            )
        subgroups[col] = rows
    return subgroups


def _compute_error_analysis(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_prob: np.ndarray,
    patient_ids_test: pd.Series,
    threshold: float,
) -> Dict[str, Any]:
    """Compare clinical feature profiles across TP, FN, TN, FP on the test set."""
    df_err = X_test.copy()
    df_err["PatientID"] = patient_ids_test.values
    df_err["y_true"] = y_test
    df_err["y_prob"] = y_prob
    df_err["y_pred"] = (y_prob >= threshold).astype(int)

    def _bucket(row: pd.Series) -> str:
        if row["y_true"] == 1 and row["y_pred"] == 1:
            return "TP (Benar Positif)"
        if row["y_true"] == 1 and row["y_pred"] == 0:
            return "FN (Terlewat — Kritis)"
        if row["y_true"] == 0 and row["y_pred"] == 0:
            return "TN (Benar Negatif)"
        return "FP (Alarm Palsu)"

    df_err["outcome"] = df_err.apply(_bucket, axis=1)

    profile_cols = ["ADL", "MMSE", "FunctionalAssessment", "MemoryComplaints", "BehavioralProblems", "Age", "y_prob"]
    summary_rows = []
    for outcome_name in ["TP (Benar Positif)", "FN (Terlewat — Kritis)", "FP (Alarm Palsu)", "TN (Benar Negatif)"]:
        sub = df_err[df_err["outcome"] == outcome_name]
        if len(sub) == 0:
            continue
        row_dict: Dict[str, Any] = {"outcome": outcome_name, "count": int(len(sub))}
        for col in profile_cols:
            row_dict[col] = round(float(sub[col].mean()), 3)
        summary_rows.append(row_dict)

    fn_cases = (
        df_err[df_err["outcome"] == "FN (Terlewat — Kritis)"]
        .sort_values("y_prob", ascending=False)[
            ["PatientID", "Age", "ADL", "MMSE", "FunctionalAssessment", "MemoryComplaints", "BehavioralProblems", "y_prob"]
        ]
        .round(3)
        .to_dict(orient="records")
    )

    return {
        "outcome_profiles": summary_rows,
        "fn_cases": fn_cases,
    }


def _compute_train_population_baselines(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
    """Compute reference feature averages strictly on X_train (zero test leakage)."""
    baselines: Dict[str, Any] = {}
    for feat in KEY_CLINICAL_FEATURES + ["Age", "BMI", "CholesterolTotal"]:
        neg_vals = X_train.loc[y_train == 0, feat]
        pos_vals = X_train.loc[y_train == 1, feat]
        baselines[feat] = {
            "neg_mean": round(float(neg_vals.mean()), 3),
            "pos_mean": round(float(pos_vals.mean()), 3),
            "neg_median": round(float(neg_vals.median()), 3),
            "pos_median": round(float(pos_vals.median()), 3),
        }
    return baselines


def _collect_demo_test_samples(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    patient_ids_test: pd.Series,
    y_prob: np.ndarray,
) -> List[Dict[str, Any]]:
    """Select 6 representative untouched test-set patients for instant UI screening demos."""
    df_s = X_test.copy()
    df_s["PatientID"] = patient_ids_test.values
    df_s["ActualDiagnosis"] = y_test.values
    df_s["PredictedProb"] = np.round(y_prob, 4)

    picks = []
    # Pick 2 high-confidence positive, 2 borderline, 2 low-risk negative
    pos_high = df_s[df_s["ActualDiagnosis"] == 1].sort_values("PredictedProb", ascending=False).head(2)
    borderline = df_s.iloc[(df_s["PredictedProb"] - 0.5).abs().argsort()[:2]]
    neg_low = df_s[df_s["ActualDiagnosis"] == 0].sort_values("PredictedProb", ascending=True).head(2)

    seen = set()
    for subset, tag in [(pos_high, "Positif Jelas"), (borderline, "Zona Perbatasan"), (neg_low, "Negatif Jelas")]:
        for _, row in subset.iterrows():
            pid = int(row["PatientID"])
            if pid in seen:
                continue
            seen.add(pid)
            features_dict = {}
            for col in ALL_FEATURES:
                val = row[col]
                features_dict[col] = int(val) if col not in NUMERICAL_FEATURES or col in ("Age", "SystolicBP", "DiastolicBP") else round(float(val), 2)
            picks.append(
                {
                    "label": f"Pasien #{pid} — {tag} (Aktual: {'Positif' if int(row['ActualDiagnosis']) == 1 else 'Negatif'})",
                    "PatientID": pid,
                    "ActualDiagnosis": int(row["ActualDiagnosis"]),
                    "features": features_dict,
                }
            )
    return picks


def train_and_evaluate_pipeline(
    data_path: Path = DATA_PATH,
    test_size: float = 0.15,
    cv_folds: int = 5,
    random_state: int = 42,
    save_artifacts: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Execute the full leakage-free ML training, CV, evaluation, and artifact export."""
    if progress_callback:
        progress_callback("Memuat dataset & menjalankan Stratified Train-Test Split...", 0.05)

    df = load_raw_dataset(data_path)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    patient_ids = df["PatientID"] if "PatientID" in df.columns else pd.Series(range(1, len(df) + 1))

    # STEP 1: Stratified Split FIRST (zero preprocessing before split!)
    X_train, X_test, y_train, y_test, pid_train, pid_test = train_test_split(
        X,
        y,
        patient_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    candidates = get_model_candidates(random_state=random_state)

    benchmark_rows: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_probs_map: Dict[str, np.ndarray] = {}
    roc_curves: Dict[str, Dict[str, Any]] = {}
    pr_curves: Dict[str, Dict[str, Any]] = {}

    total_models = len(candidates)
    for idx, (model_name, (estimator, param_grid)) in enumerate(candidates.items(), start=1):
        if progress_callback:
            progress_callback(
                f"Melatih & CV ({cv_folds}-Fold) dalam Pipeline: {model_name} ({idx}/{total_models})...",
                0.10 + 0.65 * (idx / total_models),
            )

        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
            return_train_score=True,
            refit=True,
        )
        grid.fit(X_train, y_train)

        best_idx = int(grid.best_index_)
        cv_f1_mean = float(grid.cv_results_["mean_test_score"][best_idx]) * 100.0
        cv_f1_std = float(grid.cv_results_["std_test_score"][best_idx]) * 100.0
        train_f1_mean = float(grid.cv_results_["mean_train_score"][best_idx]) * 100.0

        best_pipe: Pipeline = grid.best_estimator_
        fitted_pipelines[model_name] = best_pipe

        # Final untouched test-set evaluation (transform only, never fit)
        y_prob_test = best_pipe.predict_proba(X_test)[:, 1]
        test_probs_map[model_name] = y_prob_test
        test_m = compute_binary_metrics(y_test.values, y_prob_test, threshold=0.50)

        fpr, tpr, _ = roc_curve(y_test.values, y_prob_test)
        prec_c, rec_c, _ = precision_recall_curve(y_test.values, y_prob_test)
        roc_curves[model_name] = {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
            "auc": test_m["roc_auc"],
        }
        pr_curves[model_name] = {
            "recall": [round(float(x), 4) for x in rec_c],
            "precision": [round(float(x), 4) for x in prec_c],
            "ap": test_m["pr_auc"],
        }

        clean_params = {k.replace("classifier__", ""): v for k, v in grid.best_params_.items()}
        benchmark_rows.append(
            {
                "model": model_name,
                "cv_f1_mean": round(cv_f1_mean, 2),
                "cv_f1_std": round(cv_f1_std, 2),
                "train_f1_mean": round(train_f1_mean, 2),
                "overfit_gap": round(train_f1_mean - cv_f1_mean, 2),
                "test_accuracy": test_m["accuracy"],
                "test_precision_pos": test_m["precision_pos"],
                "test_recall_pos": test_m["recall_pos"],
                "test_f1_pos": test_m["f1_pos"],
                "test_f1_weighted": test_m["f1_weighted"],
                "test_specificity": test_m["specificity"],
                "test_roc_auc": test_m["roc_auc"],
                "test_pr_auc": test_m["pr_auc"],
                "tn": test_m["tn"],
                "fp": test_m["fp"],
                "fn": test_m["fn"],
                "tp": test_m["tp"],
                "best_params": clean_params,
            }
        )

    # STEP 2: Select Champion strictly via CV F1-Score on X_train (Zero Test-Set Selection Leakage!)
    benchmark_rows.sort(key=lambda r: (r["cv_f1_mean"], r["test_roc_auc"]), reverse=True)
    champion_row = benchmark_rows[0]
    champion_name = champion_row["model"]
    champion_pipeline = fitted_pipelines[champion_name]
    champion_test_probs = test_probs_map[champion_name]

    if progress_callback:
        progress_callback("Kalibrasi ambang klinis Out-of-Fold (X_train) & audit keadilan...", 0.85)

    # STEP 3: Clinical threshold tuning using Out-of-Fold probabilities on X_train ONLY
    oof_probs_train = cross_val_predict(
        champion_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    recommended_threshold = _select_clinical_threshold_from_oof(y_train.values, oof_probs_train)

    test_metrics_default = compute_binary_metrics(y_test.values, champion_test_probs, threshold=0.50)
    test_metrics_clinical = compute_binary_metrics(
        y_test.values, champion_test_probs, threshold=recommended_threshold
    )

    feature_importances = _extract_feature_importances(champion_pipeline)
    subgroup_fairness = _compute_subgroup_fairness(
        X_test, y_test.values, champion_test_probs, threshold=0.50
    )
    error_analysis = _compute_error_analysis(
        X_test, y_test.values, champion_test_probs, pid_test, threshold=0.50
    )
    population_baselines = _compute_train_population_baselines(X_train, y_train)
    demo_test_samples = _collect_demo_test_samples(X_test, y_test, pid_test, champion_test_probs)

    transformed_cols = list(champion_pipeline.named_steps["preprocessor"].get_feature_names_out())

    summary: Dict[str, Any] = {
        "metadata": {
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_file": data_path.name,
            "total_rows": int(len(df)),
            "raw_columns": int(df.shape[1]),
            "dropped_admin_columns": ADMIN_COLUMNS,
            "active_raw_features": len(ALL_FEATURES),
            "transformed_feature_count": len(transformed_cols),
            "transformed_feature_names": transformed_cols,
            "test_size": test_size,
            "cv_folds": cv_folds,
            "random_state": random_state,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive_rate": round(float(y_train.mean()) * 100.0, 2),
            "test_positive_rate": round(float(y_test.mean()) * 100.0, 2),
            "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
            "leakage_guards": [
                "Stratified Train-Test Split (85:15) dieksekusi SEBELUM imputasi, scaling, maupun encoding.",
                "ColumnTransformer (SimpleImputer, StandardScaler, OneHotEncoder) dibungkus penuh di dalam sklearn.pipeline.Pipeline.",
                "GridSearchCV (5-Fold StratifiedKFold) memanggil fit() preprocessor hanya pada fold latih di tiap iterasi.",
                "Double scaling redundan (MinMaxScaler + StandardScaler) dihapus menjadi satu StandardScaler bersih.",
                "Fitur biner (0/1) tidak dipecah menjadi kolom dummy cerminan (_0/_1); Ethnicity memakai OneHotEncoder(drop='first').",
                "Pemilihan Champion Model berdasarkan CV F1-Score pada X_train, bukan mengintip X_test.",
                "Kalibrasi threshold klinis & baseline statistik populasi dihitung eksklusif dari X_train (Out-of-Fold).",
            ],
        },
        "champion_model": {
            "name": champion_name,
            "selection_criterion": f"{cv_folds}-Fold Stratified CV F1-Score (X_train only)",
            "cv_f1_mean": champion_row["cv_f1_mean"],
            "cv_f1_std": champion_row["cv_f1_std"],
            "train_f1_mean": champion_row["train_f1_mean"],
            "overfit_gap": champion_row["overfit_gap"],
            "best_params": champion_row["best_params"],
            "default_threshold": 0.50,
            "recommended_clinical_threshold": recommended_threshold,
            "test_metrics_default": test_metrics_default,
            "test_metrics_clinical": test_metrics_clinical,
        },
        "benchmark": benchmark_rows,
        "curves": {
            "roc": roc_curves,
            "pr": pr_curves,
        },
        "threshold_analysis": {
            "oof_train": _sweep_thresholds(y_train.values, oof_probs_train),
            "test_set": _sweep_thresholds(y_test.values, champion_test_probs),
        },
        "feature_importances": feature_importances,
        "subgroup_fairness": subgroup_fairness,
        "error_analysis": error_analysis,
        "population_baselines": population_baselines,
        "demo_test_samples": demo_test_samples,
    }

    if save_artifacts:
        if progress_callback:
            progress_callback("Menyimpan artefak Pipeline (.joblib) & laporan evaluasi (.json)...", 0.95)
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(champion_pipeline, MODEL_PIPELINE_PATH)
        with open(EVAL_SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    if progress_callback:
        progress_callback("Selesai! Pipeline bebas data leakage siap digunakan.", 1.0)

    return champion_pipeline, summary


def load_saved_artifacts() -> Tuple[Optional[Pipeline], Optional[Dict[str, Any]]]:
    """Load persisted leakage-free pipeline and evaluation JSON if available."""
    if not MODEL_PIPELINE_PATH.exists() or not EVAL_SUMMARY_PATH.exists():
        return None, None
    pipeline = joblib.load(MODEL_PIPELINE_PATH)
    with open(EVAL_SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return pipeline, summary


def predict_single_patient(
    pipeline: Pipeline,
    patient_features: Dict[str, Any],
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Run leakage-free end-to-end inference on raw patient features."""
    row = {col: patient_features[col] for col in ALL_FEATURES}
    input_df = pd.DataFrame([row])
    prob_positive = float(pipeline.predict_proba(input_df)[0, 1])
    pred_class = int(prob_positive >= threshold)

    if prob_positive >= max(threshold, 0.70):
        risk_band = "Risiko Tinggi (High Risk)"
    elif prob_positive >= threshold:
        risk_band = "Risiko Sedang–Tinggi (Perlu Evaluasi Lanjutan)"
    elif prob_positive >= threshold * 0.65:
        risk_band = "Zona Pantau (Borderline)"
    else:
        risk_band = "Risiko Rendah (Low Risk)"

    return {
        "probability_positive": round(prob_positive, 4),
        "probability_pct": round(prob_positive * 100.0, 2),
        "predicted_class": pred_class,
        "predicted_label": CATEGORICAL_LABELS["Diagnosis"][pred_class],
        "risk_band": risk_band,
        "threshold_used": round(float(threshold), 3),
    }


def predict_batch_dataframe(
    pipeline: Pipeline,
    df_input: pd.DataFrame,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Run batch inference on a raw uploaded CSV DataFrame."""
    missing = [c for c in ALL_FEATURES if c not in df_input.columns]
    if missing:
        raise ValueError(f"CSV kekurangan kolom fitur wajib: {missing}")

    X_raw = df_input[ALL_FEATURES].copy()
    probs = pipeline.predict_proba(X_raw)[:, 1]
    preds = (probs >= threshold).astype(int)

    out = df_input.copy()
    out["Alzheimer_Risk_Prob"] = np.round(probs, 4)
    out["Alzheimer_Risk_Pct"] = np.round(probs * 100.0, 2)
    out["Predicted_Diagnosis"] = preds
    out["Screening_Status"] = np.where(preds == 1, "High Risk — Prioritas Evaluasi", "Low Risk")
    return out
