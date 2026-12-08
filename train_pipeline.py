"""CLI entry point to train and evaluate the leakage-free Alzheimer's ML Pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable when executed from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EVAL_SUMMARY_PATH, MODEL_PIPELINE_PATH
from src.pipeline import train_and_evaluate_pipeline


def main() -> None:
    def _log(msg: str, progress: float) -> None:
        print(f"[{int(progress * 100):3d}%] {msg}", flush=True)

    _, summary = train_and_evaluate_pipeline(
        test_size=0.15,
        cv_folds=5,
        random_state=42,
        save_artifacts=True,
        progress_callback=_log,
    )

    meta = summary["metadata"]
    champ = summary["champion_model"]
    tm_def = champ["test_metrics_default"]
    tm_clin = champ["test_metrics_clinical"]

    print("\n" + "=" * 76)
    print("RINGKASAN PELATIHAN PIPELINE BEBAS DATA LEAKAGE (CRISP-DM)")
    print("=" * 76)
    print(
        f"Split Terstratifikasi : Train={meta['train_rows']} ({meta['train_positive_rate']}% positif) | "
        f"Test={meta['test_rows']} ({meta['test_positive_rate']}% positif)"
    )
    print(
        f"Fitur                 : {meta['active_raw_features']} fitur mentah -> "
        f"{meta['transformed_feature_count']} fitur setelah ColumnTransformer"
    )
    print(f"Champion Model        : {champ['name']} (dipilih via {champ['selection_criterion']})")
    print(
        f"CV F1 (X_train)       : {champ['cv_f1_mean']:.2f}% ± {champ['cv_f1_std']:.2f}% "
        f"(Train F1={champ['train_f1_mean']:.2f}%, Gap={champ['overfit_gap']:.2f}%)"
    )
    print(f"Best Hyperparameters  : {champ['best_params']}")
    print("-" * 76)
    print(
        f"Test @ Threshold 0.50 : Acc={tm_def['accuracy']}% | Pos-Recall={tm_def['recall_pos']}% | "
        f"Pos-Prec={tm_def['precision_pos']}% | Pos-F1={tm_def['f1_pos']}% | "
        f"ROC-AUC={tm_def['roc_auc']} | PR-AUC={tm_def['pr_auc']} | FN={tm_def['fn']} | FP={tm_def['fp']}"
    )
    print(
        f"Test @ Clinical {champ['recommended_clinical_threshold']:.2f} : Acc={tm_clin['accuracy']}% | Pos-Recall={tm_clin['recall_pos']}% | "
        f"Pos-Prec={tm_clin['precision_pos']}% | Pos-F1={tm_clin['f1_pos']}% | "
        f"Specificity={tm_clin['specificity']}% | FN={tm_clin['fn']} | FP={tm_clin['fp']}"
    )
    print("-" * 76)
    print("Benchmark 6 Model (diurutkan berdasarkan 5-Fold CV F1 pada X_train):")
    for row in summary["benchmark"]:
        print(
            f"  - {row['model']:28s} | CV-F1={row['cv_f1_mean']:5.2f}±{row['cv_f1_std']:4.2f}% | "
            f"Test-Acc={row['test_accuracy']:5.2f}% | Pos-Rec={row['test_recall_pos']:5.2f}% | "
            f"Pos-F1={row['test_f1_pos']:5.2f}% | AUC={row['test_roc_auc']:.4f} | FN={row['fn']:2d}"
        )
    print("-" * 76)
    print(f"Pipeline disimpan ke : {MODEL_PIPELINE_PATH}")
    print(f"Evaluasi disimpan ke : {EVAL_SUMMARY_PATH}")
    print("=" * 76)


if __name__ == "__main__":
    main()
