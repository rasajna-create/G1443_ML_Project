"""
End-to-end pipeline runner: data -> features -> per-model preprocessing ->
models -> stacking ensemble -> evaluation -> plots -> saved artifacts.

FINAL ARCHITECTURE (see README for the full ablation study and reasoning):

  - DNN and Gradient Boosting train on the full scaled raw feature set
    (196 features) - neither is distance-based, so they are not hurt by
    high-dimensional sparse inputs the way SVR/KRR are.
  - SVR and KRR (RBF-kernel, distance-based) train on PLS(80) components -
    supervised dimensionality reduction, re-tuned via joint grid search
    over (n_components, C/gamma or alpha/gamma).
  - PRODUCTION MODEL: a stacking ensemble (GBR + SVR + KRR -> RidgeCV
    meta-learner, trained on out-of-fold base predictions to avoid
    leakage) outperforms every individual model and is recommended for a
    screening tool (see README "Deploying this for material screening").
    DNN is evaluated for completeness but excluded from the ensemble -
    it added no accuracy benefit over GBR alone.

Run from the ML_Battery_Voltage/ directory:
    python src/run_pipeline.py
"""

from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from feature_engineering import build_feature_frame, load_raw
from preprocessing import build_dual_pipeline
from models import build_dnn, build_krr, build_svr, train_dnn
from stacking import StackingEnsemble
from evaluation import evaluate_model, plot_loss_curves, plot_model_comparison, plot_predictions
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ---- Step 2-4: load, inspect, clean -----------------------------------
    print("=" * 60)
    print("STEP 1: Loading raw dataset")
    print("=" * 60)
    raw_path = os.path.join(DATA_DIR, "raw_voltage_dataset.csv")
    df = load_raw(raw_path)
    print(f"Raw shape: {df.shape}")

    df_clean = df.drop_duplicates()
    df_clean = df_clean[df_clean["Average Voltage (V)"].notna()]
    cleaned_path = os.path.join(DATA_DIR, "cleaned_voltage_dataset.csv")
    df_clean.to_csv(cleaned_path, index=False)
    print(f"Cleaned shape: {df_clean.shape} -> saved to {cleaned_path}")

    # ---- Step 5: feature engineering --------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2: Feature engineering")
    print("=" * 60)
    X, y, feat_report = build_feature_frame(df_clean)
    print(json.dumps(feat_report, indent=2))
    X.to_csv(os.path.join(DATA_DIR, "processed_features.csv"), index=False)

    # ---- Step 6-8: scaling + PLS(80) for SVR/KRR ---------------------------
    print("\n" + "=" * 60)
    print("STEP 3: Scaling + PLS(80) for SVR/KRR (raw scaled for DNN/GBR)")
    print("=" * 60)
    data, artifacts = build_dual_pipeline(X, y, n_pls_components=80)
    y_train, y_test = data["y_train"], data["y_test"]
    X_train_raw, X_test_raw = data["raw_scaled"]["X_train"], data["raw_scaled"]["X_test"]
    X_train_pls, X_test_pls = data["pls"]["X_train"], data["pls"]["X_test"]
    print(f"raw_scaled: train {X_train_raw.shape}, test {X_test_raw.shape}")
    print(f"pls:        train {X_train_pls.shape}, test {X_test_pls.shape}")

    joblib.dump(artifacts["scaler"], os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(artifacts["pls"], os.path.join(MODELS_DIR, "pls.joblib"))
    joblib.dump(list(X.columns), os.path.join(MODELS_DIR, "feature_columns.joblib"))

    # ---- DNN (raw scaled features) - evaluated, NOT used in the ensemble --
    print("\n" + "=" * 60)
    print("STEP 4: Training DNN (raw scaled features) - for comparison only")
    print("=" * 60)
    dnn = build_dnn(input_dim=X_train_raw.shape[1])
    history = train_dnn(dnn, X_train_raw, y_train, epochs=100, batch_size=32, verbose=0)
    y_pred_dnn = dnn.predict(X_test_raw, verbose=0).ravel()
    dnn.save(os.path.join(MODELS_DIR, "dnn_model.keras"))
    plot_loss_curves(history, save_path=os.path.join(PLOTS_DIR, "dnn_loss_curve.png"))

    # ---- Gradient Boosting (raw scaled features) ---------------------------
    print("\n" + "=" * 60)
    print("STEP 5: Training Gradient Boosting (raw scaled features)")
    print("=" * 60)
    gbr = HistGradientBoostingRegressor(random_state=42, max_iter=300)
    gbr.fit(X_train_raw, y_train)
    y_pred_gbr = gbr.predict(X_test_raw)
    joblib.dump(gbr, os.path.join(MODELS_DIR, "gbr_model.joblib"))

    # ---- SVR (PLS(80) features) --------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 6: Training SVR (PLS-80 features)")
    print("=" * 60)
    svr = build_svr()  # re-tuned defaults: C=50, gamma=0.003
    svr.fit(X_train_pls, y_train)
    y_pred_svr = svr.predict(X_test_pls)
    joblib.dump(svr, os.path.join(MODELS_DIR, "svr_model.joblib"))

    # ---- KRR (PLS(80) features) --------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 7: Training KRR (PLS-80 features)")
    print("=" * 60)
    krr = build_krr()  # re-tuned defaults: alpha=0.01, gamma=0.003
    krr.fit(X_train_pls, y_train)
    y_pred_krr = krr.predict(X_test_pls)
    joblib.dump(krr, os.path.join(MODELS_DIR, "krr_model.joblib"))

    # ---- Stacking ensemble (PRODUCTION MODEL) ------------------------------
    print("\n" + "=" * 60)
    print("STEP 8: Training stacking ensemble (GBR + SVR + KRR -> RidgeCV)")
    print("=" * 60)
    stack = StackingEnsemble(n_pls_components=80, svr_C=50.0, svr_gamma=0.003, krr_alpha=0.01, krr_gamma=0.003)
    stack.fit(X_train_raw, y_train)
    y_pred_stack = stack.predict(X_test_raw)
    stack.save(MODELS_DIR)
    print("Meta-learner weights (gbr, svr, krr):", stack.meta_.coef_, "intercept:", stack.meta_.intercept_)

    # ---- Evaluate + plot ----------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 9: Evaluation")
    print("=" * 60)
    results = []
    results.append(evaluate_model(y_test, y_pred_dnn, "DNN (raw scaled)"))
    results.append(evaluate_model(y_test, y_pred_gbr, "Gradient Boosting (raw scaled)"))
    results.append(evaluate_model(y_test, y_pred_svr, "SVR (PLS-80)"))
    results.append(evaluate_model(y_test, y_pred_krr, "KRR (PLS-80)"))
    results.append(evaluate_model(y_test, y_pred_stack, "Stacking Ensemble (GBR+SVR+KRR)"))
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"), index=False)
    print("\n", results_df)

    plot_predictions(y_test, y_pred_dnn, "DNN", os.path.join(PLOTS_DIR, "dnn_actual_vs_predicted.png"))
    plot_predictions(y_test, y_pred_gbr, "Gradient Boosting", os.path.join(PLOTS_DIR, "gbr_actual_vs_predicted.png"))
    plot_predictions(y_test, y_pred_svr, "SVR", os.path.join(PLOTS_DIR, "svr_actual_vs_predicted.png"))
    plot_predictions(y_test, y_pred_krr, "KRR", os.path.join(PLOTS_DIR, "krr_actual_vs_predicted.png"))
    plot_predictions(y_test, y_pred_stack, "Stacking Ensemble", os.path.join(PLOTS_DIR, "stack_actual_vs_predicted.png"))
    plot_model_comparison(results_df, os.path.join(PLOTS_DIR, "model_comparison.png"))

    predictions_df = pd.DataFrame(
        {
            "y_true": y_test,
            "y_pred_dnn": y_pred_dnn,
            "y_pred_gbr": y_pred_gbr,
            "y_pred_svr": y_pred_svr,
            "y_pred_krr": y_pred_krr,
            "y_pred_stack": y_pred_stack,
        }
    )
    predictions_df.to_csv(os.path.join(RESULTS_DIR, "predictions.csv"), index=False)

    print("\nAll models, metrics and plots saved under models/ and results/.")
    print("Production model (recommended for a screening tool): Stacking Ensemble.")


if __name__ == "__main__":
    main()
