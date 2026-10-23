"""
Predict voltage for new materials, and build a voltage-vs-concentration
profile for one electrode (guide Steps 14-15).

FINAL ARCHITECTURE: the Stacking Ensemble (GBR + SVR + KRR -> RidgeCV) is
the recommended production model (see README "Deploying this for material
screening") and is the default here. Individual models (dnn/gbr/svr/krr)
remain selectable for comparison or for a "model disagreement" view.

Usage (from ML_Battery_Voltage/):
    python src/predict.py
"""

from __future__ import annotations

import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from feature_engineering import build_feature_frame, load_raw
from stacking import StackingEnsemble

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")

# Which standalone models need the PLS(80) projection vs. the raw scaled
# features. (The stacking ensemble handles this internally - see below.)
PLS_MODELS = {"svr", "krr"}
RAW_MODELS = {"dnn", "gbr"}


def load_trained_artifacts(model_name: str = "stack"):
    """
    Load the saved scaler, feature columns and a chosen trained model.
    `model_name="stack"` loads the full StackingEnsemble (recommended);
    "dnn"/"gbr"/"svr"/"krr" load one standalone model for comparison.
    """
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    feature_columns = joblib.load(os.path.join(MODELS_DIR, "feature_columns.joblib"))

    if model_name == "stack":
        model = StackingEnsemble.load(MODELS_DIR)
    elif model_name == "dnn":
        import tensorflow as tf

        model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "dnn_model.keras"))
    elif model_name == "gbr":
        model = joblib.load(os.path.join(MODELS_DIR, "gbr_model.joblib"))
    elif model_name == "svr":
        model = joblib.load(os.path.join(MODELS_DIR, "svr_model.joblib"))
    elif model_name == "krr":
        model = joblib.load(os.path.join(MODELS_DIR, "krr_model.joblib"))
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    # "stack" carries its own internal PLS transform; standalone SVR/KRR
    # need the shared one saved by run_pipeline.py.
    pls = None
    if model_name in PLS_MODELS:
        pls = joblib.load(os.path.join(MODELS_DIR, "pls.joblib"))

    return scaler, pls, feature_columns, model


def _materials_to_scaled_features(material_rows: pd.DataFrame, scaler, feature_columns) -> np.ndarray:
    """Shared feature-engineering + scaling step used by every model."""
    rows = material_rows.copy()
    if "Average Voltage (V)" not in rows.columns:
        rows["Average Voltage (V)"] = 0.0

    X_new, _, _ = build_feature_frame(rows, drop_zero_variance=False)
    X_new = X_new.reindex(columns=feature_columns, fill_value=0.0)
    return scaler.transform(X_new)


def predict_voltage(material_rows: pd.DataFrame, model_name: str, scaler, pls, feature_columns, model) -> np.ndarray:
    """
    Predict voltage for one or more new electrode materials, routing
    through the transform that matches `model_name`:
      - "stack" (recommended) -> StackingEnsemble.predict handles its own
        internal PLS transform for the SVR/KRR base models.
      - "dnn" / "gbr" -> scaled raw features (196-dim)
      - "svr" / "krr" -> PLS(80) projection of the scaled raw features

    `material_rows` must have the same raw columns as the original
    dataset (missing composition/oxidation columns default to "element
    absent", which is correct for a never-seen element).
    """
    X_scaled = _materials_to_scaled_features(material_rows, scaler, feature_columns)

    if model_name == "stack":
        preds = model.predict(X_scaled)
    elif model_name in PLS_MODELS:
        X_input = pls.transform(X_scaled)
        preds = model.predict(X_input)
    else:
        preds = model.predict(X_scaled)

    return np.asarray(preds).ravel()


def predict_with_model_agreement(material_rows: pd.DataFrame, scaler, feature_columns, stack: StackingEnsemble) -> pd.DataFrame:
    """
    Screening-tool-style output: the ensemble's prediction PLUS each base
    model's individual prediction, so a user can see how much the three
    models agree. A wide spread across gbr/svr/krr is a useful signal that
    a candidate's prediction is less trustworthy (e.g. an unusual
    composition far from anything in the training data) even when the
    ensemble number alone looks fine. See README "Deploying this for
    material screening".
    """
    X_scaled = _materials_to_scaled_features(material_rows, scaler, feature_columns)
    base = stack.base_predictions(X_scaled)
    ensemble_pred = stack.predict(X_scaled)

    out = material_rows[["Framework Formula", "Working Ion"]].reset_index(drop=True).copy()
    out["Predicted Voltage (V) [Ensemble]"] = ensemble_pred
    out["  - GBR"] = base["gbr"]
    out["  - SVR"] = base["svr"]
    out["  - KRR"] = base["krr"]
    out["Model spread (max-min)"] = np.ptp(np.column_stack([base["gbr"], base["svr"], base["krr"]]), axis=1)
    return out


def demo_predict_new_materials(model_name: str = "stack"):
    """Predict voltage for a handful of materials held out from the raw file."""
    df = load_raw(os.path.join(DATA_DIR, "raw_voltage_dataset.csv"))
    sample = df.sample(5, random_state=7)

    scaler, pls, feature_columns, model = load_trained_artifacts(model_name)

    if model_name == "stack":
        out = predict_with_model_agreement(sample, scaler, feature_columns, model)
        out.insert(2, "Average Voltage (V) [DFT]", sample["Average Voltage (V)"].values)
        print(f"\n=== New-material prediction demo (Stacking Ensemble + per-model agreement) ===")
        print(out.to_string(index=False))
    else:
        preds = predict_voltage(sample, model_name, scaler, pls, feature_columns, model)
        out = sample[["Framework Formula", "Working Ion", "Average Voltage (V)"]].copy()
        out[f"Predicted Voltage (V) [{model_name.upper()}]"] = preds
        print(f"\n=== New-material prediction demo ({model_name.upper()}) ===")
        print(out.to_string(index=False))

    out.to_csv(os.path.join(RESULTS_DIR, "new_material_predictions_demo.csv"), index=False)


def demo_voltage_profile(framework_formula: str = "MnBO3", working_ion: str = "Li", model_name: str = "stack"):
    """
    Build a voltage-vs-concentration profile for one electrode material by
    predicting the voltage of each of its known intercalation steps and
    comparing against the DFT-derived reference values already in the
    dataset (guide Step 14, page 22).
    """
    df = load_raw(os.path.join(DATA_DIR, "raw_voltage_dataset.csv"))
    material_rows = df[
        (df["Framework Formula"] == framework_formula) & (df["Working Ion"] == working_ion)
    ].sort_values("Working-Ion Fraction (Discharged)")

    if material_rows.empty:
        print(f"No rows found for {framework_formula} / {working_ion}")
        return

    scaler, pls, feature_columns, model = load_trained_artifacts(model_name)
    preds = predict_voltage(material_rows, model_name, scaler, pls, feature_columns, model)

    profile = pd.DataFrame(
        {
            "ion_concentration_x": material_rows["Working-Ion Fraction (Discharged)"].values,
            "dft_reference_voltage_V": material_rows["Average Voltage (V)"].values,
            "ml_predicted_voltage_V": preds,
        }
    )
    label = "Stacking Ensemble" if model_name == "stack" else model_name.upper()
    print(f"\n=== Voltage profile: {framework_formula} ({working_ion}), model={label} ===")
    print(profile.to_string(index=False))
    profile.to_csv(os.path.join(RESULTS_DIR, f"voltage_profile_{framework_formula}_{working_ion}.csv"), index=False)

    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.plot(profile["ion_concentration_x"], profile["dft_reference_voltage_V"], "o-", label="DFT (reference)")
    plt.plot(profile["ion_concentration_x"], profile["ml_predicted_voltage_V"], "s--", label=f"ML ({label}) predicted")
    plt.xlabel(f"{working_ion} concentration (x)")
    plt.ylabel("Voltage (V)")
    plt.title(f"Voltage Profile: {framework_formula} ({working_ion})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(RESULTS_DIR, "plots", f"voltage_profile_{framework_formula}_{working_ion}.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    # Stacking Ensemble is the recommended production model (see README).
    demo_predict_new_materials(model_name="stack")
    demo_voltage_profile("MnBO3", "Li", model_name="stack")
