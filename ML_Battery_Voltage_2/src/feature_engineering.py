"""
Feature engineering for electrode voltage prediction.

Converts raw Materials-Project-style electrode records into a numerical
feature matrix suitable for ML regression, following the feature categories
described in the paper (Step 5 of the Student Implementation Guide):

    A. Elemental / composition properties
    B. Structural features (crystal lattice type, space group)
    C. Battery & composition features (working ion, ion concentration)

IMPORTANT - Data leakage
-------------------------
Several columns in the raw export are *derived from the target voltage*
itself (Gravimetric/Volumetric Energy Density = Capacity x Voltage; Max
Voltage Step; Number of Voltage Steps). These are deliberately EXCLUDED
from the feature set below, because including them would let the model
"cheat" by reading the answer off a disguised copy of it. This is noted
explicitly because the raw CSV does contain them.

IMPORTANT - Feature count
--------------------------
The original paper reports 237 raw features. This dataset's schema differs
from the paper's exact data pull (different export / later Materials
Project snapshot), so the engineered feature count here will NOT be
exactly 237. We report the actual count produced and document the
difference, as the guide instructs (Step 5, page 11-12).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column groups present in mp_full_dataset_with_structure_features.csv
# ---------------------------------------------------------------------------

TARGET_COL = "Average Voltage (V)"

# Columns that are mathematically derived from the target voltage and must
# NEVER be used as input features (data leakage).
LEAKAGE_COLS = [
    "Max Voltage Step (V)",
    "Number of Voltage Steps",
    "Gravimetric Energy Density",
    "Volumetric Energy Density",
]

# Identifier / free-text / bookkeeping columns that carry no generalizable
# numerical signal (formulas as strings, ids, run metadata).
ID_LIKE_COLS = [
    "Framework Formula",
    "Formula (Charged State)",
    "Formula (Discharged State)",
    "Chemical System",
    "Anonymous Formula",
    "Elements Present",
    "Framework Composition",
    "Battery Formula",
    "Stable Entry #",
    "Electrode_entry_id_suffix",
    "Electrode_parameters_run_type",
    "Electrode_data_oxide_type",
    "Electrode_data_aspherical",
    "Electrode_parameters_is_hubbard",
    "Battery Type",          # constant ("insertion") in this dataset
    "space_group_symbol",    # redundant with space_group_number
    "Thermodynamic Type",    # mostly NaN / non-numeric metadata
]

# energy_adjustments_* columns are sparse DFT bookkeeping (MP correction
# scheme metadata), not a material property -> drop.
def _energy_adjustment_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "energy_adjustments" in c]


def _composition_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("Electrode_composition_")]


def _oxidation_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("Electrode_data_oxidation_states_")]


def _hubbard_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("Electrode_parameters_hubbards_")]


NUMERIC_STRUCTURAL_COLS = [
    "space_group_number",
    "lattice_a",
    "lattice_b",
    "lattice_c",
    "lattice_alpha",
    "lattice_beta",
    "lattice_gamma",
    "lattice_volume",
]

# Legitimate composition / energetics features that are NOT derived from
# voltage (independent of the target).
OTHER_NUMERIC_COLS = [
    "Number of Elements",
    "Working-Ion Fraction (Charged)",
    "Working-Ion Fraction (Discharged)",
    "Stability (Charged State)",
    "Stability (Discharged State)",
    "Max Volume Change",
    "Electrode_energy",
    "Electrode_correction",
]

CATEGORICAL_COLS = [
    "Working Ion",
    "crystal_system",
]


def load_raw(path: str) -> pd.DataFrame:
    """Load the raw CSV export."""
    return pd.read_csv(path, low_memory=False)


def build_feature_frame(df: pd.DataFrame, drop_zero_variance: bool = True) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Build the numerical feature matrix X and target vector y from the raw
    electrode dataframe.

    Returns
    -------
    X : pd.DataFrame
        Numerical feature matrix (no NaNs), one-hot encoded categoricals.
    y : pd.Series
        Target average voltage (V).
    report : dict
        Bookkeeping info (feature counts at each stage) for the dataset
        inspection report.
    """
    df = df.copy()
    report: dict = {}

    y = df[TARGET_COL].astype(float)

    comp_cols = _composition_cols(df)
    ox_cols = _oxidation_cols(df)
    hub_cols = _hubbard_cols(df)

    numeric_cols = (
        NUMERIC_STRUCTURAL_COLS
        + OTHER_NUMERIC_COLS
        + comp_cols
        + ox_cols
        + hub_cols
    )
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    X_numeric = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    # Element-presence columns (composition / oxidation / hubbard) are NaN
    # when the element is absent from that compound -> that absence IS the
    # information, so it is filled with 0, not imputed with a mean.
    presence_cols = [c for c in comp_cols + ox_cols + hub_cols if c in X_numeric.columns]
    X_numeric[presence_cols] = X_numeric[presence_cols].fillna(0.0)
    # Any remaining numeric gaps (rare) are filled with the column median.
    X_numeric = X_numeric.fillna(X_numeric.median(numeric_only=True))

    X_categorical = pd.get_dummies(df[CATEGORICAL_COLS].astype(str), prefix=CATEGORICAL_COLS)

    X = pd.concat([X_numeric, X_categorical], axis=1)

    report["raw_columns"] = df.shape[1]
    report["numeric_features_before_cleanup"] = X_numeric.shape[1]
    report["categorical_onehot_features"] = X_categorical.shape[1]
    report["total_features_before_variance_filter"] = X.shape[1]

    if drop_zero_variance:
        variances = X.var(numeric_only=True)
        zero_var_cols = variances[variances == 0].index.tolist()
        X = X.drop(columns=zero_var_cols)
        report["zero_variance_features_dropped"] = len(zero_var_cols)

    report["final_feature_count"] = X.shape[1]
    report["paper_reported_feature_count"] = 237
    report["note"] = (
        "Feature count differs from the paper's reported 237 because this "
        "dataset is a different Materials Project export/schema (296 raw "
        "columns vs. the paper's pull). All voltage-derived columns "
        "(energy density, voltage steps) were excluded to prevent data "
        "leakage. See README for the full column-selection rationale."
    )

    return X, y, report


def get_feature_names(X: pd.DataFrame) -> list[str]:
    return list(X.columns)


if __name__ == "__main__":
    import json

    df = load_raw("../data/raw_voltage_dataset.csv")
    X, y, report = build_feature_frame(df)
    print(json.dumps(report, indent=2))
    print("X shape:", X.shape, "y shape:", y.shape)
