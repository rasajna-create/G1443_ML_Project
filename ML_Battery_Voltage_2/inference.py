"""
Inference layer for the electrode-voltage web app.

Loads the trained stacking ensemble (GBR + SVR + KRR -> RidgeCV) and exposes
three operations to the Flask app:

  * profile(formula, ion)  - predict every known DFT entry for one material
  * template(row_id)       - the full feature description of one known entry
  * predict_custom(dict)   - predict one user-defined candidate

Design notes
------------
* TensorFlow / the DNN is deliberately NOT loaded. The production model is the
  stacking ensemble, which only needs scikit-learn.
* The research code (feature_engineering.build_feature_frame) fills NaNs with the
  median of the *batch it is given*. For a single new row that median is itself NaN,
  so we do not call it at request time. Instead:
    - known materials use features pre-computed ONCE by scripts/build_lookup.py
      with the project's own feature_engineering code, and
    - custom candidates start from the training means (scaler.mean_) for numeric
      columns and 0 for element-presence / one-hot columns, then apply the user's edits.
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models"))
DEPLOY_DIR = os.environ.get("DEPLOY_DATA_DIR", os.path.join(BASE_DIR, "deploy_data"))

sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from stacking import StackingEnsemble  # noqa: E402

# Column-name prefixes produced by feature_engineering.build_feature_frame
ION_PREFIX = "Working Ion_"
CRYSTAL_PREFIX = "crystal_system_"
COMP_PREFIX = "Electrode_composition_"
OX_PREFIX = "Electrode_data_oxidation_states_"
HUB_PREFIX = "Electrode_parameters_hubbards_"

# Rule-of-thumb thresholds on the spread (max - min) of the three base models.
# They are NOT calibrated; see DEPLOY.md for how to calibrate them on your holdout set.
AGREE_HIGH = float(os.environ.get("AGREE_HIGH_V", "0.15"))
AGREE_LOW = float(os.environ.get("AGREE_LOW_V", "0.40"))
OOD_SIGMA = float(os.environ.get("OOD_SIGMA", "8"))

REQUIRED_MODEL_FILES = [
    "scaler.joblib",
    "feature_columns.joblib",
    "stack_pls.joblib",
    "stack_gbr.joblib",
    "stack_svr.joblib",
    "stack_krr.joblib",
    "stack_meta.joblib",
]


class LookupUnavailable(RuntimeError):
    """Raised when the pre-computed known-material data is not deployed."""


def _assert_real_file(path: str) -> None:
    """Fail loudly if a file is missing or is a Git LFS pointer instead of real data."""
    if not os.path.isfile(path):
        raise RuntimeError(f"Required file not found: {path}")
    with open(path, "rb") as fh:
        head = fh.read(64)
    if head.startswith(b"version https://git-lfs"):
        raise RuntimeError(
            f"{path} is a Git LFS pointer, not the real file. Render cloned the repo without "
            "LFS content. Stop tracking this file with LFS (git lfs untrack) and commit it normally."
        )


def _num(v):
    """float -> JSON-safe float (None if NaN/inf)."""
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _round(v: float) -> float:
    return float(f"{float(v):.8g}")


def _parse(value, field: str):
    """None or '' -> None; otherwise a finite float, else ValueError."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{field}' must be a number.") from None
    if not math.isfinite(f):
        raise ValueError(f"'{field}' must be a finite number.")
    return f


def _pretty(name: str) -> str:
    s = name.replace("_", " ")
    return s[:1].upper() + s[1:]


class Predictor:
    def __init__(self) -> None:
        for fname in REQUIRED_MODEL_FILES:
            _assert_real_file(os.path.join(MODELS_DIR, fname))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
            self.columns = [str(c) for c in joblib.load(os.path.join(MODELS_DIR, "feature_columns.joblib"))]
            self.stack = StackingEnsemble.load(MODELS_DIR)

        # An sklearn version mismatch between training and deployment is the most likely
        # silent failure, so surface it prominently (logs + /api/health).
        self.load_warnings = [
            f"{w.category.__name__}: {w.message}" for w in caught if "Version" in w.category.__name__
        ]
        for msg in self.load_warnings:
            print(f"[model load warning] {msg}", file=sys.stderr, flush=True)

        n = len(self.columns)
        mean = np.asarray(self.scaler.mean_, dtype=np.float64)
        scale = np.asarray(self.scaler.scale_, dtype=np.float64)
        if mean.shape[0] != n:
            raise RuntimeError(
                f"scaler expects {mean.shape[0]} features but feature_columns.joblib lists {n}. "
                "These artifacts come from different training runs."
            )
        self._mean, self._scale = mean, scale
        self._scaler_has_names = hasattr(self.scaler, "feature_names_in_")

        self.idx = {c: i for i, c in enumerate(self.columns)}

        def group(prefix: str) -> dict:
            return {c[len(prefix):]: c for c in self.columns if c.startswith(prefix)}

        self.ion_cols = group(ION_PREFIX)
        self.crystal_cols = group(CRYSTAL_PREFIX)
        self.comp_cols = group(COMP_PREFIX)
        self.ox_cols = group(OX_PREFIX)
        self.hub_cols = group(HUB_PREFIX)

        grouped = set()
        for g in (self.ion_cols, self.crystal_cols, self.comp_cols, self.ox_cols, self.hub_cols):
            grouped.update(g.values())
        self.numeric_cols = [c for c in self.columns if c not in grouped]
        self.numeric_set = set(self.numeric_cols)

        # Defaults: training mean for numeric, 0 for presence/one-hot columns, then the
        # most common working ion and crystal system switched on.
        self.defaults = np.zeros(n, dtype=np.float64)
        for c in self.numeric_cols:
            self.defaults[self.idx[c]] = mean[self.idx[c]]
        self.default_ion = self._most_common(self.ion_cols)
        self.default_crystal = self._most_common(self.crystal_cols)
        if self.default_ion:
            self.defaults[self.idx[self.ion_cols[self.default_ion]]] = 1.0
        if self.default_crystal:
            self.defaults[self.idx[self.crystal_cols[self.default_crystal]]] = 1.0

        self._load_lookup()

    # ------------------------------------------------------------------ setup
    def _most_common(self, cols: dict):
        if not cols:
            return None
        return max(cols, key=lambda k: self._mean[self.idx[cols[k]]])

    def _load_lookup(self) -> None:
        self.features = None
        self.meta = None
        self.catalog = []
        self._by_key = {}

        meta_path = os.path.join(DEPLOY_DIR, "lookup_meta.csv")
        feat_path = os.path.join(DEPLOY_DIR, "lookup_features.npy")
        cols_path = os.path.join(DEPLOY_DIR, "lookup_columns.json")
        if not (os.path.isfile(meta_path) and os.path.isfile(feat_path) and os.path.isfile(cols_path)):
            print("[lookup] deploy_data/ not found - 'Known material' tab disabled.", file=sys.stderr, flush=True)
            return
        for p in (meta_path, feat_path, cols_path):
            _assert_real_file(p)

        with open(cols_path, "r", encoding="utf-8") as fh:
            stored_cols = json.load(fh)
        if stored_cols != self.columns:
            raise RuntimeError(
                "deploy_data/lookup_columns.json does not match models/feature_columns.joblib. "
                "Re-run scripts/build_lookup.py after retraining."
            )

        meta = pd.read_csv(meta_path)
        feats = np.load(feat_path)
        if feats.shape != (len(meta), len(self.columns)):
            raise RuntimeError(f"lookup_features.npy has shape {feats.shape}, expected {(len(meta), len(self.columns))}.")

        meta["formula"] = meta["formula"].astype(str).str.strip()
        meta["ion"] = meta["ion"].astype(str).str.strip()
        meta["_pos"] = np.arange(len(meta))
        meta["_f"] = meta["formula"].str.lower()
        meta["_i"] = meta["ion"].str.lower()
        ordered = meta.sort_values(["x", "dft_voltage"], kind="mergesort", na_position="last")
        self._by_key = {k: g["_pos"].to_numpy() for k, g in ordered.groupby(["_f", "_i"], sort=False)}

        by_formula = meta.groupby("formula")["ion"].agg(lambda s: sorted(set(s)))
        self.catalog = [[f, ions] for f, ions in sorted(by_formula.items())]

        self.features = feats.astype(np.float64)
        self.meta = meta.reset_index(drop=True)

    # --------------------------------------------------------------- core math
    def _scale_rows(self, X: np.ndarray) -> np.ndarray:
        if self._scaler_has_names:
            return self.scaler.transform(pd.DataFrame(X, columns=self.columns))
        return self.scaler.transform(X)

    def _predict_rows(self, X: np.ndarray):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Xs = self._scale_rows(X)
        base = self.stack.base_predictions(Xs)
        stacked = np.column_stack([base["gbr"], base["svr"], base["krr"]])
        ensemble = self.stack.meta_.predict(stacked)
        return {
            "ensemble": np.asarray(ensemble).ravel(),
            "gbr": np.asarray(base["gbr"]).ravel(),
            "svr": np.asarray(base["svr"]).ravel(),
            "krr": np.asarray(base["krr"]).ravel(),
            "spread": np.ptp(stacked, axis=1),
        }, Xs

    @staticmethod
    def _agreement(spread: float) -> str:
        if spread <= AGREE_HIGH:
            return "high"
        if spread <= AGREE_LOW:
            return "medium"
        return "low"

    # ------------------------------------------------------------- public API
    def health(self) -> dict:
        import sklearn

        return {
            "status": "ok",
            "features": len(self.columns),
            "lookup_entries": 0 if self.meta is None else int(len(self.meta)),
            "sklearn": sklearn.__version__,
            "load_warnings": self.load_warnings,
        }

    def schema(self) -> dict:
        numeric = [
            {
                "name": c,
                "default": _round(self._mean[self.idx[c]]),
                "std": _round(self._scale[self.idx[c]]),
            }
            for c in self.numeric_cols
        ]
        elements = sorted(set(self.comp_cols) | set(self.ox_cols) | set(self.hub_cols))
        return {
            "working_ions": sorted(self.ion_cols),
            "crystal_systems": sorted(self.crystal_cols),
            "default_ion": self.default_ion,
            "default_crystal_system": self.default_crystal,
            "numeric": numeric,
            "elements": elements,
            "has_lookup": self.features is not None,
            "n_features": len(self.columns),
        }

    def materials(self) -> list:
        if self.features is None:
            raise LookupUnavailable("Known-material data is not deployed (deploy_data/ is missing).")
        return self.catalog

    def profile(self, formula: str, ion: str) -> dict:
        if self.features is None:
            raise LookupUnavailable("Known-material data is not deployed (deploy_data/ is missing).")
        key = (formula.strip().lower(), ion.strip().lower())
        rows = self._by_key.get(key)
        if rows is None:
            raise KeyError(f"No entries for {formula} with {ion} in the dataset.")

        out, _ = self._predict_rows(self.features[rows])
        m = self.meta.iloc[rows]
        steps = []
        for j, r in enumerate(rows):
            steps.append(
                {
                    "id": int(r),
                    "x": _num(m["x"].iloc[j]),
                    "dft": _num(m["dft_voltage"].iloc[j]),
                    "ensemble": _num(out["ensemble"][j]),
                    "gbr": _num(out["gbr"][j]),
                    "svr": _num(out["svr"][j]),
                    "krr": _num(out["krr"][j]),
                    "spread": _num(out["spread"][j]),
                }
            )

        dft = m["dft_voltage"].to_numpy(dtype=float)
        ok = np.isfinite(dft)
        err = np.abs(out["ensemble"] - dft)
        return {
            "formula": m["formula"].iloc[0],
            "ion": m["ion"].iloc[0],
            "summary": {
                "entries": int(len(rows)),
                "mean_predicted": _num(np.mean(out["ensemble"])),
                "mean_dft": _num(np.mean(dft[ok])) if ok.any() else None,
                "mae": _num(np.mean(err[ok])) if ok.any() else None,
            },
            "steps": steps,
        }

    def _describe(self, vec: np.ndarray) -> dict:
        def pick(cols: dict):
            best, best_v = None, 0.5
            for name, c in cols.items():
                v = vec[self.idx[c]]
                if v > best_v:
                    best, best_v = name, v
            return best

        elements = []
        for sym in sorted(set(self.comp_cols) | set(self.ox_cols) | set(self.hub_cols)):
            amount = vec[self.idx[self.comp_cols[sym]]] if sym in self.comp_cols else 0.0
            ox = vec[self.idx[self.ox_cols[sym]]] if sym in self.ox_cols else 0.0
            hub = vec[self.idx[self.hub_cols[sym]]] if sym in self.hub_cols else 0.0
            if amount or ox or hub:
                elements.append(
                    {"symbol": sym, "amount": _round(amount), "oxidation": _round(ox), "hubbard": _round(hub)}
                )
        elements.sort(key=lambda e: -(e["amount"] or 0))
        return {
            "working_ion": pick(self.ion_cols),
            "crystal_system": pick(self.crystal_cols),
            "numeric": {c: _round(vec[self.idx[c]]) for c in self.numeric_cols},
            "elements": elements,
        }

    def template(self, row_id: int) -> dict:
        if self.features is None:
            raise LookupUnavailable("Known-material data is not deployed (deploy_data/ is missing).")
        if not 0 <= row_id < len(self.meta):
            raise KeyError(f"No dataset entry with id {row_id}.")
        d = self._describe(self.features[row_id])
        row = self.meta.iloc[row_id]
        d.update({"id": int(row_id), "formula": row["formula"], "ion": row["ion"]})
        return d

    def predict_custom(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")

        vec = self.defaults.copy()
        base = vec.copy()
        warns: list[str] = []

        # --- one-hot categoricals -------------------------------------------------
        for key, cols, label in (
            ("working_ion", self.ion_cols, "working ion"),
            ("crystal_system", self.crystal_cols, "crystal system"),
        ):
            choice = payload.get(key)
            if choice in (None, ""):
                continue
            if choice not in cols:
                raise ValueError(f"Unknown {label} '{choice}'. Supported: {', '.join(sorted(cols))}.")
            for c in cols.values():
                vec[self.idx[c]] = 0.0
            vec[self.idx[cols[choice]]] = 1.0

        # --- numeric features -----------------------------------------------------
        numeric = payload.get("numeric") or {}
        if not isinstance(numeric, dict):
            raise ValueError("'numeric' must be an object of feature name -> value.")
        for name, raw in numeric.items():
            if name not in self.numeric_set:
                raise ValueError(f"Unknown feature '{name}'.")
            v = _parse(raw, name)
            if v is not None:
                vec[self.idx[name]] = v

        # --- elements (composition, oxidation state, Hubbard U) -------------------
        elements = payload.get("elements")
        if elements is not None:
            if not isinstance(elements, list):
                raise ValueError("'elements' must be a list.")
            for cols in (self.comp_cols, self.ox_cols, self.hub_cols):
                for c in cols.values():
                    vec[self.idx[c]] = 0.0
            unknown, seen = [], 0
            for e in elements:
                if not isinstance(e, dict):
                    raise ValueError("Each element must be an object.")
                sym = str(e.get("symbol", "")).strip()
                if not sym:
                    continue
                sym = sym[:1].upper() + sym[1:].lower()
                known = sym in self.comp_cols or sym in self.ox_cols or sym in self.hub_cols
                if not known:
                    unknown.append(sym)
                    continue
                amount = _parse(e.get("amount"), f"{sym} amount")
                ox = _parse(e.get("oxidation"), f"{sym} oxidation state")
                hub = _parse(e.get("hubbard"), f"{sym} Hubbard U")
                if sym in self.comp_cols and amount is not None:
                    vec[self.idx[self.comp_cols[sym]]] = amount
                    seen += 1
                if sym in self.ox_cols and ox is not None:
                    vec[self.idx[self.ox_cols[sym]]] = ox
                if sym in self.hub_cols and hub is not None:
                    vec[self.idx[self.hub_cols[sym]]] = hub
            if unknown:
                warns.append(
                    f"Not in the training data and ignored: {', '.join(unknown)}. "
                    "The model has no features for these elements."
                )
            if seen == 0:
                warns.append("No element amounts were entered, so every composition feature is zero.")

        if not np.all(np.isfinite(vec)):
            raise ValueError("Input produced non-finite feature values.")

        out, Xs = self._predict_rows(vec)

        # Warn about numeric inputs that were changed and sit far outside the training range.
        far = []
        for c in self.numeric_cols:
            i = self.idx[c]
            if vec[i] != base[i] and abs(Xs[0, i]) > OOD_SIGMA:
                far.append((abs(Xs[0, i]), c))
        for z, c in sorted(far, reverse=True)[:5]:
            warns.append(
                f"{_pretty(c)} is {z:.0f} standard deviations from the training average; "
                "the model has seen few examples like this."
            )

        spread = float(out["spread"][0])
        return {
            "ensemble": float(out["ensemble"][0]),
            "models": {k: float(out[k][0]) for k in ("gbr", "svr", "krr")},
            "spread": spread,
            "agreement": self._agreement(spread),
            "warnings": warns,
        }
