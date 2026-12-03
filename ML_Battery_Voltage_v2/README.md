# Electrode Voltage Predictor (v2)

Predicts the average intercalation voltage of battery electrode materials from composition, working ion and crystal
structure (**lite** model), and optionally from DFT outputs as well (**full** model). It returns a calibrated 90%
interval, a confidence tier and plain-language warnings, and it serves a lookup of the known materials.

Working ions: Li, Na, K, Mg, Ca, Zn, Al, Y. Data: 6,683 Materials Project electrode entries.

> **Honest summary.** Under strict evaluation (no near-duplicate hosts shared between train and test) the lite model is a
> **coarse screening tool** (blind R² 0.62, typical miss 0.53 V). The full model is considerably better (blind R² 0.81,
> typical miss 0.40 V) but still a screening tool: confirm promising candidates with DFT.

---

## 1. Quick start

```bash
pip install -r requirements.txt          # tested on Python 3.13 and 3.14 ; data/raw.csv must exist for training and for two tests
pytest tests                             # expect: 33 passed
uvicorn api.main:app --port 8000         # then open http://127.0.0.1:8000/docs
```

* **Windows:** use `uvicorn`. `gunicorn` does not run on Windows (it needs the Unix-only `fcntl` module). `gunicorn` and
  `render.yaml` are for deployment on Linux hosts such as Render.
* `data/raw.csv` is your original dataset (`mp_full_dataset_with_structure_features.csv`), renamed.
* In `/docs`, a POST endpoint needs a JSON body (press **Try it out**). Opening `/predict` in the address bar gives
  "Method Not Allowed" because browsers send GET.

### Example request (`POST /predict`)

```json
{
  "working_ion": "Li",
  "framework_composition": {"Fe": 1, "P": 1, "O": 4},
  "ion_per_fu_discharged": 1,
  "space_group_number": 62, "crystal_system": "orthorhombic",
  "lattice_a": 5.0, "lattice_b": 6.0, "lattice_c": 7.0,
  "lattice_alpha": 90, "lattice_beta": 90, "lattice_gamma": 90
}
```

The response contains the voltage, `interval_90`, `confidence` (tier and typical error), `model_spread_V`, base-model
predictions, `applicability`, `ion_context`, `screening_hint`, `tool_grade`, `model_used` (lite or full), `warnings`,
`model_version`, and the derived fields (cell volume, number of elements, ion fraction).

To use the **full** model, add a `dft` object (energy above hull for both states, electrode energy, electrode
correction, max volume change) with `computed_for_ion` equal to the working ion. If the DFT values were computed for a
different ion, the API falls back to lite and says so in `warnings`.

---

## 2. Order to run everything

| # | Command | What it does | Needs | Writes |
|---|---|---|---|---|
| 1 | `python -m src.features` | Builds the feature table | `data/raw.csv` | `data/features.parquet` |
| 2 | `python -m src.exp1_baseline_ablation` | Paper baseline, feature ablation, Na/K hold-out | step 1 | `results/exp1_*.csv` |
| 3 | `python -m src.exp2_tune` | Optuna search, test-blind. No brackets: `python -m src.exp2_tune` tunes both tiers, or give one word (`lite` / `full`) | step 1 | `results/best_params.json` |
| 4 | `python -m src.exp3_final` | Stack ablation, blind test, breakdowns, saves models | steps 1, 3 | `models/*/model.joblib`, `results/exp3_*` |
| 5 | `python -m src.exp4_uncertainty` | Recalibrates intervals, tiers, domain check from out-of-fold predictions (~15 min, no retraining) | step 4 | updates the model files, `results/exp4_*` |
| 6 | `python -m src.exp4b_screening` | Adds coverage-by-true-voltage and high/low-voltage call quality | step 5 | updates the model files, `results/exp4_screening.json` |
| 7 | `python -m src.precompute` | Predictions for every known material | step 4 (and 5/6) | `data/known_materials.parquet` |
| 8 | `pytest tests` | All tests | all of the above | none |

Steps 2 to 6 take a long time on a laptop (tuning and nested CV are the slow parts). The delivered zip already contains
trained models, so you only need steps 5 to 8 if you want to recalibrate on your own machine.

---

## 3. Project layout

```
README.md  requirements.txt  requirements-dev.txt  gunicorn.conf.py  render.yaml
data/    raw.csv  features.parquet  known_materials.parquet
models/  lite/model.joblib  full/model.joblib
results/ exp1_*.csv  exp2*.log  best_params.json  exp3_*  exp4_*  (reports, one file per experiment)
src/     config.py  features.py  lib.py  stack.py
         exp1_baseline_ablation.py  exp2_tune.py  exp3_final.py  exp4_uncertainty.py  exp4b_screening.py  precompute.py
api/     schema.py  service.py  known.py  main.py
tests/   test_schema.py  test_api.py  test_known.py  test_skew.py  test_uncertainty.py  golden.json
```

| File | Purpose |
|---|---|
| `src/config.py` | Seeds, paths, leakage and DFT column lists, split sizes, model version. One place to change settings. |
| `src/features.py` | Turns a material into numbers: element amounts, Magpie composition statistics, structure, ion descriptors. `build(df, pres_columns=None)`: with no list it is training mode, with a list it is serving mode and emits exactly the training-time element columns. |
| `src/lib.py` | Grouped splits, the blind split, model pipelines (preprocessing is inside every Pipeline, so each CV fold refits its own scaler / encoder / PLS), metrics. |
| `src/stack.py` | The grouped stacking ensemble: base models plus a non-negative Ridge combiner. |
| `src/exp*.py` | The experiments, in order (section 2). |
| `src/precompute.py` | Offline lookup for the known-material endpoints. |
| `api/schema.py` | Strict input validation (see section 5). |
| `api/service.py` | Loads models once, derives fields, routes lite or full, builds the response and warnings. |
| `api/known.py` | Known-material endpoints. |
| `api/main.py` | FastAPI app: routes, CORS, startup loading, optional frontend. |
| `tests/golden.json` | Fixed example inputs with the voltages your saved models produced. Regenerate it only after you know why outputs moved (retraining, library change). |

---

## 4. Method and evaluation

* **Split.** 5,768 development rows (cross-validation and tuning) and 915 blind-test rows (about 15% of host chemistries, scored once).
  Splits are **grouped by host chemistry, ignoring the working ion**, so Li, Mg and Ca versions of one host never straddle train and test.
* **Leakage removed.** Energy densities, capacities, voltage-step columns.
* **Lite vs full.** Lite uses composition, ion, structure. Full adds five DFT outputs (energy above hull of both states, electrode energy, electrode correction, max volume change).
* **Features.** Element amounts and Magpie composition statistics (min, max, range, mean, deviation, mode of elemental properties). Magpie generalizes to unseen ions.
* **Categorical handling.** Working ion, crystal system and space group are categorical: native categorical splits for the boosted trees, one-hot for SVR/KRR.
* **Preprocessing per model.** Trees use raw features. SVR/KRR use scaling plus PLS. PCA was the worst option on this data.
* **Tuning.** Optuna with its own grouped inner folds, independent of the outer CV and of the blind set. SVR/KRR tuned on a 3,000-row subsample, then refit.
* **Final models.** Lite: GBR + LightGBM + SVR. Full: GBR + SVR. KRR was dropped because it did not improve CV error. Non-negative Ridge combines the models.

### Results (grouped by host chemistry)

| | CV R² (mean ± std over folds) | CV MAE | Blind R² | Blind MAE |
|---|---|---|---|---|
| Paper pipeline on this data (PCA80), DNN / SVR / KRR | 0.64 / 0.63 / 0.61 | 0.68 / 0.71 / 0.74 V | n/a | n/a |
| **Lite stack** | 0.70 ± 0.10 | 0.555 V | **0.62** | **0.533 V** |
| **Full stack** | 0.83 ± 0.07 | 0.380 V | **0.81** | **0.395 V** |

* The old "R² 0.926" came from a random split, which lets near-duplicate hosts sit on both sides. The grouped numbers above are the honest ones.
* Magpie features mattered most when predicting an ion not seen in training (held-out Na and K).
* Weakest ion: Li (lite blind R² about 0.24). Largest errors at very low (< 0 V) and very high (> 4.5 V) voltages.
* The blind set has only about 250 host chemistries, so its scores carry roughly ±0.05 R² of sampling noise.
* Your own retraining or library versions can shift numbers slightly. Check `results/exp3_summary.json` and `results/exp4_summary.json`.

---

## 5. API reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness check and which models are loaded. |
| `/model-info` | GET | Versions, interval method, confidence tiers, per-ion accuracy, screening evidence, guidance text. |
| `/predict` | POST | One material. |
| `/predict/batch` | POST | Up to 100 materials, one vectorised model call per tier. |
| `/known/formulas?q=fep&limit=15` | GET | Formula autocomplete (prefix, then "contains"). |
| `/known/ions?formula=FePO4` | GET | Working ions available for a formula. |
| `/known/materials?formula=FePO4&ion=Li&split=test&limit=100` | GET | Entries with DFT voltage, predictions, spread, error and a `train` / `test` flag. Only `formula` is required. |
| `/known/stats` | GET | MAE, RMSE, R² on **held-out test rows only**, plus MAE by ion. |

**Input validation (`api/schema.py`).** Space group is an integer 1 to 230 and must agree with the crystal system;
lattice lengths and angles must be positive and form a valid cell; elements must be real symbols (at most 8);
batches are capped at 100. Cell volume, number of elements and ion fractions are computed on the server, never supplied.

**Known-material rows** carry `seen_in_training`. Predictions on training rows are not an honest accuracy test, so
statistics use test rows only.

### Environment variables
| Variable | Effect |
|---|---|
| `CORS_ORIGINS` | Comma-separated allowed browser origins. Default allows `localhost:3000` and `localhost:5173`. |
| `FRONTEND_DIR` | If set to a built frontend folder, the app serves it at `/` (no CORS needed). |
| `WEB_CONCURRENCY` | Number of gunicorn workers. Keep `1` on a 512 MB host. |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` | Set to 1 by default (workers times threads). |

---

## 6. Uncertainty: what the numbers mean

* **Interval (`interval_90`).** Plain split-conformal, chosen from validation data (it beat the spread-normalised and
  predicted-range variants). Half-width is about **1.20 V (lite)** and **0.79 V (full)**. Blind coverage is 0.925 for both, against a 0.90 target.
* **Confidence tier (`higher` / `medium` / `lower`).** Cut points are the 40th and 80th percentiles of validation spread.
  Typical validation error: lite 0.46 / 0.55 / 0.76 V, full 0.29 / 0.34 / 0.64 V. The useful line is "lower"; "higher" and "medium" are close.
* **Spread.** Correlation with error is weak (Spearman about 0.17 lite, 0.20 full). It is a mild signal, not a guarantee.
* **Applicability-domain check.** Used only where it was shown to separate errors: **informative for the full model, not for lite** (the lite check is returned but does not affect the tier or warnings).
* **Ion context.** The response shows validation accuracy for the material's working ion. Lite Li (validation R² about 0.43) triggers a warning.
* **Range compression.** The lite model pulls predictions toward the middle. Grouped by the *true* voltage it under-predicts very high
  values (blind bias about -1.5 V above 4.5 V) and over-predicts very low ones, so intervals cover only about 80% when the true voltage is above 4.5 V or below 0 V.
  This cannot be seen from the prediction alone, so `screening_hint` quotes validation numbers (for example, among materials predicted above 4.0 V,
  about half truly exceed 4.5 V in lite, and about three quarters of all those that truly exceed 4.5 V are caught).

---

## 7. Deployment notes (Render free tier)

* Start command: `gunicorn -c gunicorn.conf.py api.main:app` (Linux). Health check: `/health`.
* One worker uses about **293 MB** (libraries about 207 MB, both models about 53 MB, known-material table about 19 MB, first prediction about 12 MB).
  A second worker would roughly double that, so keep `WEB_CONCURRENCY=1`.
* Free instances sleep after inactivity, so the first request after a pause pays a cold start (loading the models and libraries). Consider a keep-warm ping for demos.
* Repeated custom queries are served from an in-memory LRU cache (2,048 entries).
* Library versions are pinned in `requirements.txt`. A model saved under one scikit-learn version can behave differently under another; if the golden test drifts after changing versions, retrain and regenerate.

---

## 8. Tests (33)

| File | Covers |
|---|---|
| `tests/test_schema.py` (9) | Rejects fractional or out-of-range space groups, mismatched crystal system, unknown elements, too many elements, negative lattice, degenerate cells, unsupported ions. |
| `tests/test_api.py` (6) | Health, model info, lite routing, 422 on bad input, DFT-for-other-ion fallback, full routing, golden regression. |
| `tests/test_skew.py` (5) | **Train/serve skew guard:** serving features equal training features, and API predictions equal the precomputed known-material predictions. |
| `tests/test_known.py` (6) | Autocomplete, validation, ions, split flag and spread, test-only stats, CORS. |
| `tests/test_uncertainty.py` (7) | Response fields, method consistency, domain check used only where validated, tier ordering, Li warning, screening hint, batch equals single. |

Some tests need `data/raw.csv` and the trained models; they skip, rather than fail, if those are missing, so check that the summary line shows no skips.

**If only the golden test fails** after retraining or changing library versions, the outputs moved slightly. Once you understand why (and the skew tests pass), regenerate `tests/golden.json` from your own models.

---

## 9. Known limitations

* The lite model is a coarse screening tool. Typical miss about 0.5 V, intervals about ±1.2 V.
* Very high and very low voltages are systematically compressed; Li is the hardest ion.
* Truly new working ions are not predictable from the others (leave-one-ion-out failed for Zn).
* Blind-test numbers are noisy (about 250 host chemistries).
* The calcium interval under-covers slightly on the blind set (small sample).
* No run tracking (MLflow or DVC) or production monitoring beyond the response flags.

---

## 10. Change log (this version)

* Rebuilt from scratch with grouped evaluation, a paper baseline, test-blind tuning, a feature ablation and per-segment breakdowns.
* Strict, server-derived input schema; categorical features handled as categorical; lite and full models with routing.
* **Fixed train/serve skew:** serving previously dropped all element-amount features (every request saw zeros). `build()` now takes the training column list, and a test guards it.
* **Added known-material endpoints** with train/test flags, test-only statistics and CORS.
* **Reworked the uncertainty layer:** validated interval method, spread-based confidence tiers, domain check used only where informative, per-ion and range evidence.
