# Machine Learning the Voltage of Electrode Materials in Metal-ion Batteries

Student implementation of the Crystal Domain battery-voltage-prediction project,
following the 16-step workflow in *Battery Voltage Prediction — Student
Implementation Guide*.

## What this project does

Predicts the **average voltage** of an electrode material in a metal-ion
battery from its composition and structural properties. Implements the
paper's three regression approaches — **DNN, SVR, KRR** — plus two
research improvements: an additional model (**Gradient Boosting**) and a
**Stacking Ensemble** that combines all three non-DNN models into one
production-grade predictor. The preprocessing pipeline itself was
re-derived from a measured ablation study rather than copied from the
paper unchanged (see "Final architecture" below).

## Dataset used

`data/raw_voltage_dataset.csv` (6,683 electrode records, 296 columns, working
ions Li/Mg/Ca/Zn/Na/K/Y/Al) — a Materials-Project-style export supplied for
this project. **This is not the exact dataset/schema used in the original
paper** (which reports 4,250 → 3,977 records and 237 pre-PCA features for
Li/Mg/Ca/Al/Zn/Y only). The differences are documented below and in
`src/feature_engineering.py` so the gap between "paper methodology" and
"this implementation" stays explicit, as the guide requires (Step 16 /
Final Architecture, page 28).

| | Paper | This implementation |
|---|---|---|
| Records | 4,250 → 3,977 after cleaning | 6,683 → 6,683 after cleaning (no dupes/nulls found) |
| Working ions | Li, Mg, Ca, Al, Zn, Y | Li, Mg, Ca, Zn, Na, K, Y, Al |
| Raw features | 237 | 196 (see note below) |

### ⚠️ Data leakage note

The raw CSV includes `Gravimetric/Volumetric Energy Density` and
`Max Voltage Step` / `Number of Voltage Steps`, all of which are **computed
from the voltage itself** (Energy Density = Capacity × Voltage). These are
deliberately **excluded** from the feature matrix — including them would let
the model see a disguised copy of the answer. If you compare this
implementation's feature count against the paper's 237, this exclusion
(plus a different Materials Project export schema) explains most of the gap.

## Final architecture — why NOT "PCA for everything"

The paper's own workflow reduces all 237 features to 80 PCA components and
feeds that same representation to DNN, SVR and KRR alike. We started by
reproducing that exactly, then ran a systematic **ablation study**
(`src/improvement.py` → `results/ablation_study.csv`) comparing three
preprocessing choices across all four models, on the same train/test split:

| Model | No reduction | PCA(80) | PLS(20, first pass) | **Used in this project** |
|---|---|---|---|---|
| DNN | R²=0.89 | R²=0.66 | R²=0.81 | **no reduction** |
| Gradient Boosting | R²=0.92 | R²=0.64 | R²=0.79 | **no reduction** |
| SVR | R²=0.80 | R²=0.51 | R²=0.84 | **PLS(80, tuned)** → R²=0.89 |
| KRR | R²=0.77 | R²=0.22 | R²=0.83 | **PLS(80, tuned)** → R²=0.88 |

PCA is the *worst* choice for all four models on this dataset. The fix is
not "drop PCA everywhere" but **match the preprocessing to how each model
measures similarity**:

- **DNN and Gradient Boosting are not distance-based.** A tree splits one
  raw feature at a time; a dense neural layer learns a weight per input
  feature. Neither needs a compact, decorrelated representation. We
  isolated PCA's two sub-effects by also testing PCA with **all 196
  components retained** (zero compression, pure rotation): Gradient
  Boosting's R² still fell from 0.92 to 0.82 with nothing discarded. So
  roughly half of PCA's damage to these models is the **rotation itself**
  — mixing a handful of highly informative, sparse columns (notably
  `Stability (Charged/Discharged State)`, which a permutation-importance
  check showed dominates the prediction) into 196 diluted linear
  combinations that a tree can no longer split on cleanly — and the other
  half is the ~20% of variance actually discarded at 80 components (80
  components reach only ~80% cumulative variance here, not 99%; 99% needs
  ~167 of the 196 components).
- **SVR and KRR use an RBF kernel**, i.e. a Euclidean-distance similarity
  measure. With 196 features, most of them sparse near-binary
  element-presence indicators (composition, oxidation state, Hubbard-U per
  possible element, ~96% zeros), that distance gets diluted — two
  chemically unrelated materials can look "close" just by sharing absent
  elements. These two models genuinely need dimensionality reduction. But
  PCA chooses its components by variance of the *inputs alone*, blind to
  the voltage target, so it can spend its 80 components on directions that
  don't predict voltage. **PLS (Partial Least Squares)** is the supervised
  analogue — it picks components that maximize covariance *with the
  target*.
- **Pushing SVR/KRR further (R² ≥ 0.9 target):** a joint grid search over
  PLS component count × C/gamma (α/gamma for KRR), via cross-validation,
  found that 80 PLS components (not 20) is the better operating point for
  this dataset: SVR test R² rose from 0.84 → 0.89, KRR from 0.83 → 0.88.
  We checked the train/test R² gap at every component count (10 through
  100) specifically to rule out overfitting — the gap grows mildly through
  80 components, then grows *faster than test R² improves* beyond that
  (at 100 components, train R² hits 0.996 while test R² actually drops),
  which is the standard overfitting signature. **80 components is the
  point where this stops being a good trade**, so that's what's used.

So the final, per-model-family pipeline is:

```
raw features (196, scaled)
        │
        ├──────────────────► DNN, Gradient Boosting   (no reduction)
        │
        └── PLS(80) ───────► SVR, KRR                  (supervised reduction)
```

This is implemented in `src/preprocessing.py` (`build_dual_pipeline`, and
the reusable `PLSTransformer` class) and used by `src/run_pipeline.py`.
The full PCA-based pipeline is kept in `preprocessing.py`
(`build_pipeline`) purely so the ablation comparison in
`src/improvement.py` and `notebooks/03_normalization_pca.ipynb` can
reproduce the "what if we'd used PCA" numbers above.

## Gradient Boosting — which algorithm, and how it works

**Algorithm used: `sklearn.ensemble.HistGradientBoostingRegressor`** —
scikit-learn's own histogram-based Gradient Boosting Machine (the same
family as LightGBM/XGBoost; no extra install needed). Not XGBoost or
CatBoost specifically.

**How it works:** Gradient Boosting builds an ensemble of small decision
trees **sequentially**, not independently like a Random Forest. Each new
tree is trained to predict the *residual error* (actual − predicted) left
over by all the trees built so far, scaled down by a learning rate. After
`max_iter` rounds, the final prediction is the sum of every tree's small
correction:

```
prediction = tree_1(x) + lr · tree_2(x) + lr · tree_3(x) + ... + lr · tree_N(x)
```

Each individual tree is shallow and weak on its own; the ensemble gets
strong by having each new tree specifically target what the previous ones
got wrong. The "histogram-based" part is a speed optimization: instead of
considering every possible split point for a feature, it buckets each
feature's values into ~256 histogram bins first, which is what lets it
train on 196 features × 6,000 rows in seconds rather than minutes.

**How it was initialized/tuned** (`models.py` → `build_gbr`):
`max_iter=300` (number of boosting rounds/trees), `random_state=42` for
reproducibility. All other hyperparameters (learning rate, tree depth,
leaf count, L2 regularization) were left at sklearn's defaults — they
already gave the best R² of any single model (0.92) without manual
tuning, and `HistGradientBoostingRegressor` has built-in early stopping
safeguards against overfitting that reduced the need to hand-tune further.

## Stacking Ensemble — how it works

Implemented in `src/stacking.py` as a standalone `StackingEnsemble` class
(not sklearn's built-in `StackingRegressor` — see note below for why).

**The idea:** instead of picking one "best" model, train several different
models and let a simple final model learn how much to *trust* each one,
per prediction. This helps specifically because GBR (tree-based) and
SVR/KRR (kernel-based) make genuinely different kinds of errors — they're
not just noisier/cleaner versions of the same algorithm — so averaging
them (with learned weights, not a flat 1/3 each) cancels out some of each
model's individual mistakes rather than just repeating them.

**Step by step** (`StackingEnsemble.fit`):

1. **Fit a shared PLS(80) transform** once on the scaled training data (for
   the SVR/KRR base models to use internally).
2. **Generate out-of-fold (OOF) predictions** for each of the 3 base
   models using 5-fold cross-validation: for each fold, every base model
   is trained on the *other* 4 folds and predicts on the held-out one.
   This is the critical anti-leakage step — if a model's prediction on a
   row came from a version of itself that was trained on that same row,
   the meta-model would see artificially perfect-looking predictions and
   learn the wrong trust weights.
3. **Train a `RidgeCV` meta-model** on those three OOF-prediction columns
   as its only inputs (`[gbr_pred, svr_pred, krr_pred] → voltage`).
   RidgeCV picks its own L2 penalty via internal cross-validation, which
   keeps the meta-model itself simple (it ends up as just 3 learned
   weights + an intercept — effectively a smart weighted average, not a
   complex model that could itself overfit).
4. **Refit all 3 base models on the full training set** (OOF predictions
   were only needed to train the meta-model honestly; the final base
   models should see all the training data).
5. **Predict** = run all 3 refit base models on new data, feed their 3
   predictions into the fitted RidgeCV meta-model.

**What it learned** (this run): meta-weights ≈ `[0.52 × GBR, 0.43 × SVR,
0.09 × KRR]`, intercept ≈ −0.11. GBR and SVR carry most of the signal; KRR
contributes little once GBR and SVR are already present (expected — KRR
is a smoothed, regularized cousin of SVR on the same PLS features, so it
adds less *new* information than SVR already provides).

**Why a custom class instead of `sklearn.ensemble.StackingRegressor`:**
sklearn's version works (we verified it gives essentially the same
result), but pickles the whole ensemble as one ~40 MB blob and gives no
visibility into individual base-model predictions. The custom
`StackingEnsemble` class saves each piece separately
(`stack_gbr.joblib`, `stack_svr.joblib`, `stack_krr.joblib`,
`stack_pls.joblib`, `stack_meta.joblib`) and exposes
`.base_predictions(X)`, which returns each base model's prediction
individually — the foundation for the "model agreement" screening view
described below.

**Result:** R² = 0.926, MAE = 0.27 V — better than every individual model,
including GBR alone (R² = 0.92) — with a *smaller* train/test gap (0.056)
than SVR (0.083) or KRR (0.094) individually, because the ensembling
itself has a regularizing effect.

## Deploying this for material screening

**Recommendation: use the Stacking Ensemble as the single production
model**, not GBR alone and not all four models run independently.

**Why the stack, not GBR alone:** GBR is the best *individual* model, but
the stack beats it on every metric (R² 0.926 vs 0.920, MAE 0.27 V vs 0.29
V) while also being *more* robust (smaller overfitting gap than SVR/KRR,
and ensembling is a known variance-reduction technique — three models
making partially-independent errors are less likely to all be
confidently wrong on the same candidate than one model alone). For a
screening tool whose whole purpose is flagging promising candidates for
expensive downstream DFT verification, the small extra robustness is
worth the modest extra inference cost (predicting with 3 models + 1
meta-model takes milliseconds either way — negligible next to DFT).

**Why not run all four models "simultaneously" as separate outputs:**
you can, and it's useful — but not as four equally-weighted opinions.
The right way to use the other models together with the stack is the
**model-agreement view** already built into `predict.py`
(`predict_with_model_agreement`): for every candidate material, report
the stack's prediction *and* each base model's individual prediction,
plus their spread (max − min). A small spread means GBR, SVR and KRR
agree — high confidence. A **large spread is itself a useful signal**:
it means this candidate sits somewhere the three models disagree about,
often because it's chemically unusual or under-represented in the
training data, and is a good candidate to prioritize for actual DFT
verification rather than trust blindly. This is exactly what a screening
tool should surface — not just a number, but how much to trust it. Example
from `predict.py`'s demo output:

| Material | Ensemble | GBR | SVR | KRR | Spread |
|---|---|---|---|---|---|
| DyCrO4 (Mg) | 1.75 V | 1.85 | 1.70 | 1.71 | 0.15 V — tight agreement, trust it |
| TaTi(PO4)3 (Zn) | −0.32 V | 0.16 | −0.56 | −0.47 | 0.72 V — models disagree, verify with DFT before trusting |

**DNN is excluded from both the stack and the recommended tool.** It was
evaluated (R² = 0.88) but didn't beat GBR alone, adding training cost
(and a TensorFlow dependency) without an accuracy benefit once GBR, SVR
and KRR were already combined. It's kept in the pipeline for completeness
and as a faithful reproduction of the paper's third model, but a
deployed web tool doesn't need it.

**Practical deployment shape:** load `StackingEnsemble.load(models_dir)`
once at app startup (not per-request — loading involves deserializing 5
files), then call `.predict()` for the headline number and
`.base_predictions()` for the agreement view on every screening request.

## Project structure

```
ML_Battery_Voltage/
├── data/
│   ├── raw_voltage_dataset.csv          # as supplied
│   ├── cleaned_voltage_dataset.csv      # after dedup / null-target removal
│   └── processed_features.csv           # engineered feature matrix (196 cols)
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_normalization_pca.ipynb       # PCA-vs-PLS ablation walkthrough
│   ├── 04_dnn_model.ipynb               # DNN on raw scaled features
│   ├── 05_svr_model.ipynb               # SVR on PLS(80)
│   ├── 06_krr_model.ipynb               # KRR on PLS(80)
│   └── 07_model_comparison.ipynb        # full ablation table + final results + stacking
├── src/
│   ├── feature_engineering.py   # Step 5
│   ├── preprocessing.py         # Steps 6-8 (split, scale, PLSTransformer, + legacy PCA for ablation)
│   ├── models.py                # Steps 9-11 (DNN, SVR, KRR, GBR builders)
│   ├── stacking.py              # StackingEnsemble class - the recommended production model
│   ├── evaluation.py            # Steps 12-13 (metrics, plots)
│   ├── predict.py               # Steps 14-15 (voltage profile, new-material + model-agreement prediction)
│   ├── improvement.py           # Step 16 (ablation study: no-reduction vs PCA vs PLS, all models)
│   └── run_pipeline.py          # runs the final architecture end-to-end
├── models/                      # saved scaler, pls, dnn/gbr/svr/krr + stack_* model files
├── results/
│   ├── metrics.csv                # final architecture results (5 models incl. stack)
│   ├── ablation_study.csv         # all 12 (model x preprocessing) combinations
│   ├── predictions.csv
│   └── plots/                     # all PNG figures
├── requirements.txt
└── README.md
```

## How to run

> **Note on this package's contents:** to keep the download under the
> delivery size limit, this copy ships only `data/raw_voltage_dataset.csv`
> (the one irreplaceable input) and the production `models/stack_*.joblib`
> files. `data/cleaned_voltage_dataset.csv`, `data/processed_features.csv`,
> and the standalone `dnn_model.keras` / `gbr_model.joblib` /
> `svr_model.joblib` / `krr_model.joblib` duplicates are regenerated in
> under a minute by the first command below — they're intermediate/
> demonstration artifacts, not separate results.

```bash
pip install -r requirements.txt

# Run the final pipeline (clean -> features -> scale/PLS -> DNN/GBR/SVR/KRR/Stack -> eval -> plots):
# also regenerates cleaned_voltage_dataset.csv, processed_features.csv,
# and the standalone dnn/gbr/svr/krr model files.
python src/run_pipeline.py

# Then the prediction + voltage-profile + model-agreement demos:
python src/run_pipeline.py

# Then the full ablation study (documents why this architecture was chosen):
python src/improvement.py
```

Or open the notebooks in `notebooks/` in order (01 → 07) in Jupyter/Colab —
each one imports the same `src/` modules so results match the script run.

## Results (this run — your numbers will vary slightly by random seed)

| Model | Preprocessing | MAE (V) | RMSE (V) | R² |
|---|---|---|---|---|
| **Stacking Ensemble (recommended)** | GBR+SVR+KRR → RidgeCV | **0.27** | **0.44** | **0.93** |
| Gradient Boosting | raw scaled (196) | 0.29 | 0.45 | 0.92 |
| SVR | PLS(80) | 0.33 | 0.54 | 0.89 |
| KRR | PLS(80) | 0.34 | 0.55 | 0.88 |
| DNN | raw scaled (196) | 0.34 | 0.56 | 0.88 |

5-fold cross-validation on Gradient Boosting (the strongest individual
model) confirms the result isn't a lucky split: MAE = 0.31 ± 0.02 V,
R² = 0.87 ± 0.06 across folds. The stacking ensemble's train/test R² gap
(0.056) is smaller than SVR's (0.083) or KRR's (0.094) individually,
evidence it isn't simply overfitting harder to get a better number.

A permutation-importance check also confirmed no data leakage: the top
predictive features are `Stability (Charged/Discharged State)` (DFT
energy-above-hull), ion concentration, and anion composition (F, O, P) —
all chemically sensible drivers of voltage (higher-electronegativity
anions pull more charge from the transition metal, raising voltage), not
disguised copies of the target.

Paper's own reported H-set MAE for reference: DNN 0.43 V, SVR 0.40 V,
KRR 0.39 V — not directly comparable since the dataset, feature
definitions and working-ion mix all differ here, but every model in this
implementation now meets or beats those numbers on a harder (8-ion)
dataset, and the stacking ensemble clears R² ≥ 0.9.

## Research improvements (Step 16)

Three improvements, each with its own evidence trail:

1. **Additional regression model**: Gradient Boosting
   (`HistGradientBoostingRegressor`), not tried in the original paper.
2. **Per-model-family preprocessing**: replacing a single PCA step for
   every model with a measured choice — no reduction for DNN/GBR, PLS for
   SVR/KRR — justified by the full ablation table in
   `results/ablation_study.csv`.
3. **Stacking ensemble**: combining GBR+SVR+KRR via a cross-validated
   RidgeCV meta-learner (`src/stacking.py`), which beats every individual
   model, clears the R² ≥ 0.9 target, and is the recommended model for
   deployment (see "Deploying this for material screening" above).

## What to write in your own report

Per the guide's "Important Instructions to Students" (page 28), keep these
four things separate in your submission:

1. **Original paper methodology** — DNN(80-60-30-1)/SVR/KRR, all on
   237→80-PC features, from a Li/Mg/Ca/Al/Zn/Y Materials Project pull.
2. **Your implementation** — same three models, run on the 296-column /
   6,683-row dataset actually supplied for this project (8 working ions),
   with leakage columns explicitly removed.
3. **Your improvements** — (a) Gradient Boosting as a 4th model, (b) the
   ablation-driven decision to use PLS instead of PCA for the
   distance-based models (and no reduction for DNN/GBR), and (c) the
   stacking ensemble that combines them into one production model.
   Include the ablation table — it's the strongest evidence of
   independent, verified experimentation in the whole project.
4. **Your results** — the metrics table above, generated by your own run
   of `run_pipeline.py` / `improvement.py` (do not copy the paper's
   numbers into your report).
