# Electrode Voltage Predictor

A small machine learning project that guesses the average voltage of a battery electrode material. You give it the host composition, the working ion (Li, Na, K, Mg, Ca, Zn, Al or Y) and some basic crystal structure info, and it gives back a voltage with an error range.

It was trained on about 6,700 electrode entries from the Materials Project.

There are two models:

- **Lite** only needs composition, ion and structure. Good for a quick first look at a new idea.
- **Full** also takes five numbers from a DFT calculation (energy above hull for both states, electrode energy, electrode correction, max volume change). It is noticeably more accurate.

## How good is it?

Good enough to shortlist candidates, not good enough to trust blindly. We tested on host chemistries the model had never seen, so these numbers are the realistic ones.

| | R² | Typical error |
|---|---|---|
| Lite | 0.62 | about 0.53 V |
| Full | 0.81 | about 0.39 V |

A few things worth knowing:

- Li is the hardest ion for the lite model.
- Very low (below 0 V) and very high (above 4.5 V) voltages are predicted less well. The model tends to pull them toward the middle.
- The 90% interval is roughly ±1.2 V for lite and ±0.8 V for full.
- The test set is small (around 250 host chemistries), so treat the scores as ±0.05 or so.

If a material looks promising, check it with DFT.

## Running it

You need Python 3.13 or newer. The training data goes in `data/raw.csv` (the original `mp_full_dataset_with_structure_features.csv`, renamed).

```bash
pip install -r requirements.txt
pytest tests
uvicorn api.main:app --port 8000
```

Then open http://127.0.0.1:8000/docs to try the API in your browser. If you open `/predict` in the address bar you'll get "Method Not Allowed". That's normal, it only accepts POST. Use the docs page instead.

On Windows use `uvicorn`. `gunicorn` only works on Linux.

### Example request

`POST /predict`

```json
{
  "working_ion": "Li",
  "framework_composition": {"Fe": 1, "P": 1, "O": 4},
  "ion_per_fu_discharged": 1,
  "space_group_number": 62,
  "crystal_system": "orthorhombic",
  "lattice_a": 5.0, "lattice_b": 6.0, "lattice_c": 7.0,
  "lattice_alpha": 90, "lattice_beta": 90, "lattice_gamma": 90
}
```

You get back the voltage, a 90% interval, a confidence level (higher / medium / lower), the predictions of the individual models, and any warnings.

To use the full model, add a `dft` block with the five DFT values and set `computed_for_ion` to the same ion as `working_ion`. If they don't match, the API falls back to lite and tells you.

### Other endpoints

- `GET /health` to check the server is up
- `GET /model-info` for model versions and accuracy details
- `POST /predict/batch` for up to 100 materials at once
- `GET /known/formulas`, `/known/ions`, `/known/materials`, `/known/stats` to look up materials already in the dataset and compare predictions with the DFT values

For known materials, the API marks which ones were in the training data. Those predictions look better than they should, so the stats endpoint only uses held-out rows.

## The web page

The frontend is in `voltage-react`. It has a "Known material" tab (look up a material and compare prediction vs DFT) and a "Custom candidate" tab (enter your own).

```bash
cd voltage-react
npm install
npm run dev        # needs the API running on port 8000
npm run build      # builds into voltage-react/dist
```

To serve the built page from the API itself, set `FRONTEND_DIR` to the `dist` folder before starting uvicorn.

## How it works

1. Each material is turned into numbers: the amount of each element, composition statistics (Magpie features), lattice and structure info, and a few properties of the working ion.
2. A few models make a prediction each: gradient boosting, LightGBM and a support vector regressor (lite), or gradient boosting plus SVR (full).
3. A simple linear model blends them into one answer.
4. The interval comes from how wrong the models were on data they hadn't seen. The confidence level comes from how much the models disagree with each other.

Train/test splits are grouped by host chemistry, so Li-MnO2 and Mg-MnO2 never end up on opposite sides of a split. An earlier version used a random split and reported R² of 0.93, but that was mostly the model memorising near-duplicate materials.

## Retraining

Everything is run as a module from the project root. The trained models are already included, so you only need this if you want to redo the work.

| Step | Command |
|---|---|
| Build features | `python -m src.features` |
| Baseline and feature tests | `python -m src.exp1_baseline_ablation` |
| Tune hyperparameters | `python -m src.exp2_tune` |
| Train final models | `python -m src.exp3_final` |
| Calibrate intervals | `python -m src.exp4_uncertainty` |
| Screening stats | `python -m src.exp4b_screening` |
| Precompute known materials | `python -m src.precompute` |

Tuning and the final training take a long time on a laptop.

If the golden test fails after you retrain or change library versions, the outputs probably just shifted a little. Once the other tests pass, run `python make_golden.py` to refresh it.

## Folders

```
api/      FastAPI app (routes, input checks, prediction logic)
src/      features, training scripts, ensemble code
data/     raw data and precomputed tables
models/   trained lite and full models
results/  logs and metrics from each experiment
tests/    pytest tests
voltage-react/   the web frontend
```

## Deploying

Set up for Render's free tier. Start command is `gunicorn -c gunicorn.conf.py api.main:app` and the health check is `/health`. One worker uses about 300 MB, so keep `WEB_CONCURRENCY=1`. Free instances sleep when idle, so the first request after a break will be slow.

Useful environment variables: `CORS_ORIGINS` (allowed browser origins) and `FRONTEND_DIR` (path to the built frontend).

## Limitations

- It can't predict ions it wasn't trained on. We tried leaving out Zn and it failed.
- Lite is a rough screening tool, not a replacement for calculation.
- Elements that are rare in the training data are only represented through their composition statistics, and the API will warn you when that happens.
- No experiment tracking or live monitoring beyond the warnings in each response.

Code and issues: https://github.com/rasajna-create/G1443_ML_Project
