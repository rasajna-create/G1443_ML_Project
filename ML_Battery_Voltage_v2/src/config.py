"""Single source of truth for seeds, paths, columns and hyperparameters."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw.csv"
FEATS = ROOT / "data" / "features.parquet"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
SEED = 42
TARGET = "Average Voltage (V)"
BLIND_FRACTION = 0.15          # framework-chemistry groups held out, touched once at the end
N_FOLDS, N_REPEATS = 5, 2      # repeated grouped CV on the development set
# columns that are outputs of the battery calculation (leakage) -> never used
LEAK = ["Max Voltage Step (V)", "Number of Voltage Steps", "Gravimetric Energy Density",
        "Volumetric Energy Density", "Gravimetric Capacity", "Volumetric Capacity"]
# DFT-derived inputs: only available when the user has run a calculation ("full" model)
DFT_COLS = ["Stability (Charged State)", "Stability (Discharged State)", "Electrode_energy",
            "Electrode_correction", "Max Volume Change"]
CAT = ["Working Ion", "crystal_system", "space_group_number"]
LATTICE = ["lattice_a", "lattice_b", "lattice_c", "lattice_alpha", "lattice_beta", "lattice_gamma"]
VOLTAGE_BINS = [-100, 0, 1.5, 3, 4.5, 100]
MODEL_VERSION = "2.0.0"
