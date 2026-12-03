"""Feature construction. Everything here is derivable from composition + ion + structure
(lite) or additionally needs DFT outputs (full)."""
import ast, numpy as np, pandas as pd, warnings
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
from . import config as C
warnings.filterwarnings("ignore")
_EP = ElementProperty.from_preset("magpie")
ION_PROPS = ["MagpieData mean Electronegativity", "MagpieData mean CovalentRadius",
             "MagpieData mean NValence", "MagpieData mean Number", "MagpieData mean MeltingT"]

def parse_comp(s):
    return ast.literal_eval(s) if isinstance(s, str) else dict(s)

def magpie(comp: dict) -> np.ndarray:
    return np.array(_EP.featurize(Composition(comp)), dtype=float)

def build(df: pd.DataFrame, pres_columns=None) -> pd.DataFrame:
    """Full superset feature table (columns tagged by prefix: pres_, mag_, ion_, dft_)."""
    comps = df["Framework Composition"].map(parse_comp)
    out = pd.DataFrame(index=df.index)
    for c in C.CAT: out[c] = df[c].astype(str) if c != "space_group_number" else df[c].astype(int)
    for c in C.LATTICE: out[c] = df[c].astype(float)
    # server-derivable: volume from lattice parameters (never user-supplied)
    a, b, c_, al, be, ga = [np.radians(df[x]) if "alpha" in x or "beta" in x or "gamma" in x else df[x] for x in C.LATTICE]
    out["lattice_volume"] = a*b*c_*np.sqrt(1-np.cos(al)**2-np.cos(be)**2-np.cos(ga)**2+2*np.cos(al)*np.cos(be)*np.cos(ga))
    out["n_elements"] = comps.map(len)
    out["n_atoms_formula"] = comps.map(lambda d: sum(d.values()))
    out["ion_frac_charged"] = df["Working-Ion Fraction (Charged)"]
    out["ion_frac_discharged"] = df["Working-Ion Fraction (Discharged)"]
    # presence / amount features: atomic fraction of each element in the framework
    frac = pd.DataFrame([{k: v/sum(d.values()) for k, v in d.items()} for d in comps], index=df.index).fillna(0.0)
    if pres_columns is None:                       # training mode (unchanged behavior)
        frac = frac.loc[:, (frac > 0).sum() >= 5]
        frac.columns = ["pres_" + c for c in frac.columns]
    else:                                          # serving mode
        frac.columns = ["pres_" + c for c in frac.columns]
        frac = frac.reindex(columns=list(pres_columns), fill_value=0.0)
    # Ward-style composition statistics (Magpie) of the framework
    cache = {}
    rows = []
    for d in comps:
        k = tuple(sorted(d.items()))
        if k not in cache: cache[k] = magpie(d)
        rows.append(cache[k])
    mag = pd.DataFrame(np.vstack(rows), index=df.index, columns=["mag_" + l.replace("MagpieData ", "").replace(" ", "_") for l in _EP.feature_labels()])
    mag = mag.fillna(0.0)
    # working-ion descriptors and ion-vs-framework electronegativity gap
    labs = _EP.feature_labels()
    ion_tab = {i: dict(zip(labs, magpie({i: 1.0}))) for i in df["Working Ion"].unique()}
    for p in ION_PROPS:
        out["ion_" + p.replace("MagpieData mean ", "")] = df["Working Ion"].map(lambda i: ion_tab[i][p]).values
    out["ion_en_gap"] = out["ion_Electronegativity"] - mag["mag_mean_Electronegativity"]
    for c in C.DFT_COLS: out["dft_" + c.replace(" ", "_").replace("(", "").replace(")", "")] = df[c].astype(float)
    return pd.concat([out, frac, mag], axis=1)

def groups(df):
    """Ion-agnostic framework chemistry: Li-MnO2, Mg-MnO2 ... share one group, so the same host
    never straddles train/test."""
    return df["Framework Composition"].map(lambda s: "-".join(sorted(parse_comp(s))))

def select(F: pd.DataFrame, family="both", tier="lite"):
    base = list(C.CAT) + ["lattice_volume", "n_elements", "n_atoms_formula", "ion_frac_charged", "ion_frac_discharged"] + C.LATTICE
    base += [c for c in F.columns if c.startswith("ion_") and c not in base]
    cols = list(dict.fromkeys(base))
    if family in ("presence", "both"): cols += [c for c in F.columns if c.startswith("pres_")]
    if family in ("magpie", "both"): cols += [c for c in F.columns if c.startswith("mag_")]
    if tier == "full": cols += [c for c in F.columns if c.startswith("dft_")]
    return cols

if __name__ == "__main__":
    df = pd.read_csv(C.RAW, low_memory=False)
    F = build(df); F[C.TARGET] = df[C.TARGET].values
    F["group"] = groups(df).values; F["framework_formula"] = df["Framework Formula"].values
    F["chem_system"] = df["Chemical System"].values
    F.to_parquet(C.FEATS); print(F.shape, F["group"].nunique())
