"""Model loading (once, at startup) and prediction. Derived fields are computed here, not by the user."""
import json, math, functools, joblib, numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from src import config as C
from src.features import build
from .schema import Material

class Service:
    def __init__(self):
        self.models = {t: joblib.load(C.MODELS/t/"model.joblib") for t in ("lite", "full")}
        for a in self.models.values():
            a["nn"] = NearestNeighbors(n_neighbors=5).fit(a["ad_embed_train"])
    @staticmethod
    def features(raw, a):
        pres = [c for c in a["columns"] if c.startswith("pres_")]
        X = build(raw, pres_columns=pres)
        missing = [c for c in a["columns"] if c not in X.columns]
        if missing: raise RuntimeError(f"serving features differ from training features: {missing[:5]}")   # fail loudly, never fill zeros
        return X
    @staticmethod
    def raw_row(m: Material) -> pd.DataFrame:
        comp = {k: float(v) for k, v in m.framework_composition.items()}; n_fw = sum(comp.values())
        r = {"Working Ion": m.working_ion.value, "Framework Composition": str(comp), "space_group_number": m.space_group_number,
             "crystal_system": m.crystal_system.value, "lattice_a": m.lattice_a, "lattice_b": m.lattice_b, "lattice_c": m.lattice_c,
             "lattice_alpha": m.lattice_alpha, "lattice_beta": m.lattice_beta, "lattice_gamma": m.lattice_gamma,
             "Working-Ion Fraction (Discharged)": m.ion_per_fu_discharged / (m.ion_per_fu_discharged + n_fw),
             "Working-Ion Fraction (Charged)": m.ion_per_fu_charged / (m.ion_per_fu_charged + n_fw)}
        d = m.dft
        for k, v in zip(C.DFT_COLS, (d.energy_above_hull_charged, d.energy_above_hull_discharged, d.electrode_energy, d.electrode_correction, d.max_volume_change) if d else [0]*5): r[k] = v
        return pd.DataFrame([r])
    def route(self, m: Material):
        warn = []
        if m.dft is None: return "lite", warn
        if m.dft.computed_for_ion != m.working_ion:
            warn.append(f"DFT fields were computed for {m.dft.computed_for_ion.value} but the working ion is {m.working_ion.value}; "
                        "they do not apply, so the lite model (no DFT inputs) was used instead.")
            return "lite", warn
        return "full", warn
    @staticmethod
    def half_width(u, p, sp):
        """Half-width of the 90% interval for the method chosen in exp4 (vectorised over p, sp)."""
        p, sp = np.asarray(p, float), np.asarray(sp, float)
        if u["method"] == "plain": return np.full(len(p), u["plain_q"])
        if u["method"] == "normalised": return u["norm_q"] * (sp + u["norm_c0"])
        e = [-np.inf if x is None and i == 0 else (np.inf if x is None else x) for i, x in enumerate(u["edges"])]
        return np.asarray(u["quantiles_by_bin"])[np.clip(np.digitize(p, e[1:-1]), 0, len(e) - 2)]

    @staticmethod
    def tier_of(u, sp, out_of_domain):
        t1, t2 = u["tier_cuts"]; k = 0 if sp <= t1 else (1 if sp <= t2 else 2)
        if out_of_domain and u["ad_informative"]: k = min(2, k + 1)                 # only trusted where exp4 showed it separates error
        return ("higher", "medium", "lower")[k]

    @staticmethod
    def screening_hint(u, p):
        sc = u.get("screening")
        if not sc: return None
        if p > 4.0:
            h = sc["high_voltage_calls"]["4.0"]
            return (f"Among validation materials predicted above 4.0 V, {h['precision']:.0%} truly exceeded 4.5 V, and {h['recall']:.0%} of all materials "
                    f"that truly exceed 4.5 V were predicted above 4.0 V. Very high voltages are usually under-predicted.")
        if p < 1.5:
            l = sc["low_voltage_calls"]["1.5"]
            return f"Among validation materials predicted below 1.5 V, {l['precision']:.0%} truly were below 1.0 V; {l['recall']:.0%} of materials below 1.0 V were caught."
        return None

    def _assemble(self, a, tier, warns, p, sp, B, dist, X):
        u = a["uncertainty"]; half = float(self.half_width(u, [p], [sp])[0]); od = bool(dist > a["ad_threshold"]); warns = list(warns)
        conf = self.tier_of(u, sp, od); typ = u["tiers"][conf]["oof_MAE"]
        if conf == "lower": warns.append(f"Low confidence: the models disagree more than for ~80% of validation materials (typical error in this group {typ:.2f} V).")
        if od and u["ad_informative"]: warns.append("Input is far from the training data (this check separated good from bad predictions in validation).")
        e = [-np.inf if x is None and i == 0 else (np.inf if x is None else x) for i, x in enumerate(u["edges"])]; b = int(np.clip(np.digitize([p], e[1:-1]), 0, len(e) - 2)[0]); rb = u["range_bias"][b]
        if abs(rb["mean_true_minus_pred"]) >= 0.3:
            warns.append(f"In this predicted range ({rb['range']} V) the model has historically {'under' if rb['mean_true_minus_pred'] > 0 else 'over'}-estimated by about {abs(rb['mean_true_minus_pred']):.1f} V; true values are often more extreme.")
        ion = u["ion_context"].get(X["Working Ion"].iloc[0]); 
        if ion and ion["R2"] < 0.6: warns.append(f"Accuracy for this working ion is lower than average (validation R-squared {ion['R2']:.2f}, typical error {ion['MAE']:.2f} V).")
        return dict(voltage_V=round(p, 3), interval_90=[round(p - half, 3), round(p + half, 3)], interval_method=u["method"],
                    confidence=dict(tier=conf, typical_error_V=round(typ, 3), basis="spread of the base models" + (" and distance from training data" if u["ad_informative"] else "")),
                    model_spread_V=round(sp, 3), base_predictions={k: round(float(v), 3) for k, v in B.iloc[0].items()},
                    applicability=dict(knn_distance=round(float(dist), 3), threshold=round(a["ad_threshold"], 3), in_domain=not od, used_for_confidence=bool(u["ad_informative"])),
                    ion_context=ion, screening_hint=self.screening_hint(u, p), tool_grade=("coarse screening tool: use to shortlist, confirm with DFT" if a["tier"] == "lite" else "screening tool with DFT inputs: still confirm promising candidates"),
                    model_used=tier, warnings=warns, model_version=a["version"], trained=a["trained"], n_train=a["n_train"],
                    derived=dict(cell_volume_A3=round(float(X["lattice_volume"].iloc[0]), 3), n_elements=int(X["n_elements"].iloc[0]), ion_fraction_discharged=round(float(X["ion_frac_discharged"].iloc[0]), 4)))

    def predict_many(self, items: list) -> list:
        """Vectorised model calls: one feature build and one prediction per tier, then per-row assembly."""
        out = [None] * len(items); routes = [self.route(m) for m in items]
        for tier in ("lite", "full"):
            idx = [i for i, (t, _) in enumerate(routes) if t == tier]
            if not idx: continue
            a = self.models[tier]; X = self.features(pd.concat([self.raw_row(items[i]) for i in idx], ignore_index=True), a)
            p, sp, B = a["model"].predict(X, return_base=True)
            emb = a["model"].base_["svr"][:-1].transform(X[a["model"].columns]); dist = a["nn"].kneighbors(emb)[0].mean(1)
            for j, i in enumerate(idx):
                warns = list(routes[i][1]); unseen = [el for el in items[i].framework_composition if "pres_" + el not in a["columns"]]
                if unseen: warns.append(f"Elements {unseen} are rare/absent in training; only their composition statistics (Magpie) inform the prediction.")
                out[i] = self._assemble(a, tier, warns, float(p[j]), float(sp[j]), B.iloc[[j]], float(dist[j]), X.iloc[[j]])
        return out

    def predict_one(self, m: Material) -> dict:
        return self.predict_many([m])[0]
