import { useState, useEffect, useRef } from "react";
import { api, fmt, isNum } from "./api.js";
import { IONS, CRYSTAL_SYSTEMS, SG_RANGES, ELEMENTS, MAX_ELEMENTS, parseFormula } from "./constants.js";

// Visible inputs: lattice type, space group, working ion, ion fractions (charged / discharged), stoichiometry.
// The API also needs lattice lengths and angles. When the user leaves the optional "Structure details"
// block empty, typical placeholder values are sent so the request is valid (see placeholderLattice).
const LATTICE = [["lattice_a", "Lattice a (Å)"], ["lattice_b", "Lattice b (Å)"], ["lattice_c", "Lattice c (Å)"],
  ["lattice_alpha", "Angle α (°)"], ["lattice_beta", "Angle β (°)"], ["lattice_gamma", "Angle γ (°)"]];
const placeholderLattice = (cs) => ({
  lattice_a: 6, lattice_b: 6, lattice_c: 6, lattice_alpha: 90,
  lattice_beta: cs === "monoclinic" ? 100 : 90, lattice_gamma: cs === "hexagonal" || cs === "trigonal" ? 120 : 90,
});
const DFT_FIELDS = [["energy_above_hull_charged", "Energy above hull, charged", 0, 7], ["energy_above_hull_discharged", "Energy above hull, discharged", 0, 7],
  ["electrode_energy", "Electrode energy", -1500, 0], ["electrode_correction", "Electrode correction", -200, 1], ["max_volume_change", "Max volume change", 0, 300]];
const MODEL_NAME = { gbr: "Gradient boosting", lgbm: "LightGBM", svr: "Support vector regression", krr: "Kernel ridge regression" };
const MODEL_COLOR = { gbr: "var(--gbr)", lgbm: "#5AA9FF", svr: "var(--svr)", krr: "var(--krr)" };
const TIER_CLASS = { higher: "high", medium: "medium", lower: "low" };
const TIER_TEXT = { higher: "Higher confidence", medium: "Medium confidence", lower: "Lower confidence" };

let uid = 0;
const blankEl = (e = {}) => ({ id: ++uid, symbol: e.symbol || "", amount: e.amount || "" });
const cellOk = (a, b, g) => {
  const [x, y, z] = [a, b, g].map((v) => (v * Math.PI) / 180);
  return 1 - Math.cos(x) ** 2 - Math.cos(y) ** 2 - Math.cos(z) ** 2 + 2 * Math.cos(x) * Math.cos(y) * Math.cos(z) > 0;
};
const empty = (v) => v === undefined || v === "";

function Field({ id, label, req, error, hint, children }) {
  return (
    <div className={`field ${req ? "req" : "opt"} ${error ? "bad" : ""}`}>
      <label htmlFor={id}>{label}{req && <b aria-hidden> *</b>}</label>
      {children}
      {hint && !error && <small className="hint">{hint}</small>}
      {error && <small className="msg">{error}</small>}
    </div>
  );
}

function niceTicks(min, max, n = 5) {
  const raw = (max - min) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let t = Math.ceil(min / step) * step; t <= max + 1e-9; t += step) out.push(+t.toPrecision(10));
  return out;
}

// Voltage vs ion fraction (same axes as before), now with the 90% interval drawn as a bar.
function Charts({ r }) {
  const base = Object.entries(r.base_predictions || {});
  const items = [["ensemble", "Ensemble", r.voltage_V, "var(--accent)"], ...base.map(([k, v]) => [k, MODEL_NAME[k] || k, v, MODEL_COLOR[k] || "var(--soft)"])];
  const hi = Math.max(5, Math.ceil(Math.max(...items.map((i) => i[2])) + 0.5));
  const x = r.derived?.ion_fraction_discharged;
  let scatter = null;
  if (isNum(x)) {
    const W = 720, H = 360, m = { l: 56, r: 16, t: 14, b: 50 };
    const [lo, up] = r.interval_90;
    const ys = [lo, up, r.voltage_V, ...base.map((b) => b[1])];
    let y0 = Math.min(...ys), y1 = Math.max(...ys); const p = (y1 - y0 || 1) * 0.12; y0 -= p; y1 += p;
    const x0 = x - 0.05, x1 = x + 0.05;
    const sx = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r), sy = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
    const cx = sx(x);
    scatter = (
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Predicted voltage with 90% interval at the candidate's ion fraction">
        {niceTicks(y0, y1).map((t) => (<g key={"y" + t}><line x1={m.l} x2={W - m.r} y1={sy(t)} y2={sy(t)} className="grid" /><text x={m.l - 8} y={sy(t) + 4} textAnchor="end">{t}</text></g>))}
        {niceTicks(x0, x1, 4).map((t) => (<g key={"x" + t}><line y1={m.t} y2={H - m.b} x1={sx(t)} x2={sx(t)} className="grid" /><text x={sx(t)} y={H - m.b + 18} textAnchor="middle">{t}</text></g>))}
        <text x={(m.l + W - m.r) / 2} y={H - 8} textAnchor="middle">Ion fraction (discharged)</text>
        <text transform={`translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle">Voltage (V)</text>
        <g style={{ stroke: "var(--soft)", strokeWidth: 2 }}><line x1={cx} x2={cx} y1={sy(lo)} y2={sy(up)} /><line x1={cx - 10} x2={cx + 10} y1={sy(lo)} y2={sy(lo)} /><line x1={cx - 10} x2={cx + 10} y1={sy(up)} y2={sy(up)} /></g>
        <title>{`90% interval ${fmt(lo)} to ${fmt(up)} V`}</title>
        {base.map(([k, v]) => <circle key={k} cx={cx} cy={sy(v)} r="4" style={{ fill: MODEL_COLOR[k] || "var(--soft)" }}><title>{`${MODEL_NAME[k] || k} ${fmt(v)} V`}</title></circle>)}
        <path d={`M${cx} ${sy(r.voltage_V) - 11} l10 11 l-10 11 l-10 -11 z`} style={{ fill: "var(--accent)", stroke: "var(--ink)", strokeWidth: 2 }}><title>{`Ensemble ${fmt(r.voltage_V)} V`}</title></path>
      </svg>
    );
  }
  return (
    <div className="charts">
      <h4>Voltage at this ion fraction</h4>
      {scatter}
      <p className="note">The bar is the 90% interval. The diamond is the final prediction and the dots are the individual models.</p>
      <h4>Model comparison</h4>
      <svg className="chart" viewBox={`0 0 640 ${items.length * 34 + 12}`} role="img" aria-label="Bar chart of model predictions">
        {items.map(([k, name, v, color], i) => {
          const w = Math.max(0, (v / hi) * 380);
          return (
            <g key={k} transform={`translate(0 ${i * 34 + 8})`}>
              <text x="186" y="17" textAnchor="end">{name}</text>
              <rect x="196" y="2" width={w} height="22" rx="3" style={{ fill: color }} />
              <text x={196 + w + 8} y="18" style={{ fill: "var(--ink)", fontWeight: 600 }}>{fmt(v)} V</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export default function Custom({ template }) {
  const [ion, setIon] = useState("Li");
  const [crystal, setCrystal] = useState(CRYSTAL_SYSTEMS[0]);
  const [f, setF] = useState({});
  const [elems, setElems] = useState([blankEl()]);
  const [errs, setErrs] = useState({});
  const [res, setRes] = useState(null);
  const [apiErr, setApiErr] = useState("");
  const [busy, setBusy] = useState(false);
  const results = useRef(null);

  // "Use as starting point" from the Known tab: fill the ion and, if the formula is simple, the stoichiometry.
  useEffect(() => {
    if (!template) return;
    if (IONS.includes(template.ion)) setIon(template.ion);
    const comp = parseFormula(template.formula);
    setElems(comp ? Object.entries(comp).map(([symbol, amount]) => blankEl({ symbol, amount })) : [blankEl()]);
    setErrs({}); setRes(null);
  }, [template]);

  const setV = (k, v) => { setF((p) => ({ ...p, [k]: v })); setErrs((p) => ({ ...p, [k]: undefined })); };
  const setEl = (id, k, v) => { setElems((p) => p.map((e) => (e.id === id ? { ...e, [k]: v } : e))); setErrs((p) => ({ ...p, ["el" + id]: undefined, elems: undefined })); };
  const norm = (s) => { const t = s.trim(); return t.slice(0, 1).toUpperCase() + t.slice(1).toLowerCase(); };
  const anyLattice = () => LATTICE.some(([k]) => !empty(f[k]));

  function validate() {
    const e = {}, n = (k) => Number(f[k]);
    // space group: integer 1..230 and inside the chosen lattice type's range
    const [lo, hi] = SG_RANGES[crystal];
    if (empty(f.sg)) e.sg = "Required";
    else if (!Number.isInteger(n("sg")) || n("sg") < 1 || n("sg") > 230) e.sg = "Enter a whole number from 1 to 230";
    else if (n("sg") < lo || n("sg") > hi) e.sg = `${crystal} space groups are ${lo} to ${hi}`;

    // stoichiometry
    const known = new Set(ELEMENTS), seen = new Set(); let ok = 0, nfw = 0;
    for (const r of elems.filter((r) => r.symbol.trim() || r.amount !== "")) {
      const sym = norm(r.symbol);
      if (!known.has(sym)) e["el" + r.id] = r.symbol.trim() ? `${r.symbol.trim()} is not an element` : "Enter a symbol";
      else if (!(Number(r.amount) > 0) || Number(r.amount) > 100) e["el" + r.id] = "Amount must be above 0, up to 100";
      else { ok++; seen.add(sym); nfw += Number(r.amount); }
    }
    if (!ok) e.elems = "Add at least one element with an amount.";
    else if (seen.size > MAX_ELEMENTS) e.elems = `At most ${MAX_ELEMENTS} different elements.`;

    // ion fractions (ions / all atoms). The API wants ions per formula unit, converted at submit.
    if (empty(f.fD)) e.fD = "Required";
    else if (!(n("fD") > 0 && n("fD") < 1)) e.fD = "Between 0 and 1, not including either";
    if (!empty(f.fC) && !(n("fC") >= 0 && n("fC") < 1)) e.fC = "From 0 up to, not including, 1";
    if (!e.fD && !e.elems && !e.fC && ok) {
      if ((n("fD") * nfw) / (1 - n("fD")) > 20) e.fD = "Too high for this stoichiometry (over 20 ions per formula unit)";
      else if (!empty(f.fC) && (n("fC") * nfw) / (1 - n("fC")) > 20) e.fC = "Too high for this stoichiometry (over 20 ions per formula unit)";
    }

    // optional structure details: all six or none
    if (anyLattice()) {
      for (const [k] of LATTICE) {
        const angle = k.includes("alpha") || k.includes("beta") || k.includes("gamma");
        if (empty(f[k])) e[k] = "Fill all six, or clear them";
        else if (!(n(k) > 0) || n(k) >= (angle ? 180 : 100)) e[k] = angle ? "Between 0 and 180" : "Between 0 and 100";
      }
      if (!LATTICE.some(([k]) => e[k]) && !cellOk(n("lattice_alpha"), n("lattice_beta"), n("lattice_gamma"))) e.lattice_alpha = "These angles don't form a valid cell";
    }
    // optional DFT block: all five or none (all five switches the request to the full model)
    if (DFT_FIELDS.some(([k]) => !empty(f["dft_" + k]))) {
      for (const [k, , min, max] of DFT_FIELDS) {
        if (empty(f["dft_" + k])) e["dft_" + k] = "Fill all five DFT values, or clear them";
        else if (!(n("dft_" + k) >= min && n("dft_" + k) <= max)) e["dft_" + k] = `Between ${min} and ${max}`;
      }
    }
    return e;
  }

  async function submit(ev) {
    ev.preventDefault(); setApiErr("");
    const e = validate(); setErrs(e);
    if (Object.keys(e).length) { document.querySelector(".bad input, .bad-row input")?.focus(); return; }

    const comp = {};
    for (const r of elems.filter((r) => r.symbol.trim())) { const sym = norm(r.symbol); comp[sym] = (comp[sym] || 0) + Number(r.amount); }
    const nfw = Object.values(comp).reduce((a, b) => a + b, 0);
    const perFu = (x) => (x * nfw) / (1 - x);          // fraction = ion / (ion + framework atoms), solved for ion
    const placeholder = !anyLattice();
    const lattice = placeholder ? placeholderLattice(crystal) : Object.fromEntries(LATTICE.map(([k]) => [k, Number(f[k])]));
    const body = {
      working_ion: ion, framework_composition: comp,
      ion_per_fu_discharged: perFu(Number(f.fD)), ion_per_fu_charged: empty(f.fC) ? 0 : perFu(Number(f.fC)),
      space_group_number: Number(f.sg), crystal_system: crystal, ...lattice,
    };

    if (DFT_FIELDS.every(([k]) => !empty(f["dft_" + k])))
      body.dft = { computed_for_ion: ion, ...Object.fromEntries(DFT_FIELDS.map(([k]) => [k, Number(f["dft_" + k])])) };

    setBusy(true);
    try {
      const out = await api("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      setRes({ ...out, placeholder });
      setTimeout(() => results.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }), 50);
    } catch (x) { setApiErr(x.message); } finally { setBusy(false); }
  }

  const num = (id, k, extra = {}) => <input id={id} type="number" step="any" value={f[k] ?? ""} onChange={(e) => setV(k, e.target.value)} {...extra} />;
  const [sgLo, sgHi] = SG_RANGES[crystal];

  return (
    <div className="layout">
      <form className="panel" onSubmit={submit} noValidate autoComplete="off">
        <p className="note">Fields marked <b>*</b> are required. {template && <>Started from <strong>{template.formula}</strong> with {template.ion}.</>}</p>

        <fieldset><legend>Structure</legend>
          <div className="fields">
            <Field id="c-cs" label="Lattice type" req>
              <select id="c-cs" value={crystal} onChange={(e) => { setCrystal(e.target.value); setErrs((p) => ({ ...p, sg: undefined })); }}>{CRYSTAL_SYSTEMS.map((v) => <option key={v}>{v}</option>)}</select>
            </Field>
            <Field id="n-sg" label="Space group" req error={errs.sg} hint={`Whole number, ${sgLo} to ${sgHi} for ${crystal}`}>{num("n-sg", "sg", { step: 1, min: 1, max: 230, inputMode: "numeric" })}</Field>
          </div>
        </fieldset>

        <fieldset><legend>Working ion</legend>
          <div className="fields">
            <Field id="c-ion" label="Ion" req>
              <select id="c-ion" value={ion} onChange={(e) => setIon(e.target.value)}>{IONS.map((v) => <option key={v}>{v}</option>)}</select>
            </Field>
            <Field id="n-fC" label="Working-ion fraction (charged)" error={errs.fC} hint="Ion atoms ÷ all atoms. Blank means 0">{num("n-fC", "fC", { min: 0, max: 1 })}</Field>
            <Field id="n-fD" label="Working-ion fraction (discharged)" req error={errs.fD} hint="Ion atoms ÷ all atoms, 0 to 1">{num("n-fD", "fD", { min: 0, max: 1 })}</Field>
          </div>
        </fieldset>

        <fieldset><legend>Stoichiometry <b aria-hidden>*</b></legend>
          <p className="hint" style={{ marginTop: 0 }}>The host framework, without the working ion. Atoms per formula unit.</p>
          <div className={`elrows ${errs.elems ? "bad" : ""}`}>
            <div className="elhead"><span>Element</span><span>Amount</span><span /></div>
            {elems.map((r) => (
              <div key={r.id} className={`elrow ${errs["el" + r.id] ? "bad-row" : ""}`}>
                <input list="els" aria-label="Element symbol" placeholder="e.g. Fe" value={r.symbol} onChange={(e) => setEl(r.id, "symbol", e.target.value)} spellCheck="false" />
                <input type="number" step="any" min="0" aria-label="Amount" placeholder="e.g. 1" className="req-input" value={r.amount} onChange={(e) => setEl(r.id, "amount", e.target.value)} />
                <button type="button" className="link" onClick={() => setElems((p) => (p.length > 1 ? p.filter((x) => x.id !== r.id) : p))}>Remove</button>
                {errs["el" + r.id] && <small className="msg">{errs["el" + r.id]}</small>}
              </div>
            ))}
          </div>
          {errs.elems && <small className="msg">{errs.elems}</small>}
          <datalist id="els">{ELEMENTS.map((e) => <option key={e} value={e} />)}</datalist>
          <button type="button" className="link" onClick={() => setElems((p) => [...p, blankEl()])}>Add element</button>
        </fieldset>

        <details className="adv"><summary>Optional: structure details (improves reliability)</summary>
          <p className="hint">If you leave these empty, typical placeholder lattice values are used. Enter all six if you know them.</p>
          <div className="fields">
            {LATTICE.map(([k, label]) => <Field key={k} id={"n-" + k} label={label} error={errs[k]}>{num("n-" + k, k, { min: 0 })}</Field>)}
          </div>
        </details>

        <details className="adv"><summary>Optional: DFT values (switches to the full model)</summary>
          <p className="hint">Enter all five or none. They must be the values computed for the working ion selected above. With all five, the more accurate full model is used.</p>
          <div className="fields">
            {DFT_FIELDS.map(([k, label, min, max]) => <Field key={k} id={"n-dft-" + k} label={label} error={errs["dft_" + k]} hint={`${min} to ${max}`}>{num("n-dft-" + k, "dft_" + k, { min, max })}</Field>)}
          </div>
        </details>

        <button className="btn" disabled={busy}>{busy ? "Predicting…" : "Predict voltage"}</button>
        {apiErr && <div className="error" role="alert">{apiErr}</div>}
      </form>

      <div className="panel" ref={results} aria-live="polite">
        {!res ? <p className="empty">Fill in the required fields and select Predict voltage. You will get the voltage, a 90% interval and a confidence rating.</p> : (
          <>
            <h3>Predicted average voltage</h3>
            <div className="big" role="status">{fmt(res.voltage_V)}<small> V</small></div>
            <p className="interval">90% interval: {fmt(res.interval_90[0])} to {fmt(res.interval_90[1])} V</p>
            <p className={`agree ${TIER_CLASS[res.confidence.tier]}`}>
              <span className={`tier ${res.confidence.tier}`}>{TIER_TEXT[res.confidence.tier]}</span> Typical error in this group is {fmt(res.confidence.typical_error_V)} V. Models differ by {fmt(res.model_spread_V)} V.
            </p>
            {res.placeholder && <p className="notice">No lattice lengths or angles were entered, so typical placeholder values were used. Treat this as a rough estimate, and enter the structure details for a more reliable one.</p>}
            <div className="kv">
              <span>Model used</span><b>{res.model_used}</b>
              <span>Cell volume</span><b>{fmt(res.derived.cell_volume_A3, 1)} Å³</b>
              <span>Elements</span><b>{res.derived.n_elements}</b>
              <span>Ion fraction (discharged)</span><b>{fmt(res.derived.ion_fraction_discharged, 3)}</b>
            </div>
            {res.warnings.length > 0 && <ul className="warnlist">{res.warnings.map((w) => <li key={w}>{w}</li>)}</ul>}
            {res.screening_hint && <p className="note">{res.screening_hint}</p>}
            <p className="note">{res.tool_grade}.</p>
            <Charts r={res} />
          </>
        )}
      </div>
    </div>
  );
}