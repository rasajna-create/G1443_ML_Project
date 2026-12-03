import { useEffect, useState } from "react";
import { api, fmt, isNum } from "./api.js";
import { IONS } from "./constants.js";

function niceTicks(min, max, n = 5) {
  const raw = (max - min) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let t = Math.ceil(min / step) * step; t <= max + 1e-9; t += step) out.push(+t.toPrecision(10));
  return out;
}

// Predicted vs DFT voltage. The new known-material data has no ion-concentration column,
// so this parity plot replaces the old voltage-vs-x plot. Points on the diagonal are perfect.
function Parity({ rows, model }) {
  const pts = rows.filter((r) => isNum(r.dft_voltage_V) && isNum(r[model]?.pred_V));
  if (!pts.length) return null;
  const W = 720, H = 380, m = { l: 56, r: 16, t: 14, b: 50 };
  const all = pts.flatMap((r) => [r.dft_voltage_V, r[model].pred_V]);
  let lo = Math.min(...all), hi = Math.max(...all);
  const p = (hi - lo || 1) * 0.08; lo -= p; hi += p;
  const sx = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
  const sy = (v) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b);
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Predicted versus DFT voltage">
      {niceTicks(lo, hi).map((t) => (
        <g key={t}>
          <line x1={m.l} x2={W - m.r} y1={sy(t)} y2={sy(t)} className="grid" /><text x={m.l - 8} y={sy(t) + 4} textAnchor="end">{t}</text>
          <line y1={m.t} y2={H - m.b} x1={sx(t)} x2={sx(t)} className="grid" /><text x={sx(t)} y={H - m.b + 18} textAnchor="middle">{t}</text>
        </g>
      ))}
      <line x1={sx(lo)} y1={sy(lo)} x2={sx(hi)} y2={sy(hi)} className="err-line" strokeDasharray="5 5" />
      <text x={(m.l + W - m.r) / 2} y={H - 8} textAnchor="middle">DFT voltage (V)</text>
      <text transform={`translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle">Predicted voltage (V)</text>
      {pts.map((r) => {
        const seen = r.split === "train";
        return (
          <circle key={r.row_id} cx={sx(r.dft_voltage_V)} cy={sy(r[model].pred_V)} r={seen ? 5 : 5.5} className={seen ? "pt-dft" : "pt-pred"}>
            <title>{`${seen ? "Seen in training" : "Held out"}: DFT ${fmt(r.dft_voltage_V)} V, predicted ${fmt(r[model].pred_V)} V`}</title>
          </circle>
        );
      })}
    </svg>
  );
}

export default function Known({ onUse }) {
  const [formula, setFormula] = useState("");
  const [sugg, setSugg] = useState([]);
  const [ions, setIons] = useState(IONS);
  const [ion, setIon] = useState("");
  const [model, setModel] = useState("lite");
  const [rows, setRows] = useState(null);
  const [shown, setShown] = useState({ formula: "", ion: "" });
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);

  // Autocomplete from the server; once the text is an exact known formula, narrow the ion list to it.
  useEffect(() => {
    const q = formula.trim();
    if (!q) { setSugg([]); setIons(IONS); return; }
    const t = setTimeout(async () => {
      try {
        const d = await api("/known/formulas?" + new URLSearchParams({ q, limit: 15 }));
        setSugg(d.formulas);
        if (d.formulas.some((f) => f.toLowerCase() === q.toLowerCase())) setIons((await api("/known/ions?" + new URLSearchParams({ formula: q }))).ions);
        else setIons(IONS);
      } catch { setSugg([]); }
    }, 250);
    return () => clearTimeout(t);
  }, [formula]);

  const ionValue = ions.includes(ion) ? ion : ions[0];

  async function run(f = formula, i = ionValue) {
    setErr(""); setBusy(true);
    try {
      const d = await api("/known/materials?" + new URLSearchParams({ formula: f.trim(), ion: i, limit: 200 }));
      setRows(d.rows); setShown({ formula: d.rows[0].formula, ion: i });
    } catch (e) { setErr(e.message); } finally { setBusy(false); }
  }

  const test = rows ? rows.filter((r) => r.split === "test") : [];
  const heldOutMae = test.length ? test.reduce((s, r) => s + Math.abs(r[model].error_V), 0) / test.length : null;

  return (
    <div className="layout">
      <div className="panel">
        <form onSubmit={(e) => { e.preventDefault(); run(); }} autoComplete="off" style={{ display: "grid", gap: 18 }}>
          <div className="field req">
            <label htmlFor="formula">Framework formula <b aria-hidden>*</b></label>
            <input id="formula" list="formulas" value={formula} onChange={(e) => setFormula(e.target.value)} placeholder="FePO4" spellCheck="false" required />
            <datalist id="formulas">{sugg.map((f) => <option key={f} value={f} />)}</datalist>
          </div>
          <div className="field req">
            <label htmlFor="ion">Working ion <b aria-hidden>*</b></label>
            <select id="ion" value={ionValue} onChange={(e) => setIon(e.target.value)}>{ions.map((i) => <option key={i}>{i}</option>)}</select>
          </div>
          <div className="field">
            <label htmlFor="model">Model shown</label>
            <select id="model" value={model} onChange={(e) => setModel(e.target.value)}>
              <option value="lite">Lite (no DFT inputs)</option>
              <option value="full">Full (uses DFT inputs)</option>
            </select>
          </div>
          <div className="row">
            <button className="btn" disabled={busy}>{busy ? "Loading…" : "Show known entries"}</button>
            <button type="button" className="link" onClick={() => { setFormula("FePO4"); setIon("Li"); run("FePO4", "Li"); }}>Try FePO4 with Li</button>
          </div>
          {err && <div className="error" role="alert">{err}</div>}
        </form>
      </div>

      <div className="panel" aria-live="polite">
        {!rows ? <p className="empty">Choose a material to compare the model’s prediction with the DFT voltage for each entry in the dataset.</p> : (
          <>
            <h3>{shown.formula} with {shown.ion}</h3>
            <div className="stats">
              <div><span className="num">{rows.length}</span>entries</div>
              <div><span className="num">{test.length}</span>held out</div>
              <div><span className="num">{heldOutMae === null ? "n/a" : `${fmt(heldOutMae)} V`}</span>mean error, held out only</div>
            </div>
            {rows.length > test.length && <p className="note">{rows.length - test.length} of these entries were in the training data, so their predictions are not an honest accuracy test. The error figure above uses held-out entries only.</p>}
            <div className="legend"><span><i className="sw pred" />Held out</span><span><i className="sw dft" />Seen in training</span><span>Dashed line: perfect prediction</span></div>
            <Parity rows={rows} model={model} />
            <div className="tablewrap"><table>
              <thead><tr><th>DFT (V)</th><th>Predicted (V)</th><th>Error (V)</th><th>Spread (V)</th><th>Set</th></tr></thead>
              <tbody>{rows.map((r) => (
                <tr key={r.row_id}><td>{fmt(r.dft_voltage_V)}</td><td>{fmt(r[model].pred_V)}</td><td>{fmt(r[model].error_V)}</td><td>{fmt(r[model].spread_V)}</td>
                  <td>{r.split === "train" ? "Training" : "Held out"}</td></tr>))}</tbody>
            </table></div>
            <button type="button" className="link" onClick={() => onUse({ formula: shown.formula, ion: shown.ion })}>Use {shown.formula} as a starting point in Custom</button>
          </>
        )}
      </div>
    </div>
  );
}