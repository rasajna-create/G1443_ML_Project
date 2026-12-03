import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { api } from "./api.js";
import Hero from "./Hero.jsx";
import BatteryIconMainWebHeader from "./assets/BatteryIconMainWebHeader.png";
import Reveal from "./Reveal.jsx";
import Known from "./Known.jsx";
import Custom from "./Custom.jsx";
import Stats from "./Stats.jsx";
import ThemeToggle from "./ThemeToggle.jsx";


const STEPS = [
  ["Choose the material", "Select a known electrode from the dataset, or enter lattice values and elements for your own candidate."],
  ["Model voting", "Each of the models predicts a voltage. A final ridge model blends them."],
  ["Agreement", "When the models disagreement is large, the candidate is probably far from the training data. Trust this prediction with caution."],
];

export default function App() {
  // The FastAPI backend has no /schema or /materials, so the page only checks that the server is up.
  const [ready, setReady] = useState(false);
  const [tab, setTab] = useState("known");
  const [template, setTemplate] = useState(null);
  const [err, setErr] = useState("");
  const [waking, setWaking] = useState(false);

  useEffect(() => {
  let stop = false;
  const wake = setTimeout(() => setWaking(true), 2500);
  (async () => {
    const t0 = Date.now();
    while (!stop) {
      try { await api("/health"); if (!stop) { setReady(true); setErr(""); } break; }
      catch (e) {
  if (Date.now() - t0 > 20000) setErr(`Cannot reach server (${e.name}: ${e.message}) from ${location.href}`);
  await new Promise((r) => setTimeout(r, 3000));
}
    }
    clearTimeout(wake); if (!stop) setWaking(false);
  })();
  return () => { stop = true; clearTimeout(wake); };
}, []);

  return (
    <>
      <nav className="nav">
        <img src={BatteryIconMainWebHeader} alt="" className="logo" width="40" height="40" />
        <strong>Voltage</strong>
        <a href="#try">Predictor</a>
        <a href="#results">Results</a>
        <a href="#how">About</a>
        <ThemeToggle />
      </nav>
      <Hero />
      <main>
        {ready && <Stats />}
        <section id="how" className="section">
          <Reveal as="h2">How the prediction is made</Reveal>
          <div className="steps">
            {STEPS.map(([t, d], i) => (<Reveal key={t} delay={i * 0.12} className="step"><h3>{t}</h3><p>{d}</p></Reveal>))}
          </div>
        </section>
        <section id="try" className="section">
          <Reveal as="h2">Try the predictor</Reveal>
          {waking && <p className="notice">The server is waking up. The first load can take about a minute.</p>}
          {err && <p className="error" role="alert">{err}</p>}
          {ready && (
            <Reveal>
              <div className="tabs" role="tablist">
                {[["known", "Known material"], ["custom", "Custom candidate"]].map(([k, l]) => (
                  <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>
                    {l}{tab === k && <motion.i layoutId="tab-bar" className="bar" />}
                  </button>
                ))}
              </div>
              {tab === "known"
                ? <Known onUse={(t) => { setTemplate(t); setTab("custom"); }} />
                : <Custom template={template} />}
            </Reveal>
          )}
        </section>
      </main>
      <footer>
        Predictions are screening estimates, not accurate values.<br />
        Check how closely the three models agree as well as the range of errors before trusting the given prediction.<br />
        <a href = "https://github.com/rasajna-create/G1443_ML_Project">Github Link</a>
      </footer>
    </>
  );
}