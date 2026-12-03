import { useEffect, useRef, useState } from "react";
import { animate, useInView, useReducedMotion } from "framer-motion";
import { api } from "./api.js";
import Reveal from "./Reveal.jsx";

// Counts up from 0 the first time it scrolls into view (jumps straight to the value if motion is reduced).
function Count({ to, decimals = 2, suffix = "" }) {
  const ref = useRef(null);
  const inView = useInView(ref, { once: true, margin: "-80px" });
  const still = useReducedMotion();
  const [v, setV] = useState(0);
  useEffect(() => {
    if (!inView) return;
    if (still) { setV(to); return; }
    const c = animate(0, to, { duration: 1.4, ease: "easeOut", onUpdate: setV });
    return () => c.stop();
  }, [inView, to, still]);
  return <span ref={ref}>{v.toFixed(decimals)}{suffix}</span>;
}

// Live numbers from /known/stats, which the backend computes on held-out test rows only.
export default function Stats() {
  const [s, setS] = useState(null);
  useEffect(() => { api("/known/stats").then(setS).catch(() => setS(null)); }, []);
  if (!s || !s.lite || !s.full) return null;

  const cards = [
    ["Full model", "R²", s.full.R2, 2, ""],
    ["Lite model", "R²", s.lite.R2, 2, ""],
    ["Full model", "mean error", s.full.MAE, 2, " V"],
    ["Lite model", "mean error", s.lite.MAE, 2, " V"],
  ];
  return (
    <section id="results" className="section">
      <Reveal as="h2">How accurate is it?</Reveal>
      <Reveal className="note" style={{ marginTop: 12 }}>
        Measured on {s.n_test.toLocaleString()} entries the models never saw during training. An R² of 1 would be perfect, and 0 is no better than always guessing the average.
      </Reveal>
      <div className="scores">
        {cards.map(([model, what, value, d, suffix], i) => (
          <Reveal key={model + what} delay={i * 0.1} className="score">
            <b><Count to={value} decimals={d} suffix={suffix} /></b>
            <span>{model}</span>
            <small>{what}</small>
          </Reveal>
        ))}
      </div>
      <p className="note">Lite uses composition and structure only. Full also uses DFT inputs. Both are screening tools: use them to shortlist, then confirm promising candidates with DFT.</p>
    </section>
  );
}