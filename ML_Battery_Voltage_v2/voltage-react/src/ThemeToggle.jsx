import { useLayoutEffect, useState } from "react";

// Circular button: shows a sun in light mode and morphs into a moon in dark mode.
// The shape change is pure CSS (see .theme-toggle in styles.css), driven by data-theme on <html>.
export default function ThemeToggle() {
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem("theme") || "dark"; } catch { return "dark"; }
  });

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("theme", theme); } catch { /* private mode */ }
  }, [theme]);

  const dark = theme === "dark";
  const label = dark ? "Switch to light mode" : "Switch to dark mode";

  return (
    <button type="button" className="theme-toggle" onClick={() => setTheme(dark ? "light" : "dark")} aria-label={label} title={label}>
      <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
        <mask id="moon-mask" maskUnits="userSpaceOnUse" x="0" y="0" width="24" height="24">
          <rect width="24" height="24" fill="#fff" />
          <circle className="cut" cx="12" cy="12" r="7" fill="#000" />
        </mask>
        <g mask="url(#moon-mask)">
          <circle className="core" cx="12" cy="12" r="5" fill="currentColor" />
        </g>
        <g className="rays" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          {[0, 45, 90, 135, 180, 225, 270, 315].map((a) => (
            <line key={a} x1="12" y1="2.5" x2="12" y2="5" transform={`rotate(${a} 12 12)`} />
          ))}
        </g>
      </svg>
    </button>
  );
}