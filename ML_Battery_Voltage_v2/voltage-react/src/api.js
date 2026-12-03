// FastAPI reports errors as {detail: "text"} or, for validation, {detail: [{loc, msg}, ...]}.
function errorText(d) {
  if (!d) return "";
  const det = d.detail;
  if (typeof det === "string") return det;
  if (Array.isArray(det))
    return det.map((e) => {
      const loc = (e.loc || []).filter((x) => x !== "body").join(" › ");
      const msg = String(e.msg || "").replace(/^Value error, /, "");
      return loc ? `${loc}: ${msg}` : msg;
    }).join(" · ");
  return d.error || "";
}

export async function api(path, opts) {
  const res = await fetch(path, opts);
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON error page */ }
  if (!res.ok) throw new Error(errorText(data) || `Request failed (${res.status}).`);
  return data;
}
export const isNum = (v) => typeof v === "number" && Number.isFinite(v);
export const fmt = (v, d = 2) => (isNum(v) ? v.toFixed(d) : "n/a");
export const pretty = (n) => n.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());