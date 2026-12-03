import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")   # N workers x 1 thread each
import functools, json, time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from .schema import Material, Batch
from .service import Service
from .known import router as known_router, KnownStore, PATH as KNOWN_PATH
S = {}
@asynccontextmanager
async def lifespan(app):
    S["svc"] = Service()          # artifacts loaded once; never retrain on boot
    app.state.known = KnownStore() if KNOWN_PATH.exists() else None   # precomputed lookup, loaded once
    yield
app = FastAPI(title="Electrode voltage predictor", version="2.0.0", lifespan=lifespan)
# Browsers on another origin (e.g. a React dev server) are blocked unless the API allows them. Configure with CORS_ORIGINS="https://my-site.com,http://localhost:5173"
_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["GET", "POST"], allow_headers=["*"])
app.include_router(known_router)

@functools.lru_cache(maxsize=2048)
def _cached(key: str): return S["svc"].predict_one(Material.model_validate_json(key))

@app.get("/health")
def health(): return {"status": "ok", "models": list(S["svc"].models) if "svc" in S else []}
@app.get("/model-info")
def info():
    out = {}
    for t, a in S["svc"].models.items():
        u = a["uncertainty"]
        out[t] = {**{k: a[k] for k in ("version", "trained", "n_train", "tier")}, "interval_method": u["method"], "interval_coverage_target": 1 - u["alpha"],
                  "confidence_tiers": u["tiers"], "applicability_check_informative": u["ad_informative"], "per_ion_validation": u["ion_context"],
                  "range_bias_by_predicted_range": u["range_bias"], "screening_evidence": u["screening"], "overall_validation_MAE_V": round(u["overall_oof_MAE"], 3),
                  "guidance": "coarse screening tool: shortlist, then confirm with DFT" if t == "lite" else "screening tool with DFT inputs"}
    return out
@app.post("/predict")
def predict(m: Material):
    t = time.perf_counter(); r = _cached(m.model_dump_json()); r = dict(r, latency_ms=round((time.perf_counter()-t)*1000, 1)); return r
@app.post("/predict/batch")
def predict_batch(b: Batch):
    return S["svc"].predict_many(b.items)

# Optional: serve a built frontend from this same app (no CORS needed). Set FRONTEND_DIR=path/to/dist. Mounted last so API routes win.
if os.getenv("FRONTEND_DIR") and os.path.isdir(os.environ["FRONTEND_DIR"]):
    app.mount("/", StaticFiles(directory=os.environ["FRONTEND_DIR"], html=True), name="frontend")
