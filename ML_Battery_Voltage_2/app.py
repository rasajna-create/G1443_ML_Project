"""
Flask backend + static frontend for the electrode-voltage predictor.

Local:   python app.py              (http://127.0.0.1:5000)
Render:  gunicorn app:app --workers 1 --threads 2 --timeout 120 --bind 0.0.0.0:$PORT
"""

import os

# One BLAS/OpenMP thread: Render's free tier has a fraction of a CPU, and
# oversubscribed threads make HistGradientBoosting predictions slower, not faster.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import logging  # noqa: E402

from flask import Flask, jsonify, request  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

from inference import LookupUnavailable, Predictor  # noqa: E402

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # custom-candidate payloads are tiny
app.json.sort_keys = False

# Loaded once at import. If an artifact is missing, the deploy fails here with a
# readable message in the Render logs instead of failing on the first request.
predictor = Predictor()


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/health")
def health():
    return jsonify(predictor.health())


@app.get("/api/schema")
def schema():
    resp = jsonify(predictor.schema())
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


@app.get("/api/materials")
def materials():
    resp = jsonify({"materials": predictor.materials()})
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


@app.get("/api/profile")
def profile():
    formula = (request.args.get("formula") or "").strip()
    ion = (request.args.get("ion") or "").strip()
    if not formula or not ion:
        raise ValueError("Provide both 'formula' and 'ion'.")
    return jsonify(predictor.profile(formula, ion))


@app.get("/api/template/<int:row_id>")
def template(row_id: int):
    return jsonify(predictor.template(row_id))


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        raise ValueError("Request body must be valid JSON.")
    return jsonify(predictor.predict_custom(payload))


# ------------------------------------------------------------------ errors
@app.errorhandler(ValueError)
def bad_request(e):
    return jsonify(error=str(e)), 400


@app.errorhandler(KeyError)
def not_found(e):
    return jsonify(error=e.args[0] if e.args else "Not found."), 404


@app.errorhandler(LookupUnavailable)
def unavailable(e):
    return jsonify(error=str(e)), 503


@app.errorhandler(Exception)
def unexpected(e):
    if isinstance(e, HTTPException):
        if request.path.startswith("/api/"):
            return jsonify(error=e.description), e.code
        return e
    logging.exception("Unhandled error")
    return jsonify(error="Unexpected server error. Check the Render logs."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
