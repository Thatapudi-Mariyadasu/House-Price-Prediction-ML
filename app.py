"""
House Price Prediction - Flask app for Vercel.

Vercel looks for a top-level variable named `app` in this file.
The model is a Random Forest stored in model/forest.npz and evaluated with
plain NumPy, so the deployment needs only Flask + NumPy.
"""
import json
import math
import os

import numpy as np
from flask import Flask, Response, jsonify, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "forest.npz")

# name, label, hint, min, max, default
FEATURES = [
    ("MedInc", "Median income", "In $10,000 units (5 = $50,000)", 0.5, 15.0, 5.0),
    ("HouseAge", "House age", "Median age of houses (years)", 1, 52, 20),
    ("AveRooms", "Average rooms", "Rooms per household", 1, 50, 6.0),
    ("AveBedrms", "Average bedrooms", "Bedrooms per household", 0.3, 15, 1.0),
    ("Population", "Population", "People living in the district", 3, 40000, 1000),
    ("AveOccup", "Average occupancy", "People per household", 0.5, 50, 3.0),
    ("Latitude", "Latitude", "California: 32.5 to 42.0", 32.5, 42.0, 34.0),
    ("Longitude", "Longitude", "California: -124.4 to -114.3", -124.4, -114.3, -118.0),
]

_model = None


def load_model():
    """Load the exported forest once and keep it in memory."""
    global _model
    if _model is None:
        with np.load(MODEL_PATH, allow_pickle=False) as d:
            _model = {
                "left": d["left"].tolist(),
                "right": d["right"].tolist(),
                "feature": d["feature"].tolist(),
                "threshold": d["threshold"].tolist(),
                "value": d["value"].tolist(),
                "roots": d["roots"].tolist(),
                "meta": json.loads(str(d["meta"])),
            }
    return _model


def predict_one(m, values):
    """Average the prediction of every tree (same rule scikit-learn uses)."""
    x = [float(np.float32(v)) for v in values]
    left, right = m["left"], m["right"]
    feat, thr, val = m["feature"], m["threshold"], m["value"]
    total = 0.0
    for root in m["roots"]:
        node = root
        while left[node] != -1:
            node = left[node] if x[feat[node]] <= thr[node] else right[node]
        total += val[node]
    return total / len(m["roots"])


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Predictor</title>
<style>
  :root { --bg:#f4f6fb; --card:#fff; --text:#1f2937; --muted:#6b7280;
          --primary:#2563eb; --border:#e5e7eb; --ok:#065f46; --okbg:#d1fae5;
          --err:#991b1b; --errbg:#fee2e2; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#0f172a; --card:#1e293b; --text:#e5e7eb; --muted:#94a3b8;
            --primary:#3b82f6; --border:#334155; --ok:#a7f3d0; --okbg:#064e3b;
            --err:#fecaca; --errbg:#7f1d1d; }
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
         background:var(--bg); color:var(--text); }
  .wrap { max-width: 760px; margin: 0 auto; padding: 24px 16px 48px; }
  h1 { margin: 0 0 4px; font-size: 1.7rem; }
  .sub { color: var(--muted); margin: 0 0 20px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px;
          padding:20px; margin-bottom:18px; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:14px; }
  label { display:block; font-weight:600; font-size:.9rem; margin-bottom:4px; }
  .hint { color:var(--muted); font-size:.75rem; margin-top:3px; }
  input { width:100%; padding:10px; border-radius:8px; border:1px solid var(--border);
          background:var(--bg); color:var(--text); font-size:1rem; }
  input:focus { outline:2px solid var(--primary); }
  .row { display:flex; gap:10px; margin-top:18px; flex-wrap:wrap; }
  button { padding:11px 20px; border-radius:8px; border:0; font-size:1rem; cursor:pointer; }
  .primary { background:var(--primary); color:#fff; font-weight:600; }
  .ghost { background:transparent; color:var(--text); border:1px solid var(--border); }
  button:disabled { opacity:.6; cursor:wait; }
  #result { margin-top:16px; padding:16px; border-radius:10px; display:none; }
  #result.ok { display:block; background:var(--okbg); color:var(--ok); }
  #result.err { display:block; background:var(--errbg); color:var(--err); }
  .price { font-size:2rem; font-weight:700; }
  table { width:100%; border-collapse:collapse; font-size:.95rem; }
  th, td { text-align:left; padding:8px; border-bottom:1px solid var(--border); }
  .note { color:var(--muted); font-size:.8rem; }
</style>
</head>
<body>
<div class="wrap">
  <h1>House Price Predictor</h1>
  <p class="sub">Random Forest model trained on the California Housing dataset.</p>

  <div class="card">
    <div class="grid" id="fields"></div>
    <div class="row">
      <button class="primary" id="go">Predict price</button>
      <button class="ghost" id="reset" type="button">Reset example</button>
    </div>
    <div id="result"></div>
  </div>

  <div class="card" id="metricsCard" style="display:none">
    <strong>Model performance (test data)</strong>
    <table>
      <thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R&sup2;</th></tr></thead>
      <tbody id="metrics"></tbody>
    </table>
    <p class="note">MAE and RMSE are in units of $100,000.</p>
  </div>

  <p class="note">This is a learning project. The data is a historical California
  district-level dataset (target capped at $500,000). The output is a model estimate,
  not a real property valuation.</p>
</div>

<script>
var FIELDS = [];
var box = document.getElementById("fields");
var out = document.getElementById("result");
var btn = document.getElementById("go");

function show(cls, html) { out.className = cls; out.innerHTML = html; }

function build(fields) {
  FIELDS = fields;
  box.innerHTML = "";
  fields.forEach(function (f) {
    var d = document.createElement("div");
    d.innerHTML = '<label for="' + f.name + '">' + f.label + '</label>' +
      '<input id="' + f.name + '" type="number" step="any" min="' + f.min +
      '" max="' + f.max + '" value="' + f.default + '">' +
      '<div class="hint">' + f.hint + '</div>';
    box.appendChild(d);
  });
}

function reset() {
  FIELDS.forEach(function (f) { document.getElementById(f.name).value = f.default; });
  out.className = "";
}

fetch("/api/info").then(function (r) { return r.json(); }).then(function (info) {
  build(info.fields);
  if (!info.model_ready) {
    show("err", "The model file is not uploaded yet (model/forest.npz).");
    btn.disabled = true;
  }
  if (info.metrics) {
    var rows = "";
    Object.keys(info.metrics).forEach(function (name) {
      var m = info.metrics[name];
      rows += "<tr><td>" + name + "</td><td>" + m.MAE + "</td><td>" + m.RMSE +
              "</td><td>" + m.R2 + "</td></tr>";
    });
    document.getElementById("metrics").innerHTML = rows;
    document.getElementById("metricsCard").style.display = "block";
  }
});

btn.addEventListener("click", function () {
  var body = {};
  FIELDS.forEach(function (f) { body[f.name] = document.getElementById(f.name).value; });
  btn.disabled = true; btn.textContent = "Predicting...";
  fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" },
                      body: JSON.stringify(body) })
    .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, j: j }; }); })
    .then(function (res) {
      if (res.ok) {
        show("ok", '<div>Estimated median house value</div><div class="price">$' +
             Number(res.j.price_usd).toLocaleString("en-US") + "</div>");
      } else {
        show("err", res.j.error || "Something went wrong.");
      }
    })
    .catch(function () { show("err", "Could not reach the server. Try again."); })
    .finally(function () { btn.disabled = false; btn.textContent = "Predict price"; });
});

document.getElementById("reset").addEventListener("click", reset);
</script>
</body>
</html>
"""


def model_ready():
    return os.path.exists(MODEL_PATH)


@app.route("/")
def home():
    return Response(PAGE, mimetype="text/html")


@app.route("/api/info")
def info():
    fields = [
        {"name": n, "label": l, "hint": h, "min": lo, "max": hi, "default": d}
        for n, l, h, lo, hi, d in FEATURES
    ]
    metrics = None
    ready = model_ready()
    if ready:
        try:
            metrics = load_model()["meta"].get("metrics")
        except Exception:
            ready = False
    return jsonify({"fields": fields, "model_ready": ready, "metrics": metrics})


@app.route("/predict", methods=["POST"])
def predict():
    if not model_ready():
        return jsonify({"error": "Model file model/forest.npz is missing."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send the inputs as JSON."}), 400

    values = []
    for name, label, _hint, lo, hi, _d in FEATURES:
        raw = data.get(name)
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return jsonify({"error": f"{label} must be a number."}), 400
        if not math.isfinite(v):
            return jsonify({"error": f"{label} must be a real number."}), 400
        if v < lo or v > hi:
            return jsonify({"error": f"{label} must be between {lo} and {hi}."}), 400
        values.append(v)

    try:
        units = predict_one(load_model(), values)
    except Exception:
        return jsonify({"error": "Prediction failed on the server."}), 500

    return jsonify({
        "price_units": round(units, 4),
        "price_usd": round(units * 100000),
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_ready": model_ready()})


if __name__ == "__main__":
    app.run(debug=True)
