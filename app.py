import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

model = joblib.load("model.pkl")
with open("meta.json", "r", encoding="utf-8") as f:
    META = json.load(f)

FEATURES = META["features"]
DEFAULTS = META["defaults"]

# الحقول اللي بتظهر للمستخدم مباشرة (الأهم في التأثير على السعر)
PRIMARY_FIELDS = [
    {"key": "rm", "label": "Average rooms per home", "min": 3, "max": 9, "step": 0.1},
    {"key": "lstat", "label": "Lower-status population nearby (%)", "min": 1, "max": 38, "step": 0.5},
    {"key": "crim", "label": "Local crime rate", "min": 0, "max": 90, "step": 0.5},
    {"key": "dis", "label": "Distance to employment centers", "min": 1, "max": 13, "step": 0.1},
    {"key": "nox", "label": "Air pollution index", "min": 0.35, "max": 0.9, "step": 0.01},
    {"key": "ptratio", "label": "Pupil-teacher ratio nearby", "min": 12, "max": 22, "step": 0.5},
]

# Remaining fields default automatically to the median (optional advanced options)
ADVANCED_FIELDS = [f for f in FEATURES if f not in [p["key"] for p in PRIMARY_FIELDS]]
ADVANCED_LABELS = {
    "zn": "Large residential lots (%)",
    "indus": "Commercial/industrial land (%)",
    "chas": "Bounds the Charles River",
    "age": "Older buildings nearby (%)",
    "rad": "Highway accessibility index",
    "tax": "Property tax rate",
    "b": "Historical demographic index",
}


@app.route("/")
def index():
    return render_template(
        "index.html",
        primary_fields=PRIMARY_FIELDS,
        advanced_fields=[{"key": k, "label": ADVANCED_LABELS.get(k, k), "default": DEFAULTS[k]} for k in ADVANCED_FIELDS],
        r2=round(META["metrics"]["r2"] * 100, 1),
        mae=round(META["metrics"]["mae"], 2),
        model_name=META["model_name"],
        feature_importance=sorted(META["feature_importance"].items(), key=lambda x: -x[1])[:6],
        importance_labels={**{p["key"]: p["label"] for p in PRIMARY_FIELDS}, **ADVANCED_LABELS},
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)
    row = dict(DEFAULTS)  # نبدأ بالقيم المتوسطة كخط أساس
    for key in FEATURES:
        if key in payload and payload[key] not in (None, ""):
            try:
                row[key] = float(payload[key])
            except (TypeError, ValueError):
                pass

    X = pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES)
    pred_thousands = float(model.predict(X)[0])
    price_usd = max(pred_thousands, 0) * 1000  # medv بالداتاسيت الأصلي بالآلاف دولار

    return jsonify({
        "price_usd": round(price_usd, 2),
        "price_thousands": round(pred_thousands, 2),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
