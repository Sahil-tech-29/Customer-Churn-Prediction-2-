import json
import sqlite3
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template, g

DB_PATH = "churn.db"
MODEL_PATH = "model/churn_model.joblib"
SCHEMA_PATH = "model/schema.json"
METRICS_PATH = "model/metrics.json"

app = Flask(__name__)

# ---------------------------------------------------------------------
# Load model + schema + metrics once at startup
# ---------------------------------------------------------------------
model_pipeline = joblib.load(MODEL_PATH)

with open(SCHEMA_PATH) as f:
    SCHEMA = json.load(f)

with open(METRICS_PATH) as f:
    METRICS = json.load(f)

REQUIRED_FIELDS = SCHEMA["categorical_cols"] + SCHEMA["numeric_cols"]


# ---------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def insert_prediction(payload, prediction_label, probability):
    db = get_db()
    db.execute(
        """
        INSERT INTO predictions (
            customer_name, gender, senior_citizen, partner, dependents,
            tenure, phone_service, multiple_lines, internet_service,
            online_security, tech_support, contract, paperless_billing,
            payment_method, monthly_charges, total_charges,
            churn_prediction, churn_probability
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            payload.get("customer_name", "Unknown"),
            payload["gender"],
            int(payload["SeniorCitizen"]),
            payload["Partner"],
            payload["Dependents"],
            int(payload["tenure"]),
            payload["PhoneService"],
            payload["MultipleLines"],
            payload["InternetService"],
            payload["OnlineSecurity"],
            payload["TechSupport"],
            payload["Contract"],
            payload["PaperlessBilling"],
            payload["PaymentMethod"],
            float(payload["MonthlyCharges"]),
            float(payload["TotalCharges"]),
            prediction_label,
            float(probability),
        ),
    )
    db.commit()


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------
def validate_payload(data):
    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return f"Missing required fields: {', '.join(missing)}"

    for col in SCHEMA["categorical_cols"]:
        valid_values = SCHEMA["categories"][col]
        if data[col] not in valid_values:
            return f"Invalid value '{data[col]}' for '{col}'. Expected one of {valid_values}"

    try:
        for col in SCHEMA["numeric_cols"]:
            float(data[col])
    except (ValueError, TypeError):
        return f"Field '{col}' must be numeric"

    return None


# ---------------------------------------------------------------------
# Web UI routes
# ---------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html", schema=SCHEMA, metrics=METRICS)


@app.route("/dashboard")
def dashboard():
    db = get_db()
    rows = db.execute(
        "SELECT * FROM predictions ORDER BY created_at DESC LIMIT 100"
    ).fetchall()
    history = [dict(r) for r in rows]

    total = len(history)
    churn_count = sum(1 for h in history if h["churn_prediction"] == "Yes")
    churn_rate = round((churn_count / total) * 100, 1) if total else 0

    return render_template(
        "dashboard.html",
        history=history,
        total=total,
        churn_count=churn_count,
        churn_rate=churn_rate,
        metrics=METRICS,
    )


# ---------------------------------------------------------------------
# REST API
# ---------------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model_pipeline is not None})


@app.route("/api/schema", methods=["GET"])
def get_schema():
    """Returns the expected input schema for the model (fields + valid categories)."""
    return jsonify(SCHEMA)


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    """Returns model evaluation metrics computed at training time."""
    return jsonify(METRICS)


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Predicts churn probability for a single customer.
    Expects JSON body with all required fields (see /api/schema).
    Stores the prediction in SQLite and returns the result.
    """
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    error = validate_payload(data)
    if error:
        return jsonify({"error": error}), 400

    input_row = {col: data[col] for col in REQUIRED_FIELDS}
    X = pd.DataFrame([input_row])

    proba = float(model_pipeline.predict_proba(X)[0, 1])
    prediction = "Yes" if proba >= 0.5 else "No"

    if proba >= 0.7:
        risk_level = "High"
    elif proba >= 0.4:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    insert_prediction(data, prediction, proba)

    return jsonify({
        "churn_prediction": prediction,
        "churn_probability": round(proba, 4),
        "risk_level": risk_level,
        "timestamp": datetime.utcnow().isoformat(),
    })


@app.route("/api/predict/batch", methods=["POST"])
def predict_batch():
    """
    Predicts churn for multiple customers at once.
    Expects JSON body: {"customers": [ {...}, {...}, ... ]}
    """
    body = request.get_json(silent=True)
    if not body or "customers" not in body:
        return jsonify({"error": "Request must contain a 'customers' list"}), 400

    customers = body["customers"]
    results = []

    for i, data in enumerate(customers):
        error = validate_payload(data)
        if error:
            results.append({"index": i, "error": error})
            continue

        input_row = {col: data[col] for col in REQUIRED_FIELDS}
        X = pd.DataFrame([input_row])
        proba = float(model_pipeline.predict_proba(X)[0, 1])
        prediction = "Yes" if proba >= 0.5 else "No"

        insert_prediction(data, prediction, proba)
        results.append({
            "index": i,
            "churn_prediction": prediction,
            "churn_probability": round(proba, 4),
        })

    return jsonify({"results": results, "count": len(results)})


@app.route("/api/history", methods=["GET"])
def history():
    """Returns the most recent predictions stored in SQLite."""
    limit = request.args.get("limit", 50, type=int)
    db = get_db()
    rows = db.execute(
        "SELECT * FROM predictions ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/history/<int:record_id>", methods=["DELETE"])
def delete_history(record_id):
    """Deletes a single prediction record by id."""
    db = get_db()
    db.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
    db.commit()
    return jsonify({"deleted": record_id})


@app.route("/api/stats", methods=["GET"])
def stats():
    """Returns aggregate stats over all stored predictions."""
    db = get_db()
    total = db.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]
    churned = db.execute(
        "SELECT COUNT(*) AS c FROM predictions WHERE churn_prediction = 'Yes'"
    ).fetchone()["c"]
    avg_prob = db.execute(
        "SELECT AVG(churn_probability) AS a FROM predictions"
    ).fetchone()["a"]

    by_contract = db.execute(
        """SELECT contract, COUNT(*) as count,
                  SUM(CASE WHEN churn_prediction='Yes' THEN 1 ELSE 0 END) as churned
           FROM predictions GROUP BY contract"""
    ).fetchall()

    return jsonify({
        "total_predictions": total,
        "predicted_churned": churned,
        "predicted_retained": total - churned,
        "churn_rate_pct": round((churned / total) * 100, 2) if total else 0,
        "avg_churn_probability": round(avg_prob, 4) if avg_prob else 0,
        "by_contract": [dict(r) for r in by_contract],
        "model_metrics": METRICS,
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
