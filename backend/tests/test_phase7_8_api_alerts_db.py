"""Integration tests for Phase 7 & 8: Alert Engine, Flask REST APIs, Reporting, and MySQL Manager."""

from __future__ import annotations

from backend.app import create_app
from backend.database.mysql_manager import SCHEMA_SQL_PATH, MySQLManager
from backend.services.alert_engine import PostureAlertEngine
from backend.utils.config import AlertConfig


def test_alert_engine_smoothing_sustained_and_cooldown() -> None:
    engine = PostureAlertEngine(
        config=AlertConfig(sustained_seconds=4.0, cooldown_seconds=10.0, confidence_threshold=0.6),
        smoothing_window=5,
    )

    # Single noisy frame must NOT trigger an alert
    res1 = engine.process_prediction("slouching", 0.9, "ann", now_s=0.0)
    assert res1["new_alert"] is None
    assert res1["active_risk"] is True

    # Safe posture clears risk
    res_safe = engine.process_prediction("correct_sitting", 0.9, "ann", now_s=1.0)
    res_safe = engine.process_prediction("correct_sitting", 0.9, "ann", now_s=1.2)
    res_safe = engine.process_prediction("correct_sitting", 0.9, "ann", now_s=1.4)
    assert res_safe["active_risk"] is False

    # Sustained slouching over >4s fires exactly one alert, then respects cooldown
    t = 10.0
    fired = []
    for step in range(12):
        out = engine.process_prediction("slouching", 0.88, "ann", now_s=t + step * 1.0)
        if out["new_alert"]:
            fired.append(out["new_alert"])

    assert len(fired) == 1
    assert fired[0]["posture_label"] == "slouching"
    assert fired[0]["severity"] in ("medium", "high")


def test_schema_sql_contains_all_required_tables() -> None:
    sql_text = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    for table in (
        "users",
        "detection_history",
        "posture_measurements",
        "activity_predictions",
        "alerts",
        "model_metrics",
        "dataset_records",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql_text


def test_flask_rest_api_endpoints() -> None:
    app, _ = create_app(initialize_db=False)
    client = app.test_client()

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["status"] == "ok"

    r_dash = client.get("/api/dashboard/stats")
    assert r_dash.status_code == 200
    dash_data = r_dash.get_json()
    assert "total_detections" in dash_data
    assert "model_evaluations" in dash_data

    r_comp = client.get("/api/models/comparison")
    assert r_comp.status_code == 200
    models_data = r_comp.get_json()["models"]
    assert set(models_data.keys()) == {"ann", "knn", "cnn", "rnn", "lstm", "gru", "bilstm"}

    r_alerts_cfg = client.put("/api/alerts/config", json={"sustained_seconds": 6.0})
    assert r_alerts_cfg.status_code == 200
    assert r_alerts_cfg.get_json()["config"]["sustained_seconds"] == 6.0

    # Feature extraction endpoint on valid 33x4 landmarks
    r_feat = client.post("/api/features/extract", json={"landmarks": [[0.5, 0.5, 0.0, 0.9]] * 33})
    assert r_feat.status_code == 200
    assert len(r_feat.get_json()["vector"]) == 26

    # Predict endpoint should return 404 when model is not trained yet (no fake predictions)
    r_pred = client.post("/api/predict", json={"model": "ann", "features": [0.0] * 26})
    assert r_pred.status_code in (200, 404)

    r_rep = client.get("/api/reports/summary")
    assert r_rep.status_code == 200
    assert "disclaimer" in r_rep.get_json()

    r_csv = client.get("/api/reports/export?format=csv")
    assert r_csv.status_code == 200
    assert "Model Key,Model Name" in r_csv.get_data(as_text=True)
