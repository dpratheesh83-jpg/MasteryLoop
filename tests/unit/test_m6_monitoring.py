from masteryloop.monitoring import bank_health_report, drift_report, population_stability_index


def test_psi_and_drift_status():
    assert population_stability_index([1, 2, 3], [1, 2, 3]) == 0
    stable = drift_report({"x": [1, 2, 3]}, {"x": [1, 2, 3]})
    assert stable["status"] == "stable"
    drifted = drift_report({"x": [0] * 100}, {"x": [100] * 100})
    assert drifted["status"] == "drift"


def test_bank_health_flags_actionable_problems():
    report = bank_health_report(
        [
            {"item_code": "I1", "state": "active", "a": 0.2, "b": 0, "exposure_count": 0},
            {"item_code": "I2", "state": "draft"},
        ]
    )
    flags = report["items"][0]["flags"]
    assert "low_discrimination" in flags
    assert "never_administered" in flags
    assert "uncalibrated" in report["items"][1]["flags"]
