"""M6 acceptance checks for drift and bank health."""

from masteryloop.monitoring import bank_health_report, drift_report, population_stability_index


def main() -> None:
    assert population_stability_index([1, 2, 3], [1, 2, 3]) == 0
    report = drift_report({"theta": [0, 1, 2]}, {"theta": [0, 1, 2]})
    assert report["status"] == "stable"
    health = bank_health_report(
        [{"item_code": "I1", "state": "active", "a": 0.2, "b": 0, "exposure_count": 0}]
    )
    assert "low_discrimination" in health["items"][0]["flags"]
    assert "never_administered" in health["items"][0]["flags"]
    print("M6 OK: drift and item-bank health checks verified")


if __name__ == "__main__":
    main()
