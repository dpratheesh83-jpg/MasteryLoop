"""M5 acceptance checks for dashboard aggregations."""

from services.dashboard.metrics import class_summary, learner_summary


def main() -> None:
    rows = [
        {"skill_id": "a", "estimate": 0.9, "confidence": 0.8},
        {"skill_id": "b", "estimate": 0.4, "confidence": 0.7},
    ]
    summary = learner_summary(rows)
    assert summary["skills_measured"] == 2
    assert summary["mastered_skills"] == 1
    assert summary["weakest_skills"][0]["skill_id"] == "b"
    class_report = class_summary({"learner-1": rows})
    assert class_report["learners"] == 1
    print("M5 OK: learner and class dashboard aggregations verified")


if __name__ == "__main__":
    main()
