from services.dashboard.metrics import class_summary, learner_summary, skill_heatmap


def test_dashboard_aggregations():
    rows = [
        {"skill_id": "a", "estimate": 0.9, "confidence": 0.8},
        {"skill_id": "b", "estimate": 0.4, "confidence": 0.7},
    ]
    summary = learner_summary(rows)
    assert summary["mastered_skills"] == 1
    assert summary["weakest_skills"][0]["skill_id"] == "b"
    assert class_summary({"u": rows})["average_mastery"] == summary["average_mastery"]
    assert skill_heatmap(rows)[0]["skill_id"] == "a"
