from services.tutor.engine import TutorAgent


def item():
    return {
        "key": "B",
        "options": {
            "A": {"text": "A", "misconception": "You subtracted instead of adding."},
            "B": {"text": "B"},
        },
        "rationale_md": "Add then simplify.",
    }


def test_tutor_diagnoses_distractor_and_explains_correct_answer():
    agent = TutorAgent()
    wrong = agent.run(item(), "A")
    assert wrong["diagnosis"]["correct"] is False
    assert wrong["diagnosis"]["misconception"].startswith("You subtracted")
    assert wrong["tool_trace"] == ["diagnose_distractor", "generate_explanation"]
    right = agent.run(item(), "B")
    assert right["diagnosis"]["correct"] is True
    assert "Add" in right["diagnosis"]["explanation"]
