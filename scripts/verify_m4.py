"""M4 acceptance checks for distractor-aware tutoring."""

from services.tutor.engine import TutorAgent


def main() -> None:
    item = {
        "key": "B",
        "options": {
            "A": {"text": "A", "misconception": "You subtracted instead of adding."},
            "B": {"text": "B"},
        },
        "rationale_md": "Add the two terms, then simplify.",
    }
    agent = TutorAgent()
    wrong = agent.run(item, "A")
    right = agent.run(item, "B")
    assert wrong["diagnosis"]["correct"] is False
    assert "subtracted" in wrong["diagnosis"]["misconception"]
    assert right["diagnosis"]["correct"] is True
    assert wrong["tool_trace"] == ["diagnose_distractor", "generate_explanation"]
    print("M4 OK: distractor diagnosis and explanation verified")


if __name__ == "__main__":
    main()
