"""Distractor diagnosis and explanation generation.

The default tutor is deterministic and safe for offline use. It uses the item's
own misconception metadata and rationale; an optional LLM provider is isolated
behind the same interface and is never called implicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Diagnosis:
    correct: bool
    selected_option: str | None
    correct_option: str | None
    misconception: str | None
    explanation: str
    confidence: float


def _get(item: Any, key: str, default=None):
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


class RuleBasedTutor:
    """A transparent tutor that never invents item-specific feedback."""

    def diagnose(self, item: Any, response: str | None, key: str | None = None) -> Diagnosis:
        selected = str(response).upper() if response else None
        correct_option = str(key or _get(item, "key", "") or "").upper() or None
        options = _get(item, "options", {}) or {}
        is_correct = bool(selected and correct_option and selected == correct_option)
        option = options.get(selected) if selected else None
        misconception = option.get("misconception") if isinstance(option, dict) else None
        rationale = _get(item, "rationale_md", "") or _get(item, "rationale", "")
        if is_correct:
            explanation = rationale or "Correct. Review the reasoning behind the selected answer."
            confidence = 0.95
        elif selected is None:
            explanation = "No answer was recorded. Try again and explain your reasoning."
            confidence = 0.4
        else:
            explanation = misconception or (
                f"The selected option ({selected}) is not the key. "
                + (f"Correct answer: {correct_option}. " if correct_option else "")
                + (rationale or "Review the skill prerequisites and try a similar item.")
            )
            confidence = 0.75 if misconception else 0.55
        return Diagnosis(
            correct=is_correct,
            selected_option=selected,
            correct_option=correct_option,
            misconception=misconception,
            explanation=explanation,
            confidence=confidence,
        )

    def explain(self, item: Any, response: str | None, key: str | None = None) -> dict:
        diagnosis = self.diagnose(item, response, key)
        return {
            **diagnosis.__dict__,
            "selected_option_text": (
                (item.get("options", {}).get(response, {}) or {}).get("text")
                if isinstance(item, dict)
                and response
                and isinstance(item.get("options", {}).get(response), dict)
                else None
            ),
            "rationale": _get(item, "rationale_md", "") or _get(item, "rationale", ""),
        }


class TutorAgent:
    """Two-tool agent: diagnose first, then generate the learner explanation."""

    def __init__(self, provider: str = "rule") -> None:
        if provider != "rule":
            # Provider integrations can implement the same diagnose/explain
            # interface without changing the API or bypassing item metadata.
            raise ValueError("only the audited rule provider is enabled in this build")
        self.tutor = RuleBasedTutor()

    def run(self, item: Any, response: str | None, key: str | None = None) -> dict:
        diagnosis = self.tutor.diagnose(item, response, key)
        explanation = self.tutor.explain(item, response, key)
        return {
            "diagnosis": diagnosis.__dict__,
            "explanation": explanation,
            "tool_trace": ["diagnose_distractor", "generate_explanation"],
            "provider": "rule",
        }
