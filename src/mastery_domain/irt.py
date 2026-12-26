"""Pure item response theory (3PL) and ability estimation.

No database, no framework — which is what lets the whole measurement model be
verified against hand-computed values. The module implements the three-parameter
logistic model, Fisher information, and bounded Newton-Raphson maximum-likelihood
ability estimation.

Core concepts:
- theta (θ): latent ability on a logit scale [-4.0, +4.0].
- discrimination (a): how steeply P(correct) changes with ability.
- difficulty (b): the ability level at the inflection point.
- guessing (c): the lower asymptote.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

THETA_MIN = -4.0
THETA_MAX = 4.0


class IRTError(ValueError):
    """Raised when IRT parameters or inputs violate mathematical constraints."""


@dataclass(frozen=True)
class ItemParameters:
    """Psychometric properties of an item: a (discrimination), b (difficulty), c (guessing)."""

    item_id: str
    a: float
    b: float
    c: float = 0.0

    def __post_init__(self) -> None:
        if self.a <= 0:
            raise IRTError(f"{self.item_id}: discrimination must be positive (got {self.a})")
        if not 0.0 <= self.c < 1.0:
            raise IRTError(f"{self.item_id}: guessing must be in [0, 1) (got {self.c})")
        if not -5.0 <= self.b <= 5.0:
            raise IRTError(
                f"{self.item_id}: difficulty out of plausible range [-5, 5] (got {self.b})"
            )


@dataclass(frozen=True)
class Response:
    """A learner's binary response to a calibrated item."""

    item: ItemParameters
    correct: bool


@dataclass(frozen=True)
class AbilityEstimate:
    """Outcome of ability estimation."""

    theta: float
    standard_error: float
    iterations: int
    converged: bool


def probability(theta: float, item: ItemParameters) -> float:
    """3PL probability of a correct response: P(θ) = c + (1-c) / (1 + exp(-a(θ-b)))."""
    z = -item.a * (theta - item.b)
    if z > 700:
        logistic = 0.0
    elif z < -700:
        logistic = 1.0
    else:
        logistic = 1.0 / (1.0 + math.exp(z))
    return item.c + (1.0 - item.c) * logistic


def information(theta: float, item: ItemParameters) -> float:
    """Fisher information for a 3PL item at theta.

    I = a² (P-c)² (1-P) / ((1-c)² P). For c = 0 this is the 2PL form a² P (1-P).
    """
    p = probability(theta, item)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    numerator = (item.a**2) * ((p - item.c) ** 2) * (1.0 - p)
    denominator = ((1.0 - item.c) ** 2) * p
    return numerator / denominator


def test_information(theta: float, items: list[ItemParameters]) -> float:
    """Total Fisher information; additive across items — the basis of adaptive efficiency."""
    return sum(information(theta, i) for i in items)


# pytest must not collect this domain function as a test.
test_information.__test__ = False  # type: ignore[attr-defined]


# Backward-compatible name used by the original Balakumar domain package.
total_information = test_information


def standard_error(theta: float, items: list[ItemParameters]) -> float:
    """SE(θ) = 1 / sqrt(I_total(θ)); infinite when information is zero."""
    total = test_information(theta, items)
    if total <= 0:
        return float("inf")
    return 1.0 / math.sqrt(total)


def log_likelihood(theta: float, responses: list[Response]) -> float:
    total = 0.0
    for r in responses:
        p = min(max(probability(theta, r.item), 1e-12), 1 - 1e-12)
        total += math.log(p) if r.correct else math.log(1 - p)
    return total


def _score_and_info(theta: float, responses: list[Response]) -> tuple[float, float]:
    """First derivative of the log-likelihood (score) and Fisher information at theta."""
    score = 0.0
    info = 0.0
    for r in responses:
        p = min(max(probability(theta, r.item), 1e-12), 1 - 1e-12)
        a, c = r.item.a, r.item.c
        dp = a * (p - c) * (1.0 - p) / (1.0 - c)
        observed = 1.0 if r.correct else 0.0
        score += dp * (observed - p) / (p * (1.0 - p))
        info += information(theta, r.item)
    return score, info


def all_same_response(responses: list[Response]) -> bool:
    """True when every response is identical (all correct or all incorrect)."""
    return len({r.correct for r in responses}) == 1


def estimate_ability(
    responses: list[Response],
    initial_theta: float = 0.0,
    max_iterations: int = 40,
    tolerance: float = 1e-4,
) -> AbilityEstimate:
    """Bounded Newton-Raphson MLE of theta.

    An all-correct or all-incorrect pattern has no finite MLE, so the estimate is
    pinned to the scale boundary. That is a deliberate, tested behaviour.
    """
    if not responses:
        raise IRTError("cannot estimate ability without responses")
    if all_same_response(responses):
        theta = THETA_MAX if responses[0].correct else THETA_MIN
        return AbilityEstimate(
            theta=theta,
            standard_error=standard_error(theta, [r.item for r in responses]),
            iterations=0,
            converged=False,
        )

    theta = min(max(initial_theta, THETA_MIN), THETA_MAX)
    for iteration in range(1, max_iterations + 1):
        score, info = _score_and_info(theta, responses)
        if info <= 1e-9:
            break
        step = score / info
        step = max(-1.0, min(1.0, step))
        new_theta = min(max(theta + step, THETA_MIN), THETA_MAX)
        if abs(new_theta - theta) < tolerance:
            theta = new_theta
            return AbilityEstimate(
                theta=round(theta, 4),
                standard_error=standard_error(theta, [r.item for r in responses]),
                iterations=iteration,
                converged=True,
            )
        theta = new_theta
    return AbilityEstimate(
        theta=round(theta, 4),
        standard_error=standard_error(theta, [r.item for r in responses]),
        iterations=max_iterations,
        converged=False,
    )


def should_stop(
    responses_count: int,
    current_se: float,
    min_items: int = 8,
    max_items: int = 30,
    target_se: float = 0.30,
) -> tuple[bool, str]:
    """Adaptive stopping rule. Minimum length wins over precision, deliberately."""
    if min_items > max_items:
        raise IRTError("min_items cannot exceed max_items")
    if responses_count < min_items:
        return False, ""
    if current_se <= target_se:
        return True, "target_se_reached"
    if responses_count >= max_items:
        return True, "max_items"
    return False, ""
