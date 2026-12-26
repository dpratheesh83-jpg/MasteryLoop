"""Bayesian Knowledge Tracing with bounded, EM-fitted parameters.

The serving update is deliberately simple and auditable. EM uses forward-
backward expected counts rather than treating a posterior as a hard observation.
Guess and slip are constrained to 0.30 to avoid degenerate identifiability.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

DEFAULTS = {"p_init": 0.25, "p_transit": 0.10, "p_guess": 0.20, "p_slip": 0.10}
MAX_GUESS = 0.30
MAX_SLIP = 0.30


@dataclass(frozen=True)
class BktParams:
    p_init: float = DEFAULTS["p_init"]
    p_transit: float = DEFAULTS["p_transit"]
    p_guess: float = DEFAULTS["p_guess"]
    p_slip: float = DEFAULTS["p_slip"]

    def clamp(self) -> BktParams:
        return BktParams(
            p_init=float(np.clip(self.p_init, 0.01, 0.99)),
            p_transit=float(np.clip(self.p_transit, 0.001, 0.99)),
            p_guess=float(np.clip(self.p_guess, 0.01, MAX_GUESS)),
            p_slip=float(np.clip(self.p_slip, 0.01, MAX_SLIP)),
        )


def predict(mastery: float, p: BktParams) -> float:
    """P(correct) before observing the next response."""
    mastery = float(np.clip(mastery, 0, 1))
    return mastery * (1 - p.p_slip) + (1 - mastery) * p.p_guess


def posterior(mastery: float, correct: bool, p: BktParams) -> float:
    """Posterior P(mastered) after an observation, before learning transition."""
    mastery = float(np.clip(mastery, 0, 1))
    if correct:
        numerator = mastery * (1 - p.p_slip)
        denominator = numerator + (1 - mastery) * p.p_guess
    else:
        numerator = mastery * p.p_slip
        denominator = numerator + (1 - mastery) * (1 - p.p_guess)
    return float(numerator / denominator) if denominator > 1e-12 else mastery


def update(mastery: float, correct: bool, p: BktParams) -> float:
    """Observe first, then apply the learning transition."""
    post = posterior(mastery, correct, p)
    return float(post + (1 - post) * p.p_transit)


def sequence_predictions(responses: Iterable[bool], p: BktParams):
    """One pre-observation prediction per response plus final mastery."""
    mastery = p.p_init
    predictions = []
    for correct in responses:
        predictions.append(predict(mastery, p))
        mastery = update(mastery, bool(correct), p)
    return np.asarray(predictions, dtype=float), float(mastery)


def _em_counts(sequence: list[bool], p: BktParams) -> dict:
    """Forward-backward expected counts for one observed sequence."""
    n = len(sequence)
    if n == 0:
        return {}
    transition = np.array([[1 - p.p_transit, p.p_transit], [0.0, 1.0]])
    emission = np.empty((n, 2), dtype=float)
    for t, correct in enumerate(sequence):
        if correct:
            emission[t] = [p.p_guess, 1 - p.p_slip]
        else:
            emission[t] = [1 - p.p_guess, p.p_slip]
    alpha = np.zeros((n, 2), dtype=float)
    alpha[0] = [1 - p.p_init, p.p_init]
    for t in range(n - 1):
        weighted = alpha[t] * emission[t]
        alpha[t + 1] = weighted @ transition
    beta = np.ones((n, 2), dtype=float)
    for t in range(n - 2, -1, -1):
        beta[t] = transition @ (emission[t + 1] * beta[t + 1])
    gamma = alpha * emission * beta
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-12)
    initial = float(gamma[0, 1])
    transit_num = transit_den = 0.0
    for t in range(n - 1):
        xi = (
            alpha[t, :, None]
            * emission[t, :, None]
            * transition
            * (emission[t + 1] * beta[t + 1])[None, :]
        )
        total = xi.sum()
        if total > 1e-12:
            xi /= total
            transit_num += float(xi[0, 1])
            transit_den += float(xi[0].sum())
    guess_num = guess_den = slip_num = slip_den = 0.0
    for t, correct in enumerate(sequence):
        guess_den += float(gamma[t, 0])
        slip_den += float(gamma[t, 1])
        if correct:
            guess_num += float(gamma[t, 0])
        else:
            slip_num += float(gamma[t, 1])
    return {
        "initial": initial,
        "transit_num": transit_num,
        "transit_den": transit_den,
        "guess_num": guess_num,
        "guess_den": guess_den,
        "slip_num": slip_num,
        "slip_den": slip_den,
    }


def fit(
    sequences: Iterable[Iterable[bool]], iterations: int = 30, init: BktParams | None = None
) -> BktParams:
    p = (init or BktParams()).clamp()
    sequences = [list(map(bool, sequence)) for sequence in sequences]
    sequences = [sequence for sequence in sequences if sequence]
    if not sequences:
        return p
    for _ in range(iterations):
        totals = {
            key: 0.0
            for key in (
                "initial",
                "transit_num",
                "transit_den",
                "guess_num",
                "guess_den",
                "slip_num",
                "slip_den",
            )
        }
        for sequence in sequences:
            counts = _em_counts(sequence, p)
            for key in totals:
                totals[key] += counts.get(key, 0.0)
        p = BktParams(
            p_init=totals["initial"] / len(sequences),
            p_transit=(
                totals["transit_num"] / totals["transit_den"]
                if totals["transit_den"] > 1e-12
                else p.p_transit
            ),
            p_guess=(
                totals["guess_num"] / totals["guess_den"]
                if totals["guess_den"] > 1e-12
                else p.p_guess
            ),
            p_slip=(
                totals["slip_num"] / totals["slip_den"] if totals["slip_den"] > 1e-12 else p.p_slip
            ),
        ).clamp()
    return p


def fit_per_skill(interactions: Iterable[dict], iterations: int = 30) -> dict[str, BktParams]:
    """Fit an independent parameter set for each skill."""
    grouped: dict[str, dict[str, list]] = {}
    for row in interactions:
        skill = str(row["skill_id"])
        learner = str(row["learner_id"])
        grouped.setdefault(skill, {}).setdefault(learner, []).append(row)
    result = {}
    for skill, learners in grouped.items():
        sequences = []
        for rows in learners.values():
            rows = sorted(
                rows,
                key=lambda row: row.get("order_id", row.get("ts", row.get("shown_at", 0))),
            )
            sequences.append([bool(row["correct"]) for row in rows])
        result[skill] = fit(sequences, iterations)
    return result
