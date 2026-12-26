"""Classical-test-theory baselines used by the M2 predictive gate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import sigmoid


def logit(p, eps: float = 0.02):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


class ItemMean:
    def fit(self, train: pd.DataFrame):
        self.mean = train.groupby("problem_id")["correct"].mean()
        self.fallback = float(train["correct"].mean())
        return self

    def predict(self, second: pd.DataFrame, first: pd.DataFrame | None = None) -> np.ndarray:
        return self.mean.reindex(second["problem_id"]).fillna(self.fallback).to_numpy(dtype=float)


class TwoWay(ItemMean):
    """Item easiness plus a learner skill estimated from first-half accuracy."""

    def predict(self, second: pd.DataFrame, first: pd.DataFrame) -> np.ndarray:
        easiness = logit(super().predict(second, first))
        first_means = first.groupby("user_id")["correct"].mean()
        skill = pd.Series(logit(first_means.to_numpy()), index=first_means.index)
        global_e = float(logit(np.array([self.fallback]))[0])
        learner_skill = skill.reindex(second["user_id"]).fillna(0.0).to_numpy(dtype=float)
        return np.asarray(sigmoid(easiness - global_e + learner_skill), dtype=float)
