"""Knowledge-tracing metrics and the two independent SAKT promotion gates."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

MIN_AUC = 0.77
MIN_LIFT_POINTS = 0.04


def auc(labels, predictions) -> float:
    y = np.asarray(labels, dtype=int)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(predictions, dtype=float)))


def calibration(labels, predictions, bins: int = 10) -> dict:
    y = np.asarray(labels, dtype=int)
    p = np.clip(np.asarray(predictions, dtype=float), 1e-6, 1 - 1e-6)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if mask.any():
            rows.append(
                {
                    "bin": f"[{lo:.1f},{hi:.1f})",
                    "n": int(mask.sum()),
                    "predicted": float(p[mask].mean()),
                    "observed": float(y[mask].mean()),
                }
            )
    n = sum(row["n"] for row in rows) or 1
    return {
        "brier": float(brier_score_loss(y, p)) if len(y) else float("nan"),
        "ece": float(sum(row["n"] * abs(row["predicted"] - row["observed"]) for row in rows) / n),
        "bins": rows,
    }


def per_skill_auc(labels, predictions, skills, min_n: int = 50) -> dict:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(predictions, dtype=float)
    skill_array = np.asarray([str(value) for value in skills])
    output = {}
    for skill in sorted(set(skill_array.tolist())):
        mask = skill_array == skill
        output[skill] = {
            "n": int(mask.sum()),
            "auc": auc(y[mask], p[mask]) if mask.sum() >= min_n else None,
        }
    scored = [
        row["auc"] for row in output.values() if row["auc"] is not None and np.isfinite(row["auc"])
    ]
    return {
        "per_skill": output,
        "worst_skill_auc": float(min(scored)) if scored else None,
        "skills_scored": len(scored),
    }


def compare(
    labels,
    bkt_predictions,
    sakt_predictions,
    skills=None,
    min_auc: float = MIN_AUC,
    min_lift: float = MIN_LIFT_POINTS,
) -> dict:
    bkt = auc(labels, bkt_predictions)
    sakt = auc(labels, sakt_predictions)
    lift = sakt - bkt
    gates = [
        {
            "gate": f"SAKT AUC >= {min_auc}",
            "pass": bool(np.isfinite(sakt) and sakt >= min_auc),
            "detail": f"{sakt:.4f}",
        },
        {
            "gate": f"SAKT beats BKT by >= {min_lift * 100:.0f} points",
            "pass": bool(np.isfinite(lift) and lift >= min_lift),
            "detail": f"{bkt:.4f} -> {sakt:.4f} ({lift * 100:+.1f} pts)",
        },
    ]
    output = {
        "bkt_auc": bkt,
        "sakt_auc": sakt,
        "lift_points": float(lift * 100),
        "sakt_calibration": calibration(labels, sakt_predictions),
        "bkt_calibration": calibration(labels, bkt_predictions),
        "gates": gates,
        "passes": all(gate["pass"] for gate in gates),
    }
    if skills is not None:
        output["sakt_per_skill"] = per_skill_auc(labels, sakt_predictions, skills)
    output["recommendation"] = (
        "ship SAKT"
        if output["passes"]
        else "ship BKT: the transformer does not earn its serving cost"
    )
    return output
