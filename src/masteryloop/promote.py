"""Champion promotion with explicit, machine-readable M2 gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from . import tracking
from .config import ARTIFACTS, REPORTS, ROOT

DEFAULT_GATES = {
    "auc_min": 0.70,
    "gain_vs_item_mean_min": 0.03,
    "gain_vs_two_way_min": 0.0,
    "recovery_corr_a_min": 0.80,
    "recovery_rmse_b_max": 0.35,
}


def load_gates(path: str | Path | None = None) -> dict:
    candidate = Path(path) if path else ROOT / "configs" / "gates.yaml"
    gates = dict(DEFAULT_GATES)
    if candidate.exists():
        with candidate.open(encoding="utf-8") as handle:
            supplied = yaml.safe_load(handle) or {}
        # Accept both a flat mapping and the team's nested m2 section.
        supplied = supplied.get("m2", supplied)
        gates.update(supplied)
    return gates


def check_gates(report: dict, gates: dict | None = None) -> dict:
    gates = gates or load_gates()
    model = report.get("model", {})
    derived = report.get("derived", {})
    recovered = report.get("recovery", {})
    checks = [
        ("model_auc", model.get("auc", float("nan")) >= gates["auc_min"], model.get("auc")),
        (
            "auc_gain_vs_item_mean",
            derived.get("auc_gain_vs_item_mean", float("nan")) >= gates["gain_vs_item_mean_min"],
            derived.get("auc_gain_vs_item_mean"),
        ),
        (
            "auc_gain_vs_two_way",
            derived.get("auc_gain_vs_two_way", float("nan")) >= gates["gain_vs_two_way_min"],
            derived.get("auc_gain_vs_two_way"),
        ),
        (
            "recovery_corr_a",
            recovered.get("corr_a", float("nan")) >= gates["recovery_corr_a_min"],
            recovered.get("corr_a"),
        ),
        (
            "recovery_rmse_b",
            recovered.get("rmse_b", float("inf")) <= gates["recovery_rmse_b_max"],
            recovered.get("rmse_b"),
        ),
    ]
    return {
        "gates": [
            {"name": name, "pass": bool(passed), "value": value} for name, passed, value in checks
        ],
        "passes": all(passed for _, passed, _ in checks),
    }


def promote(report_path: str | Path | None = None, model_path: str | Path | None = None) -> dict:
    report_path = Path(report_path or REPORTS / "m2_report.json")
    model_path = Path(model_path or ARTIFACTS / "model.joblib")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    verdict = check_gates(report)
    verdict["promoted"] = bool(verdict["passes"] and model_path.exists())
    verdict["model_path"] = str(model_path) if verdict["promoted"] else None
    if verdict["promoted"]:
        champion = ARTIFACTS / "champion.joblib"
        champion.write_bytes(model_path.read_bytes())
        (ARTIFACTS / "champion.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    tracking.write_report(verdict, "m2_promotion.json")
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default=str(REPORTS / "m2_report.json"))
    parser.add_argument("--model", default=str(ARTIFACTS / "model.joblib"))
    args = parser.parse_args()
    print(json.dumps(promote(args.report, args.model), indent=2))


if __name__ == "__main__":
    main()
