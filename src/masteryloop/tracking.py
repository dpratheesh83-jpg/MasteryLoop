"""Small local/MLflow tracking adapter; MLflow is optional at runtime."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import ARTIFACTS, REPORTS


def write_report(report: dict[str, Any], name: str = "m2_report.json") -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(report, indent=2, allow_nan=True), encoding="utf-8")
    return path


def save_model(items, param_version: int = 1) -> Path:
    import joblib

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / "model.joblib"
    joblib.dump({"items": items, "param_version": param_version}, path)
    return path


def load_run_id() -> str | None:
    path = ARTIFACTS / "run_id.txt"
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def log_to_mlflow(cfg: dict, items, metrics: dict) -> str | None:
    """Best-effort tracking; local artifacts remain available without MLflow."""
    try:
        import mlflow
    except ImportError:
        return None
    try:
        mlflow.set_tracking_uri(cfg.get("mlflow_tracking_uri", "http://localhost:5000"))
        with mlflow.start_run() as run:
            mlflow.log_params({f"model.{k}": v for k, v in cfg.get("model", {}).items()})
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            mlflow.log_dict(items.to_dict("list"), "item_parameters.json")
        (ARTIFACTS / "run_id.txt").write_text(run.info.run_id, encoding="utf-8")
        return run.info.run_id
    except Exception as exc:  # tracking must never invalidate a trained model
        print(f"MLflow tracking unavailable: {exc}")
        return None
