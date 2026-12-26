"""Optional Optuna hyper-parameter search for the 2PL calibrator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import PROCESSED, REPORTS, load_cfg
from .train import fit_2pl, protocol_auc


def search(dataset: pd.DataFrame, trials: int = 30, seed: int = 20260911) -> dict:
    train = dataset[dataset.split == "train"]
    validation = dataset[dataset.split == "val"]
    if train.empty or validation.empty:
        raise ValueError("HPO requires non-empty train and val splits")
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("HPO requires the 'train' extra (Optuna)") from exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        l2 = trial.suggest_float("l2", 0.001, 2.0, log=True)
        outer_iters = trial.suggest_int("outer_iters", 3, 15)
        items, _ = fit_2pl(train, l2=l2, outer_iters=outer_iters)
        value = protocol_auc(items, validation)
        return value if pd.notna(value) else 0.0

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return {
        "best_value": study.best_value,
        "best_params": study.best_params,
        "trials": len(study.trials),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(PROCESSED / "dataset.parquet"))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--output", default=str(REPORTS / "m2_hpo.json"))
    args = parser.parse_args()
    cfg = load_cfg()
    result = search(pd.read_parquet(args.input), args.trials, cfg.get("seed", 20260911))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
