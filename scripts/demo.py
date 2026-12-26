"""Run deterministic offline demonstrations for all milestones."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("milestone", choices=["m2", "m3", "all"], nargs="?", default="all")
    args = parser.parse_args()
    if args.milestone in {"m2", "all"}:
        from masteryloop.demo import main as demo_m2

        demo_m2([])
    if args.milestone in {"m3", "all"}:
        rng = np.random.default_rng(20260911)
        rows = []
        for learner in range(40):
            for step in range(12):
                skill = f"skill-{step % 3}"
                correct = int(rng.random() < (0.75 if step > 5 else 0.45))
                rows.append(
                    {
                        "learner_id": f"learner-{learner}",
                        "item_id": f"item-{step % 8}",
                        "skill_id": skill,
                        "correct": correct,
                        "order_id": step,
                    }
                )
        from masteryloop_ml.data.prepare import prepare_dataset
        from masteryloop_ml.kt.run_evaluate import main as eval_kt
        from masteryloop_ml.kt.run_fit_bkt import main as fit_bkt

        frame = pd.DataFrame(rows)
        prepare_dataset(frame)
        fit_bkt([])
        eval_kt([])
    print("offline demonstrations complete")


if __name__ == "__main__":
    main()
