"""Write a drift report from JSON input or a deterministic demonstration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from masteryloop.monitoring import drift_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="JSON with reference/current metric arrays")
    parser.add_argument("--output", default="reports/m6_drift.json")
    args = parser.parse_args()
    if args.input:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        payload = {
            "reference": {"theta": [0, 1, 2, 3], "accuracy": [0.4, 0.5, 0.6, 0.7]},
            "current": {"theta": [0, 1, 2, 3], "accuracy": [0.4, 0.5, 0.6, 0.7]},
        }
    report = drift_report(payload["reference"], payload["current"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=True), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
