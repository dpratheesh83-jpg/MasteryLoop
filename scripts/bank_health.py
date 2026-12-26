"""Write an item-bank health report from JSON or the deterministic demo seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from masteryloop.monitoring import bank_health_report
from scripts.seed import demo_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="JSON list of item rows")
    parser.add_argument("--output", default="reports/m6_bank_health.json")
    args = parser.parse_args()
    items = (
        json.loads(Path(args.input).read_text(encoding="utf-8"))
        if args.input
        else demo_seed()["items"]
    )
    report = bank_health_report(items)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
