"""M2 acceptance check for a generated evaluation/promotion report."""

from __future__ import annotations

import json
from pathlib import Path

from masteryloop.promote import check_gates


def main() -> None:
    path = Path("reports/m2_report.json")
    if not path.exists():
        raise SystemExit("M2 report missing; run 'make demo-m2' or the M2 pipeline first")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert {"model", "baseline", "recovery", "derived"} <= set(report)
    verdict = check_gates(report)
    Path("reports/m2_verification.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(path),
                "gates_pass": verdict["passes"],
                "recommendation": "promote" if verdict["passes"] else "retain incumbent",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
