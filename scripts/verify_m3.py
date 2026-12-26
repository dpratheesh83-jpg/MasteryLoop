"""M3 acceptance check: KT report contains calibration and independent gates."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    path = Path("reports/m3_kt.json")
    if not path.exists():
        raise SystemExit("M3 report missing; run 'make demo-m3' first")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert {
        "bkt_auc",
        "sakt_auc",
        "lift_points",
        "bkt_calibration",
        "sakt_calibration",
        "gates",
        "recommendation",
    } <= set(report)
    assert len(report["gates"]) == 2
    # A failed challenger gate is a valid model decision: ship the simpler BKT.
    Path("reports/m3_verification.json").write_text(
        json.dumps({"valid": True, "recommendation": report["recommendation"]}, indent=2),
        encoding="utf-8",
    )
    print(f"M3 OK: {report['recommendation']}")


if __name__ == "__main__":
    main()
