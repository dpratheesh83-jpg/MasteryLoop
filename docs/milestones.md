# Milestone completion map

| Milestone | Delivered capability | Verification |
| --- | --- | --- |
| M1 | Canonical identity/item/assessment/mastery schema, DAG validation, IRT, event contracts, ETL and seed | `make m1` |
| M2 | Learner-wise splits, classical baselines, 2PL calibration, held-out evaluation, parameter recovery, gates, promotion/write-back | `make demo-m2 && make verify-m2` |
| M3 | Causal sequence encoding, per-skill BKT, optional SAKT, dual gates, mastery decay/readiness, Redis consumer | `make demo-m3 && make verify-m3` |
| M4 | Distractor diagnosis, misconception-specific explanations, audited rule agent and tutor API | `make m4` |
| M5 | Learner/class aggregations, skill maps, dashboard API | `make m5` |
| M6 | PSI drift report, item calibration/exposure health flags, monitoring API and scripts | `make m6` |

The offline demos use synthetic data and do not claim public-dataset benchmark
performance. Real-data commands use the same code and gates. SAKT training is
optional because PyTorch is an extra; when no challenger predictions are supplied,
the M3 report explicitly says `challenger_available: false` and recommends BKT.
