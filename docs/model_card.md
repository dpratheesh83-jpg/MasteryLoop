# Model card: MasteryLoop 2PL and BKT/SAKT

## Intended use

Estimate learner ability from calibrated multiple-choice responses, select next
items adaptively, and maintain per-skill mastery estimates. The system is intended
to support learning decisions, not high-stakes automated decisions about people.

## M2 model

The 2PL model uses discrimination `a`, difficulty `b`, and a normal ability prior.
It is fitted by alternating regularised Newton updates. Evaluation includes
held-out learner AUC/Brier, comparisons with item-mean and two-way baselines, and
parameter recovery on simulated known parameters. Promotion requires every gate
in `configs/gates.yaml`.

## M3 models

BKT uses prior mastery, learning transition, guess, and slip parameters, fitted
per skill with bounded EM. SAKT is an optional causal transformer challenger.
SAKT is promoted only when AUC is at least 0.77 and lift over BKT is at least four
AUC points. Calibration (Brier and ECE) and per-skill AUC are reported alongside
the headline metric.

## Limitations

- Synthetic demos are for software verification, not psychometric validation on
  a real learner population.
- Item parameters can drift; M6 flags drift but does not automatically retire
  items.
- The default tutor is rule-based and relies on curated misconception metadata.
  It does not provide independent clinical or pedagogical judgment.
- In-memory service stores are reference implementations; use PostgreSQL and
  Redis for persistent multi-instance deployment.
- SAKT requires the `kt` extra and sufficient labelled sequences. A failed gate
  is reported honestly rather than hiding the baseline comparison.
