# MasteryLoop

MasteryLoop is a consolidated adaptive-assessment and learning-intelligence
platform. This repository combines the four team implementations into one
`src/` monorepo: a canonical PostgreSQL schema, pure IRT/adaptive-selection
logic, validated 2PL training, BKT/SAKT knowledge tracing, tutoring, dashboards,
and drift/item-bank monitoring.

## What is included

| Area | Implementation |
| --- | --- |
| M1 platform | 21-table canonical SQLAlchemy schema, Alembic migration, rolling monthly/default partitions with append-only triggers, DAG validation, Redis event contracts, RBAC/class/enrollment seed and EdNet/ASSISTments ETL |
| M2 measurement | First-attempt extraction, learner-wise splits, classical baselines, transparent 2PL Newton calibration, held-out AUC/Brier, parameter recovery, promotion gates and item write-back |
| M3 knowledge tracing | Leak-safe sequence encoding, per-skill BKT with bounded EM, optional causal SAKT, dual AUC/lift gates, calibration/per-skill metrics, mastery decay/readiness and Redis consumer |
| M4 tutoring | Distractor diagnosis, curated misconception feedback, explanation generation, rule-based agent and FastAPI endpoints |
| M5 dashboards | Learner/class summaries, weakest skills, mastery maps and dashboard endpoints |
| M6 operations | Population Stability Index drift reports, item calibration/exposure health flags, monitoring endpoints and batch scripts |

The original repositories contain different subsets of these capabilities. This
repository keeps the strongest implementation of each and adds the missing M4–M6
services rather than leaving them as stubs.

## Quick start (no Docker required)

Python 3.11+ is required. Create a virtual environment and install the project:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
```

Run the deterministic checks and demos:

```bash
make test                 # unit tests
make m1                   # schema, DAG, IRT and event checks
make demo-m2              # real synthetic M2 training + all promotion gates
make verify-m2
make demo-m3              # BKT fitting + explicit KT gate report
make verify-m3
make seed-demo            # inspect deterministic RBAC/curriculum seed data
make m4 m5 m6             # tutoring, dashboard and monitoring checks
```

`make demo` runs both M2 and M3 offline demonstrations. Generated data and
reports are written to `data/processed`, `artifacts`, and `reports`; these paths
are ignored by Git. The demos use synthetic data and are software checks, not
claims of performance on a real learner population.

To run the tests directly:

```bash
PYTHONPATH=src pytest -q tests
```

The PostgreSQL integration test is opt-in:

```bash
TEST_DATABASE_URL='postgresql+psycopg://user:pass@localhost:5432/masteryloop' \
  PYTHONPATH=src pytest -q tests/integration
```

## Docker / local infrastructure

```bash
cp .env.example .env       # review and change development secrets
make up                    # Postgres, Redis, Qdrant, MinIO, MLflow + APIs
make migrate               # apply schema, monthly partitions and triggers
make seed                  # idempotent RBAC/curriculum/demo records
make etl                   # optional raw-data normalization + learner splits
make ps
```

The Compose file binds services to `0.0.0.0` inside containers. The HTTP APIs
are available on ports 8000 (learner), 8010 (item selector), 8020 (ability),
8025 (item bank), 8030 (mastery), 8040 (tutor), and 8050 (dashboard). The
in-memory reference stores are useful for local API demos;
persistent multi-instance deployments should use PostgreSQL and Redis.

## API examples

Start one service without Docker:

```bash
PYTHONPATH=src uvicorn services.learner_api.main:app --host 0.0.0.0 --port 8000
```

Then create and advance an adaptive session:

```bash
curl -X POST http://localhost:8000/sessions \
  -H 'content-type: application/json' \
  -d '{"learner_id":"demo-learner","min_items":3,"max_items":5}'

curl http://localhost:8000/sessions/SESSION_ID/next
curl -X POST http://localhost:8000/sessions/SESSION_ID/responses \
  -H 'content-type: application/json' \
  -d '{"item_id":"demo-07","correct":true}'
```

Other entry points:

- `services.ability_estimator.main:app` — `POST /estimate`
- `services.item_selector.main:app` — `POST /select`
- `services.item_bank.main:app` — item CRUD
- `services.kt.main:app` — mastery updates, interactions and readiness maps
- `services.tutor.main:app` — `POST /tutor/diagnose`, `/tutor/explain`
- `services.dashboard.main:app` — learner/class summaries and M6 monitors

OpenAPI documentation is served at `/docs` on each FastAPI service.

## Real-data pipelines

Place source data under `data/raw` and use the Make targets documented by
`make help`. M2 expects `user_id`, `problem_id`, `correct`, and optional
`order_id` columns. M3 expects `learner_id`, `item_id`, `skill_id`, `correct`,
and optional `order_id`. See [docs/data.md](docs/data.md) for normalization and
privacy notes.

The default M3 serving model is BKT. SAKT requires the optional PyTorch extra:

```bash
pip install -e '.[kt]'
make train-sakt
# Supply held-out SAKT predictions to evaluate the challenger gates:
make eval-kt SAKT_PREDICTIONS=data/processed/sakt_predictions.parquet
```

If no challenger is evaluated, `reports/m3_kt.json` explicitly records
`challenger_available: false` and recommends BKT. A failed SAKT gate is a valid
model-selection result, not a reason to hide the baseline comparison.

## Configuration and gates

- `configs/train.yaml`: split, calibration and recovery settings.
- `configs/gates.yaml`: M2 promotion thresholds.
- `configs/kt.yaml`: M3 AUC/lift, mastery and decay settings.
- `config/assessment_rules.yml`: adaptive stopping, exposure and content mix.
- `config/skill_graph.yml`: prerequisite graph example.
- `.env.example`: database, Redis, object storage, MLflow and tutor settings.

M2 promotion requires model AUC ≥ 0.70, gain over item-mean ≥ 0.03, no loss to
the two-way baseline, recovery correlation ≥ 0.80, and recovery RMSE ≤ 0.35.
M3 challenger gates require SAKT AUC ≥ 0.77 and at least +4 AUC points over BKT.

## Compatibility imports

The original team layouts remain usable through thin adapters: `libs.mastery_domain`
re-exports the canonical IRT/selection code (including the legacy item constructor),
and `kt_svc` re-exports the mastery/updater APIs. There is only one implementation
of each algorithm; these packages do not maintain divergent copies.

## Project layout

```text
src/
  mastery_domain/       pure IRT, selection, domain models
  masteryloop_common/   config, schema, DAG, events, migrations
  masteryloop/          adaptive engine, M2 pipelines, M6 monitoring
  masteryloop_ml/       M3 data, BKT, SAKT, mastery
  services/             FastAPI services
scripts/                seed, demos, verification and monitoring
configs/ config/        YAML configuration
docs/                   architecture, data, model card and ADRs
tests/                  unit and opt-in integration tests
```

See [docs/architecture.md](docs/architecture.md),
[docs/milestones.md](docs/milestones.md), and [docs/model_card.md](docs/model_card.md)
for design decisions and limitations.

## License

MIT
