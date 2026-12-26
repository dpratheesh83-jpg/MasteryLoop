# MasteryLoop architecture

MasteryLoop is a single consolidated codebase assembled from the four team
repositories. The canonical layout is a `src/` monorepo rather than four
independent deployable applications.

## Packages

- `masteryloop_common`: environment settings, SQLAlchemy models, engine/session
  factories, curriculum DAG validation, Alembic migration support, and Redis
  interaction event contracts.
- `mastery_domain`: pure IRT, item selection, and domain dataclasses. It has no
  database or web-framework dependency.
- `masteryloop`: M2 first-attempt extraction, learner-wise splitting, classical
  baselines, 2PL calibration, held-out evaluation, recovery, promotion, and
  write-back. Also contains the adaptive session engine and M6 monitors.
- `masteryloop_ml`: M3 interaction/sequence preparation, leak-safe encoding,
  per-skill BKT, optional SAKT, evaluation, and mastery/readiness logic.
- `services`: FastAPI entry points for learners, item selection, ability
  estimation, item banking, mastery, tutoring, and dashboards.
- `scripts`: deterministic seed, offline demos, acceptance checks, ETL download,
  drift, and bank-health commands.

## Data flow

1. An item response is captured as an append-only `interactions` row and an
   `InteractionEvent` on the Redis stream.
2. The adaptive session estimates theta/SE from calibrated items and selects the
   next item with exposure and content constraints.
3. The KT consumer updates per-skill mastery. BKT is the default serving model;
   SAKT must pass both AUC and lift gates before it can replace BKT.
4. Mastery/readiness projections feed learner and class dashboards. M6 monitors
   distribution drift and item-bank health.
5. M2 trains only on training learners. Validation/test learners are disjoint;
   held-out prediction uses first-half responses to estimate ability and predicts
   second-half responses.

## Deployment modes

The HTTP services include an in-memory reference store for local demos. PostgreSQL
is the canonical persistent store for production deployments; Redis Streams is
the asynchronous event transport. Alembic creates the canonical schema, rolling
monthly interaction partitions plus a default partition, and append-only triggers
on the parent and partitions. Docker Compose supplies Postgres,
Redis, Qdrant, MinIO, MLflow, and the HTTP services.

## Important boundaries

- No learner appears in more than one M2 data split.
- Sequence encoding never includes the response being predicted.
- Mastery requires both an estimate and enough evidence confidence.
- A skill with unmastered prerequisites is `locked`, not merely weak.
- A failed SAKT gate is a valid outcome: serve BKT and record the reason.
