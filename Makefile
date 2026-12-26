.PHONY: help up down ps logs reset migrate db-init seed seed-demo seed-db data etl test test-all lint clean \
        verify m1 demo demo-m2 demo-m3 extract baseline train hpo evaluate promote writeback \
        m2 verify-m2 prepare-kt fit-bkt train-sakt eval-kt kt-service kt-consumer \
        m3 verify-m3 tutor m4 test-m4 verify-m4 dashboard m5 test-m5 verify-m5 \
        drift bank-health m6 verify-m6

.DEFAULT_GOAL := help

COMPOSE ?= docker compose -p masteryloop
PY ?= PYTHONPATH=src python
POSTGRES_USER ?= mastery
POSTGRES_DB ?= masteryloop
KT_INPUT ?= data/raw/kt_interactions.csv

ifneq (,$(wildcard ./.env))
    include .env
    export
endif

help: ## show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- infrastructure
up: ## start infrastructure and HTTP services
	$(COMPOSE) up -d --build
	@echo "stack up — run 'make ps' to check health"

down: ## stop containers, keep volumes
	$(COMPOSE) down

reset: ## stop and wipe all volumes
	$(COMPOSE) down -v

ps: ## container health
	$(COMPOSE) ps

logs: ## tail all logs
	$(COMPOSE) logs -f --tail=100

migrate: ## apply Alembic migrations to head
	$(PY) -m masteryloop_common.db.migrate upgrade head

db-init: migrate ## compatibility alias for applying the canonical schema

seed: ## idempotently load demo/reference data into PostgreSQL
	$(PY) -m scripts.seed --database

seed-demo: ## print deterministic offline seed data
	$(PY) -m scripts.seed

seed-db: seed ## compatibility alias for persistent seeding

data: ## download explicitly supplied dataset URLs (see docs/data.md)
	$(PY) -m scripts.download_datasets

etl: ## normalize raw interactions and create learner-wise splits
	$(PY) -m masteryloop.etl data/raw --output data/processed/ednet_normalised.parquet
	$(PY) -m masteryloop.split --input data/processed/ednet_normalised.parquet --output data/processed/dataset.parquet

test: ## run unit tests
	$(PY) -m pytest -q tests/unit

test-all: ## run unit and opt-in integration tests
	$(PY) -m pytest -q tests

lint: ## format and lint Python code
	$(PY) -m black src tests scripts
	$(PY) -m ruff check src tests scripts

clean: ## remove Python cache artifacts
	find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '.pytest_cache' -exec rm -rf {} + 2>/dev/null || true

# ---------------------------------------------------------------- M1
verify: ## M1 acceptance checks
	$(PY) -m scripts.verify_m1

m1: verify ## M1 alias

# ---------------------------------------------------------------- offline demos
demo: ## run deterministic M2+M3 offline demonstrations
	$(PY) -m scripts.demo all

demo-m2: ## train/evaluate synthetic M2 data with real gates
	$(PY) -m masteryloop.demo

demo-m3: ## fit BKT and write an explicit KT gate report
	$(PY) -m scripts.demo m3

# ---------------------------------------------------------------- M2 real data
extract: ## first-attempt extraction + learner-wise split
	$(PY) -m masteryloop.split

baseline: ## classical test theory baselines
	$(PY) -m masteryloop.baseline

train: ## train the 2PL IRT model
	$(PY) -m masteryloop.train

hpo: ## hyper-parameter search (requires the train extra)
	$(PY) -m masteryloop.hpo --trials 30

evaluate: ## evaluate on held-out learners + parameter recovery
	$(PY) -m masteryloop.evaluate

promote: ## promote to champion if every gate passes
	$(PY) -m masteryloop.promote

writeback: ## write champion calibrations back into the item bank
	$(PY) -m masteryloop.writeback

m2: extract train evaluate promote writeback verify-m2 ## full real-data M2 pipeline

verify-m2: ## M2 acceptance checks
	$(PY) -m scripts.verify_m2

# ---------------------------------------------------------------- M3 real data
prepare-kt: ## build the KT interaction dataset from KT_INPUT
	$(PY) -m masteryloop_ml.data.prepare $(KT_INPUT)

fit-bkt: ## fit the per-skill BKT baseline
	$(PY) -m masteryloop_ml.kt.run_fit_bkt

train-sakt: ## train SAKT (requires the kt extra)
	$(PY) -m masteryloop_ml.kt.run_train_sakt

eval-kt: ## dual-gate KT evaluation; optionally supply SAKT_PREDICTIONS
	$(PY) -m masteryloop_ml.kt.run_evaluate $(if $(SAKT_PREDICTIONS),--sakt-predictions $(SAKT_PREDICTIONS),)

kt-service: ## run the mastery API
	$(PY) -m uvicorn services.kt.main:app --host 0.0.0.0 --port 8030

kt-consumer: ## run the interaction stream consumer
	$(PY) -m services.kt.run_consumer

m3: prepare-kt fit-bkt eval-kt verify-m3 ## real-data M3 baseline pipeline

verify-m3: ## M3 acceptance checks
	$(PY) -m scripts.verify_m3

# ---------------------------------------------------------------- M4
tutor: ## run the agentic tutoring service
	$(PY) -m uvicorn services.tutor.main:app --host 0.0.0.0 --port 8040

m4: test-m4 verify-m4 ## M4 alias

test-m4: ## M4 unit tests
	$(PY) -m pytest -q tests/unit/test_m4_tutor.py

verify-m4: ## M4 acceptance checks
	$(PY) -m scripts.verify_m4

# ---------------------------------------------------------------- M5
dashboard: ## run the learner/instructor dashboard service
	$(PY) -m uvicorn services.dashboard.main:app --host 0.0.0.0 --port 8050

m5: test-m5 verify-m5 ## M5 alias

test-m5: ## M5 unit tests
	$(PY) -m pytest -q tests/unit/test_m5_dashboard.py

verify-m5: ## M5 acceptance checks
	$(PY) -m scripts.verify_m5

# ---------------------------------------------------------------- M6
drift: ## item drift monitoring report
	$(PY) -m scripts.drift_monitor

bank-health: ## item bank health report
	$(PY) -m scripts.bank_health

m6: drift bank-health verify-m6 ## M6 alias

verify-m6: ## M6 acceptance checks
	$(PY) -m scripts.verify_m6
