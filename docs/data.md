# Data and reproducibility

Raw data belongs under `data/raw`; generated parquet, splits, model artifacts,
and JSON reports are ignored by Git. The repository includes deterministic
synthetic demos so CI does not need external dataset downloads.

For a real M2 run, place an ASSISTments-like CSV/parquet under `data/raw` with
`user_id` (or `learner_id`), `problem_id` (or `item_id`), and `correct` columns,
then run `make extract`, `make train`, `make evaluate`, and `make promote`.
`masteryloop.etl` can normalise EdNet/ASSISTments column aliases first.

For M3, provide an interaction log with `learner_id`, `item_id`, `skill_id`,
`correct`, and optionally `order_id`; set `KT_INPUT` and run `make m3`. Do not
include future responses in a sequence used to predict the current response.

`scripts/download_datasets.py` only downloads URLs explicitly supplied by the
operator. Dataset licenses and privacy requirements remain the operator's
responsibility.
