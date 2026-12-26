"""PostgreSQL integration smoke test; skipped unless explicitly configured."""

import os

import pytest


@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"),
    reason="set TEST_DATABASE_URL for PostgreSQL integration",
)
def test_database_connection():
    from sqlalchemy import create_engine, text

    engine = create_engine(os.environ["TEST_DATABASE_URL"])
    with engine.connect() as connection:
        assert connection.execute(text("select 1")).scalar() == 1
