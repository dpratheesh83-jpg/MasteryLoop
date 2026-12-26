"""Initial consolidated schema, monthly partitions and append-only trigger.

The metadata is the schema of record, so this initial migration deliberately
uses ``create_all`` rather than maintaining a second, divergent DDL listing.
Later schema changes must be ordinary versioned migrations.
"""

from __future__ import annotations

from alembic import op

from masteryloop_common.db import models  # noqa: F401
from masteryloop_common.db.base import Base

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


PARTITION_QUERY = """
    SELECT i.inhrelid::regclass::text
    FROM pg_inherits i
    JOIN pg_class p ON p.oid = i.inhparent
    JOIN pg_namespace n ON n.oid = p.relnamespace
    WHERE n.nspname = current_schema() AND p.relname = 'interactions'
"""


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind, checkfirst=True)
    op.execute("CREATE TABLE IF NOT EXISTS interactions_default PARTITION OF interactions DEFAULT")
    # Keep three months on either side of the current month available. The
    # default partition remains a safe fallback for older/future timestamps.
    op.execute("""
        DO $$
        DECLARE
            month_offset integer;
            lower_bound timestamptz;
            upper_bound timestamptz;
            partition_name text;
        BEGIN
            FOR month_offset IN -3..3 LOOP
                lower_bound := date_trunc('month', CURRENT_DATE) + month_offset * interval '1 month';
                upper_bound := lower_bound + interval '1 month';
                partition_name := 'interactions_y' || to_char(lower_bound, 'YYYY') || 'm' || to_char(lower_bound, 'MM');
                EXECUTE format(
                    'CREATE TABLE IF NOT EXISTS %I PARTITION OF interactions FOR VALUES FROM (%L) TO (%L)',
                    partition_name, lower_bound, upper_bound
                );
            END LOOP;
        END
        $$;
        """)
    op.execute("""
        CREATE OR REPLACE FUNCTION prevent_interactions_mutation()
        RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION 'interactions are append-only';
        END;
        $$;
        """)
    # Remove old partition triggers first, then create the parent trigger and
    # explicitly ensure every partition has the same row-level protection.
    op.execute(f"""
        DO $$
        DECLARE table_name text;
        BEGIN
            FOR table_name IN {PARTITION_QUERY} LOOP
                EXECUTE format('DROP TRIGGER IF EXISTS prevent_interactions_mutation ON %s', table_name);
            END LOOP;
        END
        $$;
        """)
    op.execute("DROP TRIGGER IF EXISTS prevent_interactions_mutation ON interactions")
    op.execute("""
        CREATE TRIGGER prevent_interactions_mutation
        BEFORE UPDATE OR DELETE ON interactions
        FOR EACH ROW EXECUTE FUNCTION prevent_interactions_mutation();
        """)
    op.execute(f"""
        DO $$
        DECLARE table_name text;
        BEGIN
            FOR table_name IN {PARTITION_QUERY} LOOP
                EXECUTE format('DROP TRIGGER IF EXISTS prevent_interactions_mutation ON %s', table_name);
                EXECUTE format(
                    'CREATE TRIGGER prevent_interactions_mutation BEFORE UPDATE OR DELETE ON %s '
                    'FOR EACH ROW EXECUTE FUNCTION prevent_interactions_mutation()',
                    table_name
                );
            END LOOP;
        END
        $$;
        """)


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS prevent_interactions_mutation ON interactions")
    op.execute(f"""
        DO $$
        DECLARE table_name text;
        BEGIN
            FOR table_name IN {PARTITION_QUERY} LOOP
                EXECUTE format('DROP TABLE IF EXISTS %s', table_name);
            END LOOP;
        END
        $$;
        """)
    op.execute("DROP FUNCTION IF EXISTS prevent_interactions_mutation()")
    Base.metadata.drop_all(bind=op.get_bind(), checkfirst=True)
