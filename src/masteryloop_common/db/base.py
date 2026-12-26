"""Engine and session factories for the canonical schema.

Async (asyncpg) for the services, sync (psycopg3) for scripts, migrations and
batch jobs. Both point at the same database; ``Base.metadata`` is the schema of
record used by the Alembic migrations.
"""

from collections.abc import AsyncGenerator, Generator

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from ..config import get_settings

settings = get_settings()


class Base(DeclarativeBase):
    """Declarative base for every MasteryLoop model."""


async_engine = create_async_engine(
    settings.async_database_url,
    echo=settings.ENVIRONMENT == "development",
    pool_size=20,
    max_overflow=10,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)

sync_engine = create_engine(
    settings.sync_database_url,
    echo=settings.ENVIRONMENT == "development",
    pool_size=10,
    max_overflow=5,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=sync_engine,
    class_=Session,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def get_async_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an async session that commits on success."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


get_db_session = get_async_db_session


def get_sync_db_session() -> Generator[Session, None, None]:
    """Sync session for scripts and batch jobs."""
    with SessionLocal() as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
