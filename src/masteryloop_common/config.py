"""Platform-wide configuration schema (env-driven, cached singleton)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ENVIRONMENT: Literal["development", "testing", "staging", "production"] = "development"
    LOG_LEVEL: str = "INFO"

    # PostgreSQL
    POSTGRES_USER: str = Field(default="mastery")
    POSTGRES_PASSWORD: str = Field(default="mastery_dev_2026")
    POSTGRES_HOST: str = Field(default="localhost")
    POSTGRES_PORT: int = Field(default=5432)
    POSTGRES_DB: str = Field(default="masteryloop")

    DATABASE_URL: str | None = None
    DATABASE_URL_ASYNC: str | None = None

    # Redis
    REDIS_HOST: str = Field(default="localhost")
    REDIS_PORT: int = Field(default=6379)
    REDIS_DB: int = Field(default=0)
    REDIS_URL: str = Field(default="redis://localhost:6379/0")
    SESSION_TTL_SECONDS: int = Field(default=7200)
    EXPOSURE_WINDOW_HOURS: int = Field(default=168)

    # Qdrant
    QDRANT_HOST: str = Field(default="localhost")
    QDRANT_PORT: int = Field(default=6333)
    QDRANT_URL: str = Field(default="http://localhost:6333")
    QDRANT_COLLECTION_ITEMS: str = Field(default="item_embeddings")
    QDRANT_COLLECTION_MISCONCEPTIONS: str = Field(default="misconception_embeddings")

    # MinIO
    MINIO_ENDPOINT: str = Field(default="localhost:9000")
    MINIO_ROOT_USER: str = Field(default="mastery")
    MINIO_ROOT_PASSWORD: str = Field(default="mastery_dev_2026")
    MINIO_BUCKET_MEDIA: str = Field(default="item-media")

    # MLflow
    MLFLOW_TRACKING_URI: str = Field(default="http://localhost:5000")
    MLFLOW_S3_ENDPOINT_URL: str = Field(default="http://localhost:9000")
    MLFLOW_BUCKET: str = Field(default="mlflow-artifacts")

    # Security
    SECRET_KEY: str = Field(default="dev_secret_key_change_in_production_min32chars")
    JWT_ALGORITHM: str = Field(default="HS256")
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=60)

    # Adaptive engine
    THETA_MIN: float = Field(default=-4.0)
    THETA_MAX: float = Field(default=4.0)
    INITIAL_THETA: float = Field(default=0.0)
    MIN_ITEMS: int = Field(default=8)
    MAX_ITEMS: int = Field(default=30)
    TARGET_STANDARD_ERROR: float = Field(default=0.30)
    EXPOSURE_CAP_FRACTION: float = Field(default=0.25)
    SELECTION_TOP_K: int = Field(default=5)

    # Agentic tutoring
    TUTOR_LLM_PROVIDER: Literal["rule", "openai", "anthropic"] = Field(default="rule")
    OPENAI_API_KEY: str = Field(default="")
    ANTHROPIC_API_KEY: str = Field(default="")
    TUTOR_LLM_MODEL: str = Field(default="gpt-4o-mini")

    @computed_field
    @property
    def async_database_url(self) -> str:
        if self.DATABASE_URL_ASYNC:
            return self.DATABASE_URL_ASYNC
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @computed_field
    @property
    def sync_database_url(self) -> str:
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return (
            f"postgresql+psycopg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
