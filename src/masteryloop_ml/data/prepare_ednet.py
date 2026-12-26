"""Compatibility entry point for EdNet ETL normalization."""

from masteryloop.etl import main, normalise_interactions

__all__ = ["normalise_interactions", "main"]

if __name__ == "__main__":
    main()
