# ADR 0001: Consolidate the four repositories into one src monorepo

Status: accepted

The team repositories had divergent schemas and milestone coverage. A single
canonical SQLAlchemy metadata and `src/` package tree removes import ambiguity
and prevents services from selecting different schema versions. Team-specific
algorithms remain in their domain modules; M4–M6 are implemented in the same
codebase rather than left as disconnected stubs.
