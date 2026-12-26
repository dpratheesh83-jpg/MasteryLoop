"""Canonical MasteryLoop PostgreSQL schema (SQLAlchemy 2.0 typed models).

This module is the single source of truth for the relational schema. It merges
the two schemas the team converged on during M1-M3:

* the assessment/session schema (assessments, sessions, interactions,
  ability_estimates, item_exposure, recommendations) that the adaptive engine
  and the M2 psychometrics pipeline are written against, and
* the identity/lifecycle schema (users + RBAC, item states and AI lineage,
  review actions, integrity cases, audit log, partitioned append-only
  interactions) that the item-generation and integrity work needs.

Every service, script and test reads these models; nothing hand-writes DDL
except the Alembic migrations in ``db/migrations`` (which create the same
tables) and the idempotent ``scripts/init_db.sql`` used for a first boot.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    ARRAY,
    CHAR,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Numeric,
    PrimaryKeyConstraint,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base

# ============================================================================
# Enums
# ============================================================================


class UserRole(str, enum.Enum):
    learner = "learner"
    educator = "educator"
    author = "author"
    psychometrician = "psychometrician"
    admin = "admin"


class ItemState(str, enum.Enum):
    draft = "draft"
    screened = "screened"
    in_review = "in_review"
    pilot = "pilot"
    calibrating = "calibrating"
    active = "active"
    retired = "retired"
    rejected = "rejected"


class ItemOrigin(str, enum.Enum):
    human = "human"
    ai = "ai"


class SessionKind(str, enum.Enum):
    adaptive = "adaptive"
    fixed = "fixed"
    practice = "practice"


class SessionStatus(str, enum.Enum):
    active = "active"
    completed = "completed"
    abandoned = "abandoned"


class StopReason(str, enum.Enum):
    target_se_reached = "target_se_reached"
    max_items = "max_items"
    abandoned = "abandoned"
    bank_exhausted = "bank_exhausted"
    content_unsatisfiable = "content_unsatisfiable"


class ReviewActionType(str, enum.Enum):
    approve = "approve"
    edit = "edit"
    reject = "reject"


class IntegrityCaseKind(str, enum.Enum):
    rapid_guessing = "rapid_guessing"
    similarity = "similarity"
    accuracy_jump = "accuracy_jump"


class IntegrityCaseStatus(str, enum.Enum):
    open = "open"
    reviewed = "reviewed"
    dismissed = "dismissed"


# ============================================================================
# Identity & access
# ============================================================================


class User(Base):
    """Platform identity with role-based access control."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole, name="user_role_enum", native_enum=True),
        nullable=False,
        default=UserRole.learner,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Learner(Base):
    """Pseudonymised learner registry (minors-safe: no direct PII)."""

    __tablename__ = "learners"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    external_ref: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    display_name: Mapped[str] = mapped_column(String(128), nullable=False)
    cohort: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Class(Base):
    """Classroom roster unit owned by an educator."""

    __tablename__ = "classes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    educator_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Enrollment(Base):
    """Class membership."""

    __tablename__ = "enrollments"

    class_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("classes.id", ondelete="CASCADE"), primary_key=True
    )
    learner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("learners.id", ondelete="CASCADE"), primary_key=True
    )
    enrolled_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


# ============================================================================
# Curriculum
# ============================================================================


class Skill(Base):
    """Curriculum skill node in the knowledge DAG."""

    __tablename__ = "skills"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    subject: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    depth: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class SkillEdge(Base):
    """Directed prerequisite edge: ``prereq_id`` must be mastered before ``skill_id``."""

    __tablename__ = "skill_edges"

    prereq_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True
    )
    skill_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True
    )
    strength: Mapped[float] = mapped_column(Numeric(3, 2), nullable=False, default=1.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    __table_args__ = (
        CheckConstraint("prereq_id != skill_id", name="ck_skill_edges_no_self_loop"),
        CheckConstraint("strength >= 0 AND strength <= 1", name="ck_skill_edges_strength"),
    )


# ============================================================================
# Item bank
# ============================================================================


class Item(Base):
    """An assessment item.

    ``options`` is a JSONB object keyed by option label::

        {"A": {"text": "...", "misconception": "..."},
         "B": {"text": "...", "misconception": "..."}}

    ``key`` is the correct label. ``a``/``b``/``c`` are the active 2PL/3PL
    calibration; ``param_version`` increments on every accepted refit and is the
    join key into ``item_param_history``.
    """

    __tablename__ = "items"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    item_code: Mapped[str] = mapped_column(String(40), unique=True, nullable=False, index=True)
    item_ref: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)
    stem_md: Mapped[str] = mapped_column(Text, nullable=False)
    options: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    key: Mapped[str] = mapped_column(CHAR(1), nullable=False)
    rationale_md: Mapped[str] = mapped_column(Text, nullable=False, default="")
    skill_ids: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(UUID(as_uuid=True)), nullable=False)
    content_area: Mapped[str] = mapped_column(String(30), nullable=False, default="fundamentals")
    item_type: Mapped[str] = mapped_column(String(20), nullable=False, default="mcq")
    expected_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=60)
    media_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    state: Mapped[ItemState] = mapped_column(
        Enum(ItemState, name="item_state_enum", native_enum=True),
        nullable=False,
        default=ItemState.draft,
    )
    origin: Mapped[ItemOrigin] = mapped_column(
        Enum(ItemOrigin, name="item_origin_enum", native_enum=True),
        nullable=False,
        default=ItemOrigin.human,
    )
    lineage: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    a: Mapped[float | None] = mapped_column(Float, nullable=True)
    b: Mapped[float | None] = mapped_column(Float, nullable=True)
    c: Mapped[float | None] = mapped_column(Float, nullable=True)
    param_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    exposure_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "array_length(skill_ids, 1) BETWEEN 1 AND 3", name="ck_items_skill_ids_count"
        ),
        CheckConstraint("key IN ('A','B','C','D','E','F')", name="ck_items_key_valid"),
        CheckConstraint("expected_seconds > 0", name="ck_items_expected_seconds"),
        Index("ix_items_state_area", "state", "content_area"),
        Index("ix_items_skill_ids_gin", "skill_ids", postgresql_using="gin"),
    )


class ItemParamHistory(Base):
    """Audit trail of every accepted calibration refit per item."""

    __tablename__ = "item_param_history"

    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("items.id", ondelete="CASCADE"), primary_key=True
    )
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    a: Mapped[float] = mapped_column(Float, nullable=False)
    b: Mapped[float] = mapped_column(Float, nullable=False)
    c: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_responses: Mapped[int] = mapped_column(Integer, nullable=False)
    point_biserial: Mapped[float | None] = mapped_column(Float, nullable=True)
    standard_error: Mapped[float | None] = mapped_column(Float, nullable=True)
    fitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ItemExposure(Base):
    """Rolling per-item exposure and classical difficulty, for bank health (M6)."""

    __tablename__ = "item_exposure"

    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("items.id", ondelete="CASCADE"), primary_key=True
    )
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    administered: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    correct_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    p_value: Mapped[float | None] = mapped_column(Numeric(5, 4), nullable=True)


class ReviewAction(Base):
    """SME decision on a proposed (often AI-generated) item."""

    __tablename__ = "review_actions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("items.id", ondelete="CASCADE"), nullable=False, index=True
    )
    reviewer_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    action: Mapped[ReviewActionType] = mapped_column(
        Enum(ReviewActionType, name="review_action_type_enum", native_enum=True), nullable=False
    )
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    diff: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


# ============================================================================
# Assessment
# ============================================================================


class Assessment(Base):
    """A configurable adaptive test definition."""

    __tablename__ = "assessments"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code: Mapped[str] = mapped_column(String(40), unique=True, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    domain: Mapped[str] = mapped_column(String(80), nullable=False)
    min_items: Mapped[int] = mapped_column(Integer, nullable=False, default=8)
    max_items: Mapped[int] = mapped_column(Integer, nullable=False, default=30)
    target_se: Mapped[float] = mapped_column(Numeric(4, 3), nullable=False, default=0.300)
    content_mix: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    __table_args__ = (CheckConstraint("max_items >= min_items", name="ck_assessments_bounds"),)


class Session(Base):
    """Assessment session state machine instance."""

    __tablename__ = "sessions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    learner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("learners.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    assessment_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("assessments.id", ondelete="SET NULL"), nullable=True
    )
    kind: Mapped[SessionKind] = mapped_column(
        Enum(SessionKind, name="session_kind_enum", native_enum=True), nullable=False
    )
    status: Mapped[SessionStatus] = mapped_column(
        Enum(SessionStatus, name="session_status_enum", native_enum=True),
        nullable=False,
        default=SessionStatus.active,
        index=True,
    )
    state: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    report: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    items_administered: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    initial_theta: Mapped[float] = mapped_column(Numeric(6, 3), nullable=False, default=0)
    final_theta: Mapped[float | None] = mapped_column(Numeric(6, 3), nullable=True)
    final_se: Mapped[float | None] = mapped_column(Numeric(5, 3), nullable=True)
    stop_reason: Mapped[str | None] = mapped_column(String(30), nullable=True)
    engine_version: Mapped[str] = mapped_column(String(40), nullable=False, default="m1")
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (
        CheckConstraint(
            "stop_reason IN ('target_se_reached','max_items','abandoned',"
            "'bank_exhausted','content_unsatisfiable')",
            name="ck_sessions_stop_reason",
        ),
    )


class Interaction(Base):
    """Append-only interaction feed, range-partitioned on ``shown_at``.

    The ``prevent_interactions_mutation`` trigger (created by the initial schema
    script and by the first migration) makes UPDATE and DELETE raise, so the
    capture stream is genuinely append-only.
    """

    __tablename__ = "interactions"
    __table_args__ = (
        PrimaryKeyConstraint("id", "shown_at"),
        Index("ix_interactions_learner_shown", "learner_id", "shown_at"),
        Index("ix_interactions_item_id", "item_id"),
        {"postgresql_partition_by": "RANGE (shown_at)"},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(start=1, cycle=False), nullable=False)
    learner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("learners.id", ondelete="RESTRICT"), nullable=False
    )
    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("items.id", ondelete="RESTRICT"), nullable=False
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True
    )
    shown_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    responded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    response: Mapped[str | None] = mapped_column(CHAR(1), nullable=True)
    correct: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    scored: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    pilot: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class AbilityEstimate(Base):
    """The full theta/SE trajectory of a session, not just the final value."""

    __tablename__ = "ability_estimates"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    after_sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    theta: Mapped[float] = mapped_column(Numeric(6, 3), nullable=False)
    standard_error: Mapped[float] = mapped_column(Numeric(5, 3), nullable=False)
    estimator: Mapped[str] = mapped_column(String(20), nullable=False, default="mle")
    estimated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    __table_args__ = (
        CheckConstraint("after_sequence >= 0", name="ck_ability_after_sequence"),
        CheckConstraint("standard_error > 0", name="ck_ability_se_positive"),
    )


class Recommendation(Base):
    """Ranked study recommendation issued at the end of a session."""

    __tablename__ = "recommendations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    learner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("learners.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True
    )
    skill_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("skills.id", ondelete="CASCADE"), nullable=False
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    resource_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    issued_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    __table_args__ = (CheckConstraint("rank >= 1", name="ck_recommendations_rank"),)


# ============================================================================
# Mastery / knowledge tracing
# ============================================================================


class Mastery(Base):
    """Per-learner, per-skill knowledge-tracing estimate.

    ``estimate`` is P(mastered) in [0, 1]; ``confidence`` saturates with
    ``n_responses``; ``model_version`` records which KT model produced the row.
    """

    __tablename__ = "mastery"

    learner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("learners.id", ondelete="CASCADE"), primary_key=True
    )
    skill_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True
    )
    estimate: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    n_responses: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        CheckConstraint("estimate >= 0 AND estimate <= 1", name="ck_mastery_is_a_probability"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_mastery_confidence_range"),
        Index("ix_mastery_skill_estimate", "skill_id", "estimate"),
    )


class MasteryApplied(Base):
    """Idempotency guard for the at-least-once interaction consumer."""

    __tablename__ = "mastery_applied"

    interaction_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    applied_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class KtModelVersion(Base):
    """Registry of KT model versions and the gate verdict that promoted them."""

    __tablename__ = "kt_model_versions"

    version: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    auc: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_auc: Mapped[float] = mapped_column(Float, nullable=False)
    lift_points: Mapped[float] = mapped_column(Float, nullable=False)
    promoted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


# ============================================================================
# ML write-back
# ============================================================================


class MlPrediction(Base):
    """Generic, auditable prediction store shared by every model."""

    __tablename__ = "ml_predictions"

    entity_id: Mapped[str] = mapped_column(Text, nullable=False)
    step: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    label: Mapped[str | None] = mapped_column(Text, nullable=True)
    extra: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    __table_args__ = (
        PrimaryKeyConstraint("entity_id", "step", "model_name"),
        Index("ix_ml_predictions_model", "model_name", "model_version"),
    )


# ============================================================================
# Integrity & audit
# ============================================================================


class IntegrityCase(Base):
    """Flagged anomaly (rapid guessing, answer similarity) for educator review."""

    __tablename__ = "integrity_cases"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    kind: Mapped[IntegrityCaseKind] = mapped_column(
        Enum(IntegrityCaseKind, name="integrity_case_kind_enum", native_enum=True),
        nullable=False,
        index=True,
    )
    learner_ids: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(UUID(as_uuid=True)), nullable=False)
    session_ids: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(UUID(as_uuid=True)), nullable=False)
    evidence: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    status: Mapped[IntegrityCaseStatus] = mapped_column(
        Enum(IntegrityCaseStatus, name="integrity_case_status_enum", native_enum=True),
        nullable=False,
        default=IntegrityCaseStatus.open,
        index=True,
    )
    reviewed_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class AuditLog(Base):
    """Immutable audit trail for security and regulatory compliance."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    actor_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True, index=True
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    entity_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
