"""SQLAlchemy 2.0 persistence models for Sentinel Vision (ADR-0013).

These classes are plain tables: no behaviour, no business rules, and no
imports from the domain package. The frozen dataclasses (`Incident`, `Event`,
`EntityObservation`) remain the contracts; `db/mappers.py` converts in both
directions, and always rebuilds domain objects through their real
constructors so a corrupt row fails loudly (ADR-0001).

Scoping rule (ADR-0013 section 3): `frame_id` and `entity_id` are only
meaningful inside one `runs` row, so every table that carries them also
carries `run_id`, and entity references are composite `(run_id, entity_id)`.

Items marked ASSUMPTION were inferred from ADR-0012 and the tests, not from
the dataclass source; align them with the dataclasses before the first
migration.
"""

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    DDL,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    event,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Stable constraint names keep Alembic autogenerate diffs deterministic.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _now() -> Any:
    return func.now()


# ---------------------------------------------------------------------------
# Incident integrity rules (mirror ADR-0012; the dataclass stays authoritative)
# ---------------------------------------------------------------------------

ENTITY_STATES = ("VISIBLE", "OCCLUDED", "PREDICTED", "LOST", "RETIRED")
EVENT_TYPES = ("PROXIMITY_HAZARD", "ZONE_INTRUSION")
EVENT_STATUSES = ("OPEN", "CLOSED")

INCIDENT_STATES = (
    "OPEN",
    "GUARD_NOTIFIED",
    "RESPONDED",
    "ALARM_ACTIVATED",
    "ESCALATED",
    "RESOLVED",
)

# opened_frame_id is always present (NOT NULL column). Every other frame column
# is present exactly when the incident has passed through that state.
_OPTIONAL_FRAMES = (
    "guard_notified_frame_id",
    "responded_frame_id",
    "alarm_activated_frame_id",
    "escalated_frame_id",
    "resolved_frame_id",
)

# (state, frame columns that must be NOT NULL). RESOLVED has two legal shapes,
# one per path:
#   opened -> guard_notified -> responded -> resolved
#   opened -> guard_notified -> alarm_activated -> escalated -> resolved
INCIDENT_SHAPES: tuple[tuple[str, frozenset[str]], ...] = (
    ("OPEN", frozenset()),
    ("GUARD_NOTIFIED", frozenset({"guard_notified_frame_id"})),
    ("RESPONDED", frozenset({"guard_notified_frame_id", "responded_frame_id"})),
    ("ALARM_ACTIVATED", frozenset({"guard_notified_frame_id", "alarm_activated_frame_id"})),
    (
        "ESCALATED",
        frozenset({"guard_notified_frame_id", "alarm_activated_frame_id", "escalated_frame_id"}),
    ),
    (
        "RESOLVED",
        frozenset({"guard_notified_frame_id", "responded_frame_id", "resolved_frame_id"}),
    ),
    (
        "RESOLVED",
        frozenset(
            {
                "guard_notified_frame_id",
                "alarm_activated_frame_id",
                "escalated_frame_id",
                "resolved_frame_id",
            }
        ),
    ),
)

# Path-ordered monotonicity: opened <= guard_notified <= responded|alarm
# <= escalated <= resolved. NULL operands make a CHECK evaluate to NULL, which
# PostgreSQL treats as passing; presence is enforced by the shape constraint.
_ORDER_EDGES = (
    ("order_opened_notified", "opened_frame_id", "guard_notified_frame_id"),
    ("order_notified_responded", "guard_notified_frame_id", "responded_frame_id"),
    ("order_notified_alarm", "guard_notified_frame_id", "alarm_activated_frame_id"),
    ("order_alarm_escalated", "alarm_activated_frame_id", "escalated_frame_id"),
    ("order_responded_resolved", "responded_frame_id", "resolved_frame_id"),
    ("order_escalated_resolved", "escalated_frame_id", "resolved_frame_id"),
)


def incident_shape_sql() -> str:
    clauses = []
    for state, present in INCIDENT_SHAPES:
        parts = [f"state = '{state}'"]
        for col in _OPTIONAL_FRAMES:
            parts.append(f"{col} IS NOT NULL" if col in present else f"{col} IS NULL")
        clauses.append("(" + " AND ".join(parts) + ")")
    return " OR ".join(clauses)


def _in_list(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


# ---------------------------------------------------------------------------
# Sessions and identities
# ---------------------------------------------------------------------------


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    location: Mapped[Optional[str]] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now()
    )


class Run(Base):
    """One monitoring session (a video file or a live stream).

    `frame_id` and `entity_id` are scoped to a run, never global.
    """

    __tablename__ = "runs"
    __table_args__ = (
        CheckConstraint("ended_at IS NULL OR ended_at >= started_at", name="ended_after_started"),
        Index("ix_runs_camera_id", "camera_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="RESTRICT"))
    source: Mapped[str] = mapped_column(String(500))  # video path or stream URI
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now()
    )
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    detector_model: Mapped[Optional[str]] = mapped_column(String(100))
    # Snapshot of thresholds, hysteresis and budgets so a run can be replayed.
    config: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB)


class AuthorizedPerson(Base):
    """Manual gallery / ID-based whitelist entry (identity Option A).

    Holds no biometric data. How a tracker-minted entity becomes bound to a
    row here is deferred (ADR-0012 section 7).
    """

    __tablename__ = "authorized_persons"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    display_name: Mapped[str] = mapped_column(String(100))
    is_active: Mapped[bool] = mapped_column(Boolean, server_default="true")
    enrolled_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now()
    )


# ---------------------------------------------------------------------------
# Tracking history
# ---------------------------------------------------------------------------


class TrackedEntity(Base):
    """One tracker-minted entity within one run.

    `first_seen_frame` / `last_seen_frame` span the entity's observations in
    any state (including OCCLUDED, PREDICTED, LOST and RETIRED rows).
    """

    __tablename__ = "tracked_entities"
    __table_args__ = (
        CheckConstraint("last_seen_frame >= first_seen_frame", name="seen_order"),
        CheckConstraint("entity_id >= 0", name="entity_id_nonnegative"),
    )

    run_id: Mapped[int] = mapped_column(
        ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
    )
    entity_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    first_seen_frame: Mapped[int] = mapped_column(Integer)
    last_seen_frame: Mapped[int] = mapped_column(Integer)
    # Reserved: stays NULL until the binding mechanism exists.
    authorized_person_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("authorized_persons.id", ondelete="RESTRICT")
    )


class EntityObservation(Base):
    """One per-frame observation of an entity, in any lifecycle state.

    Mirrors the `EntityObservation` contract. The tracker emits one observation
    per active entity per frame, including derived OCCLUDED/PREDICTED boxes, a
    box-less LOST observation, and a final RETIRED observation, so every state
    is stored. An entity that is re-linked after retiring keeps its entity_id,
    so one entity's history can contain a RETIRED row followed by later rows.

    INFERRED constraints (from the tracker's usage and ADR-0006's "LOST/box
    invariant"; confirm against the contract with the parity test): the box is
    NULL exactly when state is LOST, and a present box has x_min < x_max and
    y_min < y_max.
    """

    __tablename__ = "entity_observations"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "entity_id"],
            ["tracked_entities.run_id", "tracked_entities.entity_id"],
            name="fk_entity_observations_entity",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("run_id", "entity_id", "frame_id", name="uq_entity_observations_frame"),
        CheckConstraint(f"state IN ({_in_list(ENTITY_STATES)})", name="state_valid"),
        CheckConstraint("frame_id >= 0 AND entity_id >= 0", name="ids_nonnegative"),
        CheckConstraint(
            "(state = 'LOST' AND x_min IS NULL AND y_min IS NULL "
            "AND x_max IS NULL AND y_max IS NULL) "
            "OR (state <> 'LOST' AND x_min IS NOT NULL AND y_min IS NOT NULL "
            "AND x_max IS NOT NULL AND y_max IS NOT NULL)",
            name="box_presence",
        ),
        # NULL boxes (LOST) pass: NULL comparisons evaluate to NULL in a CHECK.
        CheckConstraint("x_min < x_max AND y_min < y_max", name="box_ordered"),
        Index("ix_entity_observations_run_frame", "run_id", "frame_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    run_id: Mapped[int] = mapped_column(Integer)
    entity_id: Mapped[int] = mapped_column(Integer)
    frame_id: Mapped[int] = mapped_column(Integer)
    state: Mapped[str] = mapped_column(String(16))  # EntityState member name
    class_label: Mapped[str] = mapped_column(String(64))
    x_min: Mapped[Optional[float]] = mapped_column(Float)
    y_min: Mapped[Optional[float]] = mapped_column(Float)
    x_max: Mapped[Optional[float]] = mapped_column(Float)
    y_max: Mapped[Optional[float]] = mapped_column(Float)
    # Repository-set metadata (capture wall-clock time, for live streams); the
    # contract carries only frame_id, so the mapper neither writes nor reads it.
    captured_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))


# ---------------------------------------------------------------------------
# Events and incidents
# ---------------------------------------------------------------------------


class Event(Base):
    """A temporal judgment from the EventEngine: a span of frames, open then closed.

    Mirrors the `Event` contract (PR-009). `entity_ids` is stored as
    `entity_id` plus an optional `other_entity_id` (PROXIMITY_HAZARD only),
    preserving the contract's ordering. The row is updated in place when the
    event closes; its natural key is the unique index below.
    """

    __tablename__ = "events"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "entity_id"],
            ["tracked_entities.run_id", "tracked_entities.entity_id"],
            name="fk_events_entity",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["run_id", "other_entity_id"],
            ["tracked_entities.run_id", "tracked_entities.entity_id"],
            name="fk_events_other_entity",
            ondelete="RESTRICT",
        ),
        CheckConstraint(f"event_type IN ({_in_list(EVENT_TYPES)})", name="event_type_valid"),
        CheckConstraint(f"status IN ({_in_list(EVENT_STATUSES)})", name="status_valid"),
        CheckConstraint(
            "opened_frame_id >= 0 AND entity_id >= 0 "
            "AND (other_entity_id IS NULL OR other_entity_id >= 0)",
            name="ids_nonnegative",
        ),
        # PROXIMITY_HAZARD: two entities, no zone. ZONE_INTRUSION: one entity,
        # a zone name that is not blank.
        CheckConstraint(
            "(event_type = 'PROXIMITY_HAZARD' AND other_entity_id IS NOT NULL "
            "AND zone_name IS NULL) "
            "OR (event_type = 'ZONE_INTRUSION' AND other_entity_id IS NULL "
            "AND zone_name IS NOT NULL AND zone_name ~ '[^[:space:]]')",
            name="type_shape",
        ),
        # closed_frame_id is NULL iff OPEN, and strictly after opened_frame_id.
        CheckConstraint(
            "(status = 'OPEN' AND closed_frame_id IS NULL) "
            "OR (status = 'CLOSED' AND closed_frame_id IS NOT NULL "
            "AND closed_frame_id > opened_frame_id)",
            name="closed_shape",
        ),
        Index(
            "uq_events_natural_key",
            "run_id",
            "event_type",
            "entity_id",
            func.coalesce(Column("other_entity_id"), -1),
            func.coalesce(Column("zone_name"), ""),
            "opened_frame_id",
            unique=True,
        ),
        Index("ix_events_run_opened", "run_id", "opened_frame_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(Integer)
    event_type: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[int] = mapped_column(Integer)
    other_entity_id: Mapped[Optional[int]] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))
    opened_frame_id: Mapped[int] = mapped_column(Integer)
    closed_frame_id: Mapped[Optional[int]] = mapped_column(Integer)
    zone_name: Mapped[Optional[str]] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now(), onupdate=_now()
    )


class Incident(Base):
    """Mirrors the `Incident` contract (ADR-0012).

    The domain contract carries `entity_id` and `triggering_event_type` but no
    reference to a specific `Event`, so `trigger_event_id` is repository-set
    correlation metadata: the mapper neither writes nor reads it.
    """

    __tablename__ = "incidents"
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "entity_id"],
            ["tracked_entities.run_id", "tracked_entities.entity_id"],
            name="fk_incidents_entity",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("run_id", "incident_no", name="uq_incidents_run_incident_no"),
        CheckConstraint(f"state IN ({_in_list(INCIDENT_STATES)})", name="state_valid"),
        CheckConstraint(
            f"triggering_event_type IN ({_in_list(EVENT_TYPES)})",
            name="triggering_event_type_valid",
        ),
        CheckConstraint(
            "incident_no >= 0 AND entity_id >= 0 AND opened_frame_id >= 0",
            name="ids_nonnegative",
        ),
        CheckConstraint(incident_shape_sql(), name="shape"),
        *(
            CheckConstraint(f"{later} >= {earlier}", name=name)
            for name, earlier, later in _ORDER_EDGES
        ),
        Index("ix_incidents_run_state", "run_id", "state"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="RESTRICT"))
    # Domain `incident_id`: minted from 0 in open order within a run.
    incident_no: Mapped[int] = mapped_column(Integer)
    entity_id: Mapped[int] = mapped_column(Integer)
    triggering_event_type: Mapped[str] = mapped_column(String(32))
    trigger_event_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("events.id", ondelete="RESTRICT"), index=True
    )
    state: Mapped[str] = mapped_column(String(32))
    opened_frame_id: Mapped[int] = mapped_column(Integer)
    guard_notified_frame_id: Mapped[Optional[int]] = mapped_column(Integer)
    responded_frame_id: Mapped[Optional[int]] = mapped_column(Integer)
    alarm_activated_frame_id: Mapped[Optional[int]] = mapped_column(Integer)
    escalated_frame_id: Mapped[Optional[int]] = mapped_column(Integer)
    resolved_frame_id: Mapped[Optional[int]] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now(), onupdate=_now()
    )


# ---------------------------------------------------------------------------
# Response, alarm and audit records
# ---------------------------------------------------------------------------


class GuardResponse(Base):
    """A guard action reported through the out-of-band hooks.

    `frame_id` is the frame handed to the hook (policed by the incident's
    ordering invariant); `reported_at` is when it actually arrived (ADR-0012
    section 3: external hooks are timestamped by report time). An incident has
    at most one RESPOND and one RESOLVE.
    """

    __tablename__ = "guard_responses"
    __table_args__ = (
        UniqueConstraint("incident_id", "action", name="uq_guard_responses_incident_action"),
        CheckConstraint("action IN ('RESPOND', 'RESOLVE')", name="action_valid"),
        CheckConstraint("guard_name ~ '[^[:space:]]'", name="guard_name_not_blank"),
        CheckConstraint("frame_id >= 0", name="frame_nonnegative"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    incident_id: Mapped[int] = mapped_column(ForeignKey("incidents.id", ondelete="RESTRICT"))
    action: Mapped[str] = mapped_column(String(16))
    guard_name: Mapped[str] = mapped_column(String(100))
    frame_id: Mapped[int] = mapped_column(Integer)
    reported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now()
    )
    note: Mapped[Optional[str]] = mapped_column(Text)


class AlarmEvent(Base):
    """Alarm activation and deactivation (proposal: 'alarm events').

    An incident has at most one of each.
    """

    __tablename__ = "alarm_events"
    __table_args__ = (
        UniqueConstraint("incident_id", "action", name="uq_alarm_events_incident_action"),
        CheckConstraint("action IN ('ACTIVATED', 'DEACTIVATED')", name="action_valid"),
        CheckConstraint("frame_id >= 0", name="frame_nonnegative"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    incident_id: Mapped[int] = mapped_column(ForeignKey("incidents.id", ondelete="RESTRICT"))
    action: Mapped[str] = mapped_column(String(16))
    frame_id: Mapped[int] = mapped_column(Integer)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now()
    )


class AuditLog(Base):
    """Append-only record of significant actions.

    Enforced in the database: a trigger (installed by `AUDIT_APPEND_ONLY_DDL`,
    and by the Alembic migration) rejects every UPDATE and DELETE.
    """

    __tablename__ = "audit_logs"
    __table_args__ = (
        CheckConstraint("actor ~ '[^[:space:]]'", name="actor_not_blank"),
        CheckConstraint("action ~ '[^[:space:]]'", name="action_not_blank"),
        CheckConstraint("subject_type ~ '[^[:space:]]'", name="subject_type_not_blank"),
        CheckConstraint("frame_id IS NULL OR frame_id >= 0", name="frame_nonnegative"),
        Index("ix_audit_logs_occurred_at", "occurred_at"),
        Index("ix_audit_logs_subject", "subject_type", "subject_id"),
        Index("ix_audit_logs_run", "run_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=_now()
    )
    run_id: Mapped[Optional[int]] = mapped_column(ForeignKey("runs.id", ondelete="RESTRICT"))
    frame_id: Mapped[Optional[int]] = mapped_column(Integer)
    actor: Mapped[str] = mapped_column(String(100))  # 'system' or a guard name
    action: Mapped[str] = mapped_column(String(64))
    subject_type: Mapped[str] = mapped_column(String(32))
    subject_id: Mapped[Optional[str]] = mapped_column(String(64))
    details: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB)


# The same SQL is repeated in the Alembic initial migration; the migration test
# fails if the two ever disagree.
AUDIT_APPEND_ONLY_FUNCTION_SQL = (
    "CREATE OR REPLACE FUNCTION audit_logs_append_only() RETURNS trigger AS $$ "
    "BEGIN RAISE EXCEPTION 'audit_logs is append-only'; END; $$ LANGUAGE plpgsql"
)
AUDIT_APPEND_ONLY_TRIGGER_SQL = (
    "CREATE TRIGGER audit_logs_no_update_delete BEFORE UPDATE OR DELETE ON audit_logs "
    "FOR EACH ROW EXECUTE FUNCTION audit_logs_append_only()"
)
event.listen(AuditLog.__table__, "after_create", DDL(AUDIT_APPEND_ONLY_FUNCTION_SQL))  # type: ignore[no-untyped-call]
event.listen(AuditLog.__table__, "after_create", DDL(AUDIT_APPEND_ONLY_TRIGGER_SQL))  # type: ignore[no-untyped-call]