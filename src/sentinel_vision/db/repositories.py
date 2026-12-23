"""SQLAlchemy implementations of the repository ports (ADR-0013 section 6).

Transaction model: a repository receives a ``Session`` and never commits. Each
mutating call runs inside a SAVEPOINT, so a failed call rolls back only its own
work, leaves the caller's earlier work and the session usable, and surfaces as
``PersistenceError``. Reads return domain objects built by ``db.mappers``.

PostgreSQL only: entity upserts use ``INSERT ... ON CONFLICT`` and event
updates use ``SELECT ... FOR UPDATE``.

The entity upsert is a Core statement, so ORM ``TrackedEntity`` objects already
loaded in the same session are not refreshed; read them with a column query or
``session.refresh``.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from sqlalchemy import ColumnElement, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from sentinel_vision.events.event import Event, EventStatus
from sentinel_vision.incidents.incident import Incident, IncidentState
from sentinel_vision.state.entity import EntityObservation

from . import mappers, models
from .errors import PersistenceError
from .records import AlarmEventRecord, AuditRecord, GuardResponseRecord


@contextmanager
def _atomic(session: Session, action: str) -> Iterator[None]:
    """Run the block in a SAVEPOINT and translate database errors."""
    try:
        with session.begin_nested():
            yield
    except PersistenceError:
        raise
    except SQLAlchemyError as exc:
        raise PersistenceError(
            f"{action} failed: {type(exc).__name__}: {getattr(exc, 'orig', exc)}"
        ) from exc


class SqlAlchemyObservationRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add_observations(self, run_id: int, observations: Sequence[EntityObservation]) -> None:
        if not observations:
            return

        # Check the batch up front so the error names the offending pair
        # instead of surfacing as an opaque unique-constraint failure.
        seen: set[tuple[int, int]] = set()
        frame_range: dict[int, tuple[int, int]] = {}
        for obs in observations:
            key = (obs.entity_id, obs.frame_id)
            if key in seen:
                raise PersistenceError(
                    f"add_observations failed: duplicate observation for "
                    f"entity_id={obs.entity_id}, frame_id={obs.frame_id} in one batch"
                )
            seen.add(key)
            low, high = frame_range.get(obs.entity_id, (obs.frame_id, obs.frame_id))
            frame_range[obs.entity_id] = (
                min(low, obs.frame_id),
                max(high, obs.frame_id),
            )

        with _atomic(self._session, "add_observations"):
            # Parents first. Sorted by entity id so concurrent writers take row
            # locks in a consistent order.
            entity_rows = [
                {
                    "run_id": run_id,
                    "entity_id": entity_id,
                    "first_seen_frame": low,
                    "last_seen_frame": high,
                }
                for entity_id, (low, high) in sorted(frame_range.items())
            ]
            upsert = pg_insert(models.TrackedEntity).values(entity_rows)
            upsert = upsert.on_conflict_do_update(
                index_elements=["run_id", "entity_id"],
                set_={
                    "first_seen_frame": func.least(
                        models.TrackedEntity.first_seen_frame,
                        upsert.excluded.first_seen_frame,
                    ),
                    "last_seen_frame": func.greatest(
                        models.TrackedEntity.last_seen_frame,
                        upsert.excluded.last_seen_frame,
                    ),
                },
            )
            self._session.execute(upsert)

            self._session.add_all([mappers.observation_to_row(obs, run_id) for obs in observations])
            self._session.flush()

    def list_observations(self, run_id: int, entity_id: int) -> list[EntityObservation]:
        stmt = (
            select(models.EntityObservation)
            .where(
                models.EntityObservation.run_id == run_id,
                models.EntityObservation.entity_id == entity_id,
            )
            .order_by(models.EntityObservation.frame_id)
        )
        return self._read(stmt)

    def list_frame(self, run_id: int, frame_id: int) -> list[EntityObservation]:
        stmt = (
            select(models.EntityObservation)
            .where(
                models.EntityObservation.run_id == run_id,
                models.EntityObservation.frame_id == frame_id,
            )
            .order_by(models.EntityObservation.entity_id)
        )
        return self._read(stmt)

    def _read(self, stmt: Any) -> list[EntityObservation]:
        try:
            rows = self._session.scalars(stmt).all()
        except SQLAlchemyError as exc:
            raise PersistenceError(f"read failed: {type(exc).__name__}: {exc}") from exc
        return [mappers.observation_from_row(row) for row in rows]


def _same(column: Any, value: Any) -> ColumnElement[bool]:
    """``column = value``, or ``column IS NULL`` when value is None."""
    return column.is_(None) if value is None else column == value  # type: ignore[no-any-return]


class SqlAlchemyEventRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def save_event(self, run_id: int, event: Event) -> int:
        other = event.entity_ids[1] if len(event.entity_ids) == 2 else None
        natural_key = (
            models.Event.run_id == run_id,
            models.Event.event_type == event.event_type.value,
            models.Event.entity_id == event.entity_ids[0],
            _same(models.Event.other_entity_id, other),
            _same(models.Event.zone_name, event.zone_name),
            models.Event.opened_frame_id == event.opened_frame_id,
        )
        with _atomic(self._session, "save_event"):
            row = self._session.execute(
                select(models.Event).where(*natural_key).with_for_update()
            ).scalar_one_or_none()

            if row is None:
                new_row = mappers.event_to_row(event, run_id)
                self._session.add(new_row)
                self._session.flush()
                return new_row.id

            stored = mappers.event_from_row(row)
            if stored == event:
                return row.id  # replayed or repeated: idempotent
            if stored.status is EventStatus.OPEN and event.status is EventStatus.CLOSED:
                row.status = event.status.value
                row.closed_frame_id = event.closed_frame_id
                self._session.flush()
                return row.id
            raise PersistenceError(
                "save_event failed: illegal transition for the stored event "
                f"(id={row.id}): stored {stored.status.name}"
                f"/closed_frame_id={stored.closed_frame_id}, "
                f"incoming {event.status.name}/closed_frame_id={event.closed_frame_id}. "
                "A closed event cannot be reopened or re-closed on another frame."
            )

    def list_events(self, run_id: int, status: EventStatus | None = None) -> list[Event]:
        stmt = select(models.Event).where(models.Event.run_id == run_id)
        if status is not None:
            stmt = stmt.where(models.Event.status == status.value)
        stmt = stmt.order_by(models.Event.opened_frame_id, models.Event.id)
        try:
            rows = self._session.scalars(stmt).all()
        except SQLAlchemyError as exc:
            raise PersistenceError(f"read failed: {type(exc).__name__}: {exc}") from exc
        return [mappers.event_from_row(row) for row in rows]


_FRAME_FIELDS = (
    "opened_frame_id",
    "guard_notified_frame_id",
    "responded_frame_id",
    "alarm_activated_frame_id",
    "escalated_frame_id",
    "resolved_frame_id",
)
# Columns a forward step may change; everything else about an incident is fixed.
_ADVANCING_COLUMNS = ("state", *_FRAME_FIELDS[1:])


def _recorded(incident: Incident) -> set[str]:
    return {name for name in _FRAME_FIELDS if getattr(incident, name) is not None}


def _is_forward(stored: Incident, incoming: Incident) -> bool:
    """True if ``incoming`` is a legal later snapshot of the ``stored`` incident.

    The lifecycle shapes are nested along each path (OPEN < GUARD_NOTIFIED <
    RESPONDED < RESOLVED, and OPEN < GUARD_NOTIFIED < ALARM_ACTIVATED <
    ESCALATED < RESOLVED), and the two branches are mutually exclusive, so
    "recorded frames strictly grow and none of the old ones change" is exactly
    "moved forward on the same path". It also permits several transitions in
    one save, which the synchronous-notification simplification allows.
    """
    if (
        stored.entity_id != incoming.entity_id
        or stored.triggering_event_type is not incoming.triggering_event_type
    ):
        return False
    before, after = _recorded(stored), _recorded(incoming)
    if not before < after:
        return False
    return all(getattr(stored, name) == getattr(incoming, name) for name in before)


class SqlAlchemyIncidentRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def save_incident(
        self, run_id: int, incident: Incident, trigger_event_id: int | None = None
    ) -> int:
        with _atomic(self._session, "save_incident"):
            if trigger_event_id is not None:
                self._check_trigger_event(run_id, incident, trigger_event_id)

            row = self._session.execute(
                select(models.Incident)
                .where(
                    models.Incident.run_id == run_id,
                    models.Incident.incident_no == incident.incident_id,
                )
                .with_for_update()
            ).scalar_one_or_none()

            if row is None:
                new_row = mappers.incident_to_row(incident, run_id)
                new_row.trigger_event_id = trigger_event_id
                self._session.add(new_row)
                self._session.flush()
                return new_row.id

            self._attach_trigger_event(row, trigger_event_id)
            stored = mappers.incident_from_row(row)
            if stored == incident:
                self._session.flush()
                return row.id  # replayed or repeated: idempotent
            if not _is_forward(stored, incident):
                raise PersistenceError(
                    "save_incident failed: illegal transition for stored incident "
                    f"(id={row.id}, incident_id={incident.incident_id}): stored "
                    f"{stored.state.name}, incoming {incident.state.name}. An incident "
                    "may only move forward, keep every recorded frame id, and keep its "
                    "entity and triggering event type."
                )
            new_values = mappers.incident_to_row(incident, run_id)
            for column in _ADVANCING_COLUMNS:
                setattr(row, column, getattr(new_values, column))
            self._session.flush()
            return row.id

    def get_incident(self, run_id: int, incident_id: int) -> Incident | None:
        stmt = select(models.Incident).where(
            models.Incident.run_id == run_id,
            models.Incident.incident_no == incident_id,
        )
        rows = self._read(stmt)
        return rows[0] if rows else None

    def list_incidents(self, run_id: int, state: IncidentState | None = None) -> list[Incident]:
        stmt = select(models.Incident).where(models.Incident.run_id == run_id)
        if state is not None:
            stmt = stmt.where(models.Incident.state == state.value)
        return self._read(stmt.order_by(models.Incident.incident_no))

    def _read(self, stmt: Any) -> list[Incident]:
        try:
            rows = self._session.scalars(stmt).all()
        except SQLAlchemyError as exc:
            raise PersistenceError(f"read failed: {type(exc).__name__}: {exc}") from exc
        return [mappers.incident_from_row(row) for row in rows]

    def _check_trigger_event(self, run_id: int, incident: Incident, trigger_event_id: int) -> None:
        """The foreign key proves the event exists; this proves it is the right one."""
        event_row = self._session.get(models.Event, trigger_event_id)
        if event_row is None:
            raise PersistenceError(
                f"save_incident failed: trigger event {trigger_event_id} does not exist"
            )
        if event_row.run_id != run_id:
            raise PersistenceError(
                f"save_incident failed: trigger event {trigger_event_id} belongs to "
                f"run {event_row.run_id}, not run {run_id}"
            )
        if event_row.event_type != incident.triggering_event_type.value:
            raise PersistenceError(
                f"save_incident failed: trigger event {trigger_event_id} is a "
                f"{event_row.event_type}, but the incident was triggered by a "
                f"{incident.triggering_event_type.value}"
            )
        if incident.entity_id not in (event_row.entity_id, event_row.other_entity_id):
            raise PersistenceError(
                f"save_incident failed: trigger event {trigger_event_id} does not "
                f"involve entity {incident.entity_id}"
            )

    @staticmethod
    def _attach_trigger_event(row: models.Incident, trigger_event_id: int | None) -> None:
        if trigger_event_id is None:
            return
        if row.trigger_event_id is None:
            row.trigger_event_id = trigger_event_id
        elif row.trigger_event_id != trigger_event_id:
            raise PersistenceError(
                f"save_incident failed: incident {row.id} is already correlated with "
                f"event {row.trigger_event_id}; it cannot change to {trigger_event_id}"
            )


class SqlAlchemyAuditLogRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def append(
        self,
        run_id: int | None,
        actor: str,
        action: str,
        subject_type: str,
        subject_id: str | None = None,
        frame_id: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> int:
        for name, value in (("actor", actor), ("action", action), ("subject_type", subject_type)):
            if not value.strip():
                raise PersistenceError(f"append failed: {name} must not be blank")
        with _atomic(self._session, "audit append"):
            row = models.AuditLog(
                run_id=run_id,
                frame_id=frame_id,
                actor=actor,
                action=action,
                subject_type=subject_type,
                subject_id=subject_id,
                details=details,
            )
            self._session.add(row)
            self._session.flush()
            return row.id

    def list_audit(
        self,
        run_id: int,
        subject_type: str | None = None,
        subject_id: str | None = None,
    ) -> list[AuditRecord]:
        stmt = select(models.AuditLog).where(models.AuditLog.run_id == run_id)
        if subject_type is not None:
            stmt = stmt.where(models.AuditLog.subject_type == subject_type)
        if subject_id is not None:
            stmt = stmt.where(models.AuditLog.subject_id == subject_id)
        try:
            rows = self._session.scalars(stmt.order_by(models.AuditLog.id)).all()
        except SQLAlchemyError as exc:
            raise PersistenceError(f"read failed: {type(exc).__name__}: {exc}") from exc
        return [
            AuditRecord(
                id=r.id,
                occurred_at=r.occurred_at,
                run_id=r.run_id,
                frame_id=r.frame_id,
                actor=r.actor,
                action=r.action,
                subject_type=r.subject_type,
                subject_id=r.subject_id,
                details=r.details,
            )
            for r in rows
        ]


# One entry per lifecycle step an incident can newly record, in lifecycle order:
# (frame field, audit action, state entered, whether a guard reports it).
_LIFECYCLE_STEPS = (
    ("opened_frame_id", "INCIDENT_OPENED", "OPEN", False),
    ("guard_notified_frame_id", "GUARD_NOTIFIED", "GUARD_NOTIFIED", False),
    ("responded_frame_id", "GUARD_RESPONDED", "RESPONDED", True),
    ("alarm_activated_frame_id", "ALARM_ACTIVATED", "ALARM_ACTIVATED", False),
    ("escalated_frame_id", "INCIDENT_ESCALATED", "ESCALATED", False),
    ("resolved_frame_id", "INCIDENT_RESOLVED", "RESOLVED", True),
)
_SYSTEM_ACTOR = "system"


class SqlAlchemyIncidentRecorder:
    """Writes an incident and its response, alarm and audit records atomically.

    The records are derived from the difference between the stored incident and
    the incoming snapshot, never supplied separately, so they cannot disagree
    with the incident's own frame ids (ADR-0001). A step that is already stored
    writes nothing, which makes replays idempotent.

    Assumption to confirm: resolving an incident that had an alarm active
    deactivates the alarm, recorded as ``DEACTIVATED`` on the resolve frame.
    """

    def __init__(self, session: Session) -> None:
        self._session = session
        self._incidents = SqlAlchemyIncidentRepository(session)
        self._audit = SqlAlchemyAuditLogRepository(session)

    def record_transition(
        self,
        run_id: int,
        incident: Incident,
        *,
        guard_name: str | None = None,
        note: str | None = None,
        trigger_event_id: int | None = None,
    ) -> int:
        with _atomic(self._session, "record_transition"):
            # Lock first so the "what is new" computation cannot race another writer.
            stored_row = self._session.execute(
                select(models.Incident)
                .where(
                    models.Incident.run_id == run_id,
                    models.Incident.incident_no == incident.incident_id,
                )
                .with_for_update()
            ).scalar_one_or_none()
            before = (
                set() if stored_row is None else _recorded(mappers.incident_from_row(stored_row))
            )
            new_steps = [
                step for step in _LIFECYCLE_STEPS if step[0] in _recorded(incident) - before
            ]

            needs_guard = any(step[3] for step in new_steps)
            if needs_guard and (guard_name is None or not guard_name.strip()):
                raise PersistenceError(
                    "record_transition failed: guard_name is required when a response or "
                    "resolution is newly recorded"
                )

            row_id = self._incidents.save_incident(run_id, incident, trigger_event_id)

            for field, audit_action, to_state, guard_reported in new_steps:
                frame_id: int = getattr(incident, field)
                actor = guard_name if guard_reported and guard_name is not None else _SYSTEM_ACTOR
                if field in ("responded_frame_id", "resolved_frame_id") and guard_name is not None:
                    self._session.add(
                        models.GuardResponse(
                            incident_id=row_id,
                            action="RESPOND" if field == "responded_frame_id" else "RESOLVE",
                            guard_name=guard_name,
                            frame_id=frame_id,
                            note=note,
                        )
                    )
                if field == "alarm_activated_frame_id":
                    self._session.add(
                        models.AlarmEvent(incident_id=row_id, action="ACTIVATED", frame_id=frame_id)
                    )
                if field == "resolved_frame_id" and incident.alarm_activated_frame_id is not None:
                    self._session.add(
                        models.AlarmEvent(
                            incident_id=row_id, action="DEACTIVATED", frame_id=frame_id
                        )
                    )
                self._session.flush()
                self._audit.append(
                    run_id,
                    actor,
                    audit_action,
                    "incident",
                    subject_id=str(row_id),
                    frame_id=frame_id,
                    details={
                        "incident_id": incident.incident_id,
                        "entity_id": incident.entity_id,
                        "to_state": to_state,
                    },
                )
            return row_id

    def list_guard_responses(self, run_id: int, incident_id: int) -> list[GuardResponseRecord]:
        stmt = (
            select(models.GuardResponse, models.Incident.incident_no)
            .join(models.Incident, models.GuardResponse.incident_id == models.Incident.id)
            .where(models.Incident.run_id == run_id, models.Incident.incident_no == incident_id)
            .order_by(models.GuardResponse.id)
        )
        try:
            result = self._session.execute(stmt).all()
        except SQLAlchemyError as exc:
            raise PersistenceError(f"read failed: {type(exc).__name__}: {exc}") from exc
        return [
            GuardResponseRecord(
                incident_id=no,
                action=r.action,
                guard_name=r.guard_name,
                frame_id=r.frame_id,
                reported_at=r.reported_at,
                note=r.note,
            )
            for r, no in result
        ]

    def list_alarm_events(self, run_id: int, incident_id: int) -> list[AlarmEventRecord]:
        stmt = (
            select(models.AlarmEvent, models.Incident.incident_no)
            .join(models.Incident, models.AlarmEvent.incident_id == models.Incident.id)
            .where(models.Incident.run_id == run_id, models.Incident.incident_no == incident_id)
            .order_by(models.AlarmEvent.id)
        )
        try:
            result = self._session.execute(stmt).all()
        except SQLAlchemyError as exc:
            raise PersistenceError(f"read failed: {type(exc).__name__}: {exc}") from exc
        return [
            AlarmEventRecord(
                incident_id=no, action=r.action, frame_id=r.frame_id, occurred_at=r.occurred_at
            )
            for r, no in result
        ]
