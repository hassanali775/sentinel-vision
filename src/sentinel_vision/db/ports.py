"""Repository interfaces (ADR-0013 section 6).

Callers (the pipeline now, FastAPI later) depend on these Protocols, not on
SQLAlchemy. This module imports only domain types.

Contract shared by every method:
- Synchronous; the caller owns the transaction and commits.
- A failed call changes nothing and raises ``PersistenceError``.
- Domain objects in, domain objects out; ORM rows never cross this boundary.
"""

from collections.abc import Sequence
from typing import Any, Protocol

from sentinel_vision.events.event import Event, EventStatus
from sentinel_vision.incidents.incident import Incident, IncidentState
from sentinel_vision.state.entity import EntityObservation

from .records import AlarmEventRecord, AuditRecord, GuardResponseRecord


class ObservationRepository(Protocol):
    def add_observations(
        self, run_id: int, observations: Sequence[EntityObservation]
    ) -> None:
        """Persist observations, creating or extending each entity's row first.

        Raises ``PersistenceError`` on a duplicate ``(entity_id, frame_id)``,
        within the batch or already stored.
        """
        ...

    def list_observations(self, run_id: int, entity_id: int) -> list[EntityObservation]:
        """One entity's observations in frame order (its trajectory)."""
        ...

    def list_frame(self, run_id: int, frame_id: int) -> list[EntityObservation]:
        """Every observation on one frame, ordered by entity id."""
        ...


class EventRepository(Protocol):
    def save_event(self, run_id: int, event: Event) -> int:
        """Insert the event, or apply its close; return the row id.

        Identity is the event's natural key (type, entities, zone, opened
        frame). Legal outcomes: insert; no-op when identical to the stored
        event; OPEN -> CLOSED. Anything else (reopening, changing a close
        frame) raises ``PersistenceError``. The entities must already have
        observations persisted, or the foreign key rejects the event.
        """
        ...

    def list_events(
        self, run_id: int, status: EventStatus | None = None
    ) -> list[Event]:
        """Events in open-frame order, optionally filtered by status."""
        ...


class IncidentRepository(Protocol):
    def save_incident(
        self, run_id: int, incident: Incident, trigger_event_id: int | None = None
    ) -> int:
        """Insert the incident, or advance it along its lifecycle; return the row id.

        Identity is ``(run_id, incident.incident_id)``. Legal outcomes: insert
        (in any valid state); no-op when identical to the stored incident; or a
        forward step that keeps every already-recorded frame id, adds at least
        one more, and keeps ``entity_id`` and ``triggering_event_type``. Anything
        else (going backwards, switching branch, rewriting a recorded frame,
        changing the entity) raises ``PersistenceError``.

        ``trigger_event_id`` is optional correlation to an ``events`` row: it
        must belong to the same run, have the incident's triggering event type
        and involve the incident's entity. Once set it cannot change.
        The incident's entity must already have observations persisted.
        """
        ...

    def get_incident(self, run_id: int, incident_id: int) -> Incident | None:
        """The incident with this per-run id, or ``None``."""
        ...

    def list_incidents(
        self, run_id: int, state: IncidentState | None = None
    ) -> list[Incident]:
        """Incidents in ``incident_id`` order, optionally filtered by state."""
        ...


class AuditLogRepository(Protocol):
    """Append-only: there is deliberately no update or delete (and the database
    rejects both with a trigger)."""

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
        """Add one entry and return its id. ``actor``, ``action`` and
        ``subject_type`` must not be blank."""
        ...

    def list_audit(
        self,
        run_id: int,
        subject_type: str | None = None,
        subject_id: str | None = None,
    ) -> list[AuditRecord]:
        """Entries for a run in the order they were written."""
        ...


class IncidentRecorder(Protocol):
    """Persists an incident together with everything its transition implies.

    One call is one atomic unit: the incident row, the guard-response and alarm
    rows, and the audit entries all persist or none do.
    """

    def record_transition(
        self,
        run_id: int,
        incident: Incident,
        *,
        guard_name: str | None = None,
        note: str | None = None,
        trigger_event_id: int | None = None,
    ) -> int:
        """Save ``incident`` (see ``IncidentRepository.save_incident``) and write
        the records for every lifecycle step it newly records; return the row id.

        ``guard_name`` is required when the call newly records a response or a
        resolution (those are the two guard-reported steps) and is the actor on
        their audit entries. Replaying an already-saved snapshot writes nothing.
        """
        ...

    def list_guard_responses(self, run_id: int, incident_id: int) -> list[GuardResponseRecord]:
        ...

    def list_alarm_events(self, run_id: int, incident_id: int) -> list[AlarmEventRecord]:
        ...