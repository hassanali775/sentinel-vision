"""Explicit mappers between domain contracts and ORM rows (ADR-0013 section 1).

Rules:
- ``*_to_row`` takes an already-valid domain object (its ``__post_init__`` has
  run) plus the ``run_id`` that scopes it, and returns an unsaved ORM row.
- ``*_from_row`` rebuilds the domain object through its real constructor, so a
  corrupt or hand-edited row fails loudly instead of yielding a half-valid
  object (ADR-0001). Failures are re-raised as ``MappingError`` carrying the
  table and primary key.
- Nothing here talks to the database, and the domain package never imports
  this module.

ASSUMPTION: adjust the two domain import paths if the packages are named
differently in the repository.
"""

from sentinel_vision.data.contracts import BoundingBox
from sentinel_vision.events.event import Event, EventStatus, EventType
from sentinel_vision.incidents.incident import Incident, IncidentState
from sentinel_vision.state.entity import EntityObservation, EntityState

from . import models
from .errors import PersistenceError


class MappingError(PersistenceError):
    """A stored row cannot be turned back into a valid domain object."""


# ---------------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------------


def event_to_row(event: Event, run_id: int) -> models.Event:
    """Flatten ``entity_ids`` into ``entity_id`` / ``other_entity_id``, order preserved."""
    entity_id = event.entity_ids[0]
    other_entity_id = event.entity_ids[1] if len(event.entity_ids) == 2 else None
    return models.Event(
        run_id=run_id,
        event_type=event.event_type.value,
        entity_id=entity_id,
        other_entity_id=other_entity_id,
        status=event.status.value,
        opened_frame_id=event.opened_frame_id,
        closed_frame_id=event.closed_frame_id,
        zone_name=event.zone_name,
    )


def event_from_row(row: models.Event) -> Event:
    entity_ids = (
        (row.entity_id,)
        if row.other_entity_id is None
        else (row.entity_id, row.other_entity_id)
    )
    try:
        return Event(
            event_type=EventType(row.event_type),
            entity_ids=entity_ids,
            status=EventStatus(row.status),
            opened_frame_id=row.opened_frame_id,
            closed_frame_id=row.closed_frame_id,
            zone_name=row.zone_name,
        )
    except (ValueError, TypeError) as exc:
        raise MappingError(f"events row id={row.id}: {exc}") from exc


# ---------------------------------------------------------------------------
# Incident
# ---------------------------------------------------------------------------


def incident_to_row(incident: Incident, run_id: int) -> models.Incident:
    """Build an unsaved row. ``trigger_event_id`` is left for the repository to set.

    The contract names the triggering event *type* but not a specific event,
    so correlation to an ``events`` row is repository metadata, not mapped.
    """
    return models.Incident(
        run_id=run_id,
        incident_no=incident.incident_id,
        entity_id=incident.entity_id,
        triggering_event_type=incident.triggering_event_type.value,
        state=incident.state.value,
        opened_frame_id=incident.opened_frame_id,
        guard_notified_frame_id=incident.guard_notified_frame_id,
        responded_frame_id=incident.responded_frame_id,
        alarm_activated_frame_id=incident.alarm_activated_frame_id,
        escalated_frame_id=incident.escalated_frame_id,
        resolved_frame_id=incident.resolved_frame_id,
    )


def incident_from_row(row: models.Incident) -> Incident:
    try:
        return Incident(
            incident_id=row.incident_no,
            entity_id=row.entity_id,
            triggering_event_type=EventType(row.triggering_event_type),
            state=IncidentState(row.state),
            opened_frame_id=row.opened_frame_id,
            guard_notified_frame_id=row.guard_notified_frame_id,
            responded_frame_id=row.responded_frame_id,
            alarm_activated_frame_id=row.alarm_activated_frame_id,
            escalated_frame_id=row.escalated_frame_id,
            resolved_frame_id=row.resolved_frame_id,
        )
    except (ValueError, TypeError) as exc:
        raise MappingError(f"incidents row id={row.id}: {exc}") from exc


# ---------------------------------------------------------------------------
# EntityObservation
# ---------------------------------------------------------------------------


def observation_to_row(obs: EntityObservation, run_id: int) -> models.EntityObservation:
    """Flatten the bounding box into four nullable columns (all NULL for LOST).

    ``state`` is stored by member *name*, so the mapping does not depend on the
    enum's values.
    """
    box = obs.bounding_box
    return models.EntityObservation(
        run_id=run_id,
        entity_id=obs.entity_id,
        frame_id=obs.frame_id,
        state=obs.state.name,
        class_label=obs.class_label,
        x_min=None if box is None else box.x_min,
        y_min=None if box is None else box.y_min,
        x_max=None if box is None else box.x_max,
        y_max=None if box is None else box.y_max,
    )


def observation_from_row(row: models.EntityObservation) -> EntityObservation:
    try:
        x_min, y_min, x_max, y_max = row.x_min, row.y_min, row.x_max, row.y_max
        box: BoundingBox | None
        if x_min is None and y_min is None and x_max is None and y_max is None:
            box = None
        elif x_min is None or y_min is None or x_max is None or y_max is None:
            raise ValueError("bounding box columns are partly NULL")
        else:
            box = BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)
        return EntityObservation(
            entity_id=row.entity_id,
            state=EntityState[row.state],
            bounding_box=box,
            class_label=row.class_label,
            frame_id=row.frame_id,
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise MappingError(f"entity_observations row id={row.id}: {exc}") from exc