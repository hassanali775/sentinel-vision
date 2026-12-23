"""Mapper tests that need no database."""

import pytest

from sentinel_vision.db import mappers, models
from sentinel_vision.events.event import Event, EventStatus, EventType
from sentinel_vision.incidents.incident import Incident, IncidentState


def _proximity(status: EventStatus = EventStatus.OPEN) -> Event:
    return Event(
        event_type=EventType.PROXIMITY_HAZARD,
        entity_ids=(4, 2),  # deliberately not (min, max): order must survive
        status=status,
        opened_frame_id=10,
        closed_frame_id=None if status is EventStatus.OPEN else 20,
        zone_name=None,
    )


def test_event_to_row_flattens_entities_in_order() -> None:
    row = mappers.event_to_row(_proximity(), run_id=7)
    assert (row.run_id, row.entity_id, row.other_entity_id) == (7, 4, 2)
    assert row.event_type == "PROXIMITY_HAZARD"
    assert row.zone_name is None


def test_zone_intrusion_has_no_other_entity() -> None:
    event = Event(EventType.ZONE_INTRUSION, (3,), EventStatus.OPEN, 5, None, "gate")
    row = mappers.event_to_row(event, run_id=1)
    assert (row.entity_id, row.other_entity_id, row.zone_name) == (3, None, "gate")
    assert mappers.event_from_row(row) == event


def test_incident_row_does_not_set_trigger_event_id() -> None:
    incident = Incident(
        0, 1, EventType.ZONE_INTRUSION, IncidentState.OPEN, 5, None, None, None, None, None
    )
    row = mappers.incident_to_row(incident, run_id=1)
    assert row.trigger_event_id is None
    assert mappers.incident_from_row(row) == incident


def test_corrupt_incident_row_raises_mapping_error() -> None:
    # RESPONDED state without its responded frame: the contract must reject it.
    row = models.Incident(
        id=9,
        run_id=1,
        incident_no=0,
        entity_id=1,
        triggering_event_type="ZONE_INTRUSION",
        state="RESPONDED",
        opened_frame_id=5,
        guard_notified_frame_id=5,
        responded_frame_id=None,
        alarm_activated_frame_id=None,
        escalated_frame_id=None,
        resolved_frame_id=None,
    )
    with pytest.raises(mappers.MappingError, match="incidents row id=9"):
        mappers.incident_from_row(row)


def test_unknown_enum_value_raises_mapping_error() -> None:
    row = mappers.event_to_row(_proximity(), run_id=1)
    row.event_type = "NOT_A_REAL_TYPE"
    with pytest.raises(mappers.MappingError, match="events row"):
        mappers.event_from_row(row)


def test_corrupt_event_row_raises_mapping_error() -> None:
    row = mappers.event_to_row(_proximity(EventStatus.CLOSED), run_id=1)
    row.closed_frame_id = row.opened_frame_id  # must be strictly greater
    with pytest.raises(mappers.MappingError):
        mappers.event_from_row(row)
