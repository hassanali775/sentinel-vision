"""Round-trip and constraint-parity tests (ADR-0013 section 4).

Parity: for each field combination, the domain constructor and the database
must agree on accept versus reject. The database is a backstop for the
dataclass, so the two may never disagree on a structural invariant.

Known gap: the database cannot represent an Event with 0 or 3+ entities
(``entity_id`` is NOT NULL, only one ``other_entity_id``). Those shapes can
never be written because ``event_to_row`` takes a valid Event, so they are
covered by the dataclass's own tests, not here.
"""

import itertools
from typing import Any

from sqlalchemy.orm import Session

from sentinel_vision.db import mappers, models
from sentinel_vision.events.event import Event, EventStatus, EventType
from sentinel_vision.incidents.incident import Incident, IncidentState

from .conftest import db_accepts

FRAME_FIELDS = (
    "guard_notified_frame_id",
    "responded_frame_id",
    "alarm_activated_frame_id",
    "escalated_frame_id",
    "resolved_frame_id",
)


def _domain_accepts(factory: Any) -> bool:
    try:
        factory()
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# Incident
# ---------------------------------------------------------------------------


def _incident_cases() -> list[dict[str, Any]]:
    """Every state x null-pattern x {4, 5} frame assignment, plus negative ids."""
    cases = []
    for state in IncidentState:
        for mask in itertools.product((0, 1), repeat=len(FRAME_FIELDS)):
            present = [f for f, m in zip(FRAME_FIELDS, mask, strict='True') if m]
            for values in itertools.product((4, 5), repeat=1 + len(present)):
                fields: dict[str, Any] = {f: None for f in FRAME_FIELDS}
                fields["opened_frame_id"] = values[0]
                fields.update(dict(zip(present, values[1:], strict='True')))
                fields["state"] = state
                cases.append(fields)
    base = {f: None for f in FRAME_FIELDS}
    for bad in ({"opened_frame_id": -1}, {"incident_no": -1}, {"entity_id": -1}):
        fields = {**base, "state": IncidentState.OPEN, "opened_frame_id": 5, **bad}
        cases.append(fields)
    return cases


def _incident_domain(fields: dict[str, Any]) -> Incident:
    return Incident(
        incident_id=fields.get("incident_no", 0),
        entity_id=fields.get("entity_id", 1),
        triggering_event_type=EventType.ZONE_INTRUSION,
        state=fields["state"],
        opened_frame_id=fields["opened_frame_id"],
        **{f: fields[f] for f in FRAME_FIELDS},
    )


def _incident_row(run_id: int, fields: dict[str, Any]) -> models.Incident:
    return models.Incident(
        run_id=run_id,
        incident_no=fields.get("incident_no", 0),
        entity_id=fields.get("entity_id", 1),
        triggering_event_type=EventType.ZONE_INTRUSION.value,
        state=fields["state"].value,
        opened_frame_id=fields["opened_frame_id"],
        **{f: fields[f] for f in FRAME_FIELDS},
    )


def test_incident_constraint_parity(session: Session) -> None:
    run_id = session.info["run_id"]
    mismatches = []
    cases = _incident_cases()
    for fields in cases:
        domain = _domain_accepts(lambda f=fields: _incident_domain(f))
        database = db_accepts(session, _incident_row(run_id, fields))
        if domain != database:
            mismatches.append((fields, domain, database))
    assert len(cases) > 2000  # guard against the case generator silently shrinking
    assert not mismatches, mismatches[:5]


def test_incident_round_trip(session: Session) -> None:
    run_id = session.info["run_id"]
    originals = []
    for number, fields in enumerate(_incident_cases()):
        if "incident_no" in fields or "entity_id" in fields or fields["opened_frame_id"] < 0:
            continue
        if not _domain_accepts(lambda f=fields: _incident_domain(f)):
            continue
        originals.append(_incident_domain({**fields, "incident_no": number}))
    assert originals
    rows = []
    for original in originals:
        row = mappers.incident_to_row(original, run_id)
        session.add(row)
        rows.append(row)
    session.flush()
    ids = [row.id for row in rows]
    session.expire_all()  # force a real reload from the database
    for original, row_id in zip(originals, ids, strict='True'):
        loaded = session.get(models.Incident, row_id)
        assert loaded is not None
        assert mappers.incident_from_row(loaded) == original


# ---------------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------------

ENTITY_TUPLES = ((0,), (0, 1), (1, 0), (-1,), (0, -1))
ZONE_NAMES = (None, "", " ", "\t", "gate")


def _event_cases() -> list[dict[str, Any]]:
    return [
        {
            "event_type": event_type,
            "entity_ids": entity_ids,
            "status": status,
            "opened_frame_id": opened,
            "closed_frame_id": closed,
            "zone_name": zone,
        }
        for event_type, entity_ids, status, opened, closed, zone in itertools.product(
            EventType, ENTITY_TUPLES, EventStatus, (-1, 0, 3), (None, 2, 3, 4), ZONE_NAMES
        )
    ]


def _event_row(run_id: int, f: dict[str, Any]) -> models.Event:
    ids = f["entity_ids"]
    return models.Event(
        run_id=run_id,
        event_type=f["event_type"].value,
        entity_id=ids[0],
        other_entity_id=ids[1] if len(ids) == 2 else None,
        status=f["status"].value,
        opened_frame_id=f["opened_frame_id"],
        closed_frame_id=f["closed_frame_id"],
        zone_name=f["zone_name"],
    )


def test_event_constraint_parity(session: Session) -> None:
    run_id = session.info["run_id"]
    mismatches = []
    cases = _event_cases()
    for fields in cases:
        domain = _domain_accepts(lambda f=fields: Event(**f))
        database = db_accepts(session, _event_row(run_id, fields))
        if domain != database:
            mismatches.append((fields, domain, database))
    assert len(cases) > 1000
    assert not mismatches, mismatches[:5]


def test_event_round_trip(session: Session) -> None:
    run_id = session.info["run_id"]
    originals = []
    seen = set()
    for fields in _event_cases():
        if not _domain_accepts(lambda f=fields: Event(**f)):
            continue
        event = Event(**fields)
        key = (event.event_type, event.entity_ids, event.zone_name, event.opened_frame_id)
        if key in seen:  # natural-key uniqueness: one row per (type, entities, zone, open frame)
            continue
        seen.add(key)
        originals.append(event)
    assert originals
    rows = [mappers.event_to_row(e, run_id) for e in originals]
    session.add_all(rows)
    session.flush()
    ids = [row.id for row in rows]
    session.expire_all()
    for original, row_id in zip(originals, ids, strict='True'):
        loaded = session.get(models.Event, row_id)
        assert loaded is not None
        assert mappers.event_from_row(loaded) == original


def test_event_natural_key_rejects_duplicates(session: Session) -> None:
    run_id = session.info["run_id"]
    event = Event(EventType.PROXIMITY_HAZARD, (0, 1), EventStatus.OPEN, 3, None, None)
    session.add(mappers.event_to_row(event, run_id))
    session.flush()
    assert not db_accepts(session, mappers.event_to_row(event, run_id))
    # The same event on a different open frame is a different event.
    later = Event(EventType.PROXIMITY_HAZARD, (0, 1), EventStatus.OPEN, 4, None, None)
    assert db_accepts(session, mappers.event_to_row(later, run_id))
