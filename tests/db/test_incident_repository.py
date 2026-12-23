"""IncidentRepository behaviour against a real PostgreSQL.

Incidents are built per lifecycle shape; frame ids are chosen so every step is
distinguishable. The ``session`` fixture provides run entities 0, 1 and 2.
"""

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from sentinel_vision.db import models
from sentinel_vision.db.errors import PersistenceError
from sentinel_vision.db.ports import IncidentRepository
from sentinel_vision.db.repositories import SqlAlchemyEventRepository, SqlAlchemyIncidentRepository
from sentinel_vision.events.event import Event, EventStatus, EventType
from sentinel_vision.incidents.incident import Incident, IncidentState


def make(
    state: IncidentState,
    *,
    incident_id: int = 0,
    entity_id: int = 0,
    guard: int | None = None,
    responded: int | None = None,
    alarm: int | None = None,
    escalated: int | None = None,
    resolved: int | None = None,
    triggering: EventType = EventType.ZONE_INTRUSION,
) -> Incident:
    return Incident(
        incident_id, entity_id, triggering, state, 5, guard, responded, alarm, escalated, resolved
    )


OPEN = make(IncidentState.OPEN)
NOTIFIED = make(IncidentState.GUARD_NOTIFIED, guard=5)
RESPONDED = make(IncidentState.RESPONDED, guard=5, responded=7)
RESOLVED_A = make(IncidentState.RESOLVED, guard=5, responded=7, resolved=9)
ALARM = make(IncidentState.ALARM_ACTIVATED, guard=5, alarm=8)
ESCALATED = make(IncidentState.ESCALATED, guard=5, alarm=8, escalated=10)
RESOLVED_B = make(IncidentState.RESOLVED, guard=5, alarm=8, escalated=10, resolved=12)


@pytest.fixture()
def incidents(session: Session) -> IncidentRepository:
    return SqlAlchemyIncidentRepository(session)


def row_count(session: Session) -> int:
    return len(session.scalars(select(models.Incident)).all())


def trigger_of(session: Session, incident_row_id: int) -> int | None:
    return session.scalar(
        select(models.Incident.trigger_event_id).where(models.Incident.id == incident_row_id)
    )


def zone_event(session: Session, entity: int = 0, run_id: int | None = None) -> int:
    event = Event(EventType.ZONE_INTRUSION, (entity,), EventStatus.OPEN, 3, None, "gate")
    return SqlAlchemyEventRepository(session).save_event(run_id or session.info["run_id"], event)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_insert_and_get(session: Session, incidents: IncidentRepository) -> None:
    run_id = session.info["run_id"]
    assert incidents.get_incident(run_id, 0) is None
    incidents.save_incident(run_id, OPEN)
    assert incidents.get_incident(run_id, 0) == OPEN


@pytest.mark.parametrize(
    "path",
    [
        [OPEN, NOTIFIED, RESPONDED, RESOLVED_A],
        [OPEN, NOTIFIED, ALARM, ESCALATED, RESOLVED_B],
    ],
    ids=["responded-path", "escalation-path"],
)
def test_each_step_of_a_path_updates_the_same_row(
    session: Session, incidents: IncidentRepository, path: list[Incident]
) -> None:
    run_id = session.info["run_id"]
    row_ids = {incidents.save_incident(run_id, step) for step in path}
    assert len(row_ids) == 1
    assert row_count(session) == 1
    assert incidents.get_incident(run_id, 0) == path[-1]


def test_several_transitions_in_one_save_are_allowed(
    session: Session, incidents: IncidentRepository
) -> None:
    run_id = session.info["run_id"]
    incidents.save_incident(run_id, OPEN)
    incidents.save_incident(run_id, RESOLVED_A)  # OPEN straight to RESOLVED
    assert incidents.get_incident(run_id, 0) == RESOLVED_A


def test_first_save_may_already_be_advanced(
    session: Session, incidents: IncidentRepository
) -> None:
    run_id = session.info["run_id"]
    incidents.save_incident(run_id, ESCALATED)
    assert incidents.get_incident(run_id, 0) == ESCALATED


def test_repeated_save_is_idempotent(session: Session, incidents: IncidentRepository) -> None:
    run_id = session.info["run_id"]
    first = incidents.save_incident(run_id, RESPONDED)
    assert incidents.save_incident(run_id, RESPONDED) == first
    assert row_count(session) == 1


@pytest.mark.parametrize(
    ("stored", "incoming"),
    [
        (RESPONDED, NOTIFIED),  # backwards
        (RESOLVED_A, RESPONDED),  # backwards
        (RESPONDED, ALARM),  # switching branch
        (ALARM, RESPONDED),  # switching branch
        (ESCALATED, RESOLVED_A),  # resolving on the other branch
        (
            NOTIFIED,
            make(IncidentState.RESPONDED, guard=6, responded=7),
        ),  # rewrites a recorded frame
        (
            RESPONDED,
            make(IncidentState.RESOLVED, guard=5, responded=8, resolved=9),
        ),  # rewrites responded
        (OPEN, make(IncidentState.GUARD_NOTIFIED, entity_id=1, guard=5)),  # entity changed
        (OPEN, make(IncidentState.GUARD_NOTIFIED, guard=5, triggering=EventType.PROXIMITY_HAZARD)),
    ],
    ids=[
        "backwards",
        "backwards-from-resolved",
        "respond-to-alarm",
        "alarm-to-respond",
        "escalated-to-responded-resolve",
        "rewrite-guard-frame",
        "rewrite-responded-frame",
        "change-entity",
        "change-trigger-type",
    ],
)
def test_illegal_transitions_are_rejected_and_leave_the_row_alone(
    session: Session, incidents: IncidentRepository, stored: Incident, incoming: Incident
) -> None:
    run_id = session.info["run_id"]
    incidents.save_incident(run_id, stored)
    with pytest.raises(PersistenceError, match="illegal transition"):
        incidents.save_incident(run_id, incoming)
    assert incidents.get_incident(run_id, 0) == stored


def test_incident_for_unknown_entity_is_rejected_and_session_survives(
    session: Session, incidents: IncidentRepository
) -> None:
    run_id = session.info["run_id"]
    with pytest.raises(PersistenceError):
        incidents.save_incident(run_id, make(IncidentState.OPEN, entity_id=42))
    assert row_count(session) == 0
    incidents.save_incident(run_id, OPEN)
    assert row_count(session) == 1


def test_list_orders_by_incident_id_and_filters_by_state(
    session: Session, incidents: IncidentRepository
) -> None:
    run_id = session.info["run_id"]
    incidents.save_incident(run_id, make(IncidentState.OPEN, incident_id=2))
    incidents.save_incident(run_id, make(IncidentState.OPEN, incident_id=0))
    incidents.save_incident(run_id, make(IncidentState.GUARD_NOTIFIED, incident_id=1, guard=5))
    assert [i.incident_id for i in incidents.list_incidents(run_id)] == [0, 1, 2]
    assert [i.incident_id for i in incidents.list_incidents(run_id, IncidentState.OPEN)] == [0, 2]
    assert incidents.list_incidents(run_id, IncidentState.RESOLVED) == []


def test_incident_ids_are_scoped_by_run(session: Session, incidents: IncidentRepository) -> None:
    run_id = session.info["run_id"]
    other = models.Run(camera_id=session.scalar(select(models.Camera.id)), source="other.mp4")
    session.add(other)
    session.flush()
    session.add(
        models.TrackedEntity(run_id=other.id, entity_id=0, first_seen_frame=0, last_seen_frame=1)
    )
    session.flush()
    incidents.save_incident(run_id, OPEN)
    incidents.save_incident(other.id, NOTIFIED)  # same incident_id 0 in another run
    assert incidents.get_incident(run_id, 0) == OPEN
    assert incidents.get_incident(other.id, 0) == NOTIFIED


# ---------------------------------------------------------------------------
# Trigger-event correlation
# ---------------------------------------------------------------------------


def test_trigger_event_is_recorded_and_kept(
    session: Session, incidents: IncidentRepository
) -> None:
    run_id = session.info["run_id"]
    event_id = zone_event(session)
    row_id = incidents.save_incident(run_id, OPEN, trigger_event_id=event_id)
    assert trigger_of(session, row_id) == event_id
    incidents.save_incident(run_id, NOTIFIED)  # later saves need not repeat it
    assert trigger_of(session, row_id) == event_id
    incidents.save_incident(
        run_id, RESPONDED, trigger_event_id=event_id
    )  # repeating the same id is fine
    assert trigger_of(session, row_id) == event_id


def test_trigger_event_can_be_attached_after_the_fact(
    session: Session, incidents: IncidentRepository
) -> None:
    run_id = session.info["run_id"]
    row_id = incidents.save_incident(run_id, OPEN)
    assert trigger_of(session, row_id) is None
    event_id = zone_event(session)
    incidents.save_incident(
        run_id, OPEN, trigger_event_id=event_id
    )  # identical incident, new metadata
    assert trigger_of(session, row_id) == event_id


def test_trigger_event_cannot_change(session: Session, incidents: IncidentRepository) -> None:
    run_id = session.info["run_id"]
    first = zone_event(session)
    second = SqlAlchemyEventRepository(session).save_event(
        run_id, Event(EventType.ZONE_INTRUSION, (0,), EventStatus.OPEN, 4, None, "press")
    )
    row_id = incidents.save_incident(run_id, OPEN, trigger_event_id=first)
    with pytest.raises(PersistenceError, match="already correlated"):
        incidents.save_incident(run_id, NOTIFIED, trigger_event_id=second)
    assert trigger_of(session, row_id) == first
    assert (
        incidents.get_incident(run_id, 0) == OPEN
    )  # the advance in the failed call did not persist


def test_trigger_event_must_exist(session: Session, incidents: IncidentRepository) -> None:
    with pytest.raises(PersistenceError, match="does not exist"):
        incidents.save_incident(session.info["run_id"], OPEN, trigger_event_id=987654)
    assert row_count(session) == 0


def test_trigger_event_must_be_from_the_same_run(
    session: Session, incidents: IncidentRepository
) -> None:
    other = models.Run(camera_id=session.scalar(select(models.Camera.id)), source="other.mp4")
    session.add(other)
    session.flush()
    session.add(
        models.TrackedEntity(run_id=other.id, entity_id=0, first_seen_frame=0, last_seen_frame=1)
    )
    session.flush()
    foreign = zone_event(session, run_id=other.id)
    with pytest.raises(PersistenceError, match="belongs to run"):
        incidents.save_incident(session.info["run_id"], OPEN, trigger_event_id=foreign)


def test_trigger_event_must_match_type_and_involve_the_entity(
    session: Session, incidents: IncidentRepository
) -> None:
    run_id = session.info["run_id"]
    proximity = SqlAlchemyEventRepository(session).save_event(
        run_id, Event(EventType.PROXIMITY_HAZARD, (0, 1), EventStatus.OPEN, 3, None, None)
    )
    with pytest.raises(PersistenceError, match="PROXIMITY_HAZARD"):
        incidents.save_incident(
            run_id, OPEN, trigger_event_id=proximity
        )  # incident says ZONE_INTRUSION
    wrong_entity = zone_event(session, entity=2)
    with pytest.raises(PersistenceError, match="does not involve entity 0"):
        incidents.save_incident(run_id, OPEN, trigger_event_id=wrong_entity)
    assert row_count(session) == 0
    # a proximity incident may be about either entity of the pair
    incidents.save_incident(
        run_id,
        make(IncidentState.OPEN, entity_id=1, triggering=EventType.PROXIMITY_HAZARD),
        trigger_event_id=proximity,
    )
    assert row_count(session) == 1
