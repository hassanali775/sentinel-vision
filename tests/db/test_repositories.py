"""Repository behaviour against a real PostgreSQL (skipped without SENTINEL_TEST_DATABASE_URL).

The ``session`` fixture pre-creates a run and tracked entities 0, 1 and 2
(frames 0..100). Tests that exercise entity creation use ids 5 and above.
"""

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sentinel_vision.db import models
from sentinel_vision.db.errors import PersistenceError
from sentinel_vision.db.ports import IncidentRepository, ObservationRepository, EventRepository
from sentinel_vision.db.repositories import (
    SqlAlchemyEventRepository, 
    SqlAlchemyIncidentRepository, 
    SqlAlchemyObservationRepository
)
from sentinel_vision.data.contracts import BoundingBox
from sentinel_vision.events.event import Event, EventStatus, EventType
from sentinel_vision.state.entity import EntityObservation, EntityState

BOX = BoundingBox(x_min=0.0, y_min=0.0, x_max=10.0, y_max=10.0)


def obs(entity_id: int, frame_id: int, state: EntityState = EntityState.VISIBLE) -> EntityObservation:
    return EntityObservation(
        entity_id=entity_id,
        state=state,
        bounding_box=None if state is EntityState.LOST else BOX,
        class_label="person",
        frame_id=frame_id,
    )


def entity_range(session: Session, run_id: int, entity_id: int) -> tuple[int, int] | None:
    row = session.execute(
        select(models.TrackedEntity.first_seen_frame, models.TrackedEntity.last_seen_frame).where(
            models.TrackedEntity.run_id == run_id, models.TrackedEntity.entity_id == entity_id
        )
    ).one_or_none()
    return None if row is None else (row[0], row[1])


def count(session: Session, model: type) -> int:
    return int(session.scalar(select(func.count()).select_from(model)) or 0)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


@pytest.fixture()
def observations(session: Session) -> ObservationRepository:
    return SqlAlchemyObservationRepository(session)


@pytest.fixture()
def events(session: Session) -> EventRepository:
    return SqlAlchemyEventRepository(session)


def test_add_observations_creates_entity_rows_with_frame_range(
    session: Session, observations: ObservationRepository
) -> None:
    run_id = session.info["run_id"]
    observations.add_observations(
        run_id, [obs(5, 9), obs(5, 3), obs(6, 4), obs(5, 6, EntityState.OCCLUDED)]
    )
    assert entity_range(session, run_id, 5) == (3, 9)
    assert entity_range(session, run_id, 6) == (4, 4)


def test_add_observations_extends_existing_range_both_ways(
    session: Session, observations: ObservationRepository
) -> None:
    run_id = session.info["run_id"]
    observations.add_observations(run_id, [obs(5, 10), obs(5, 20)])
    observations.add_observations(run_id, [obs(5, 5), obs(5, 30)])
    assert entity_range(session, run_id, 5) == (5, 30)
    observations.add_observations(run_id, [obs(5, 15)])  # inside the range: unchanged
    assert entity_range(session, run_id, 5) == (5, 30)


def test_round_trip_every_state_in_frame_order(
    session: Session, observations: ObservationRepository
) -> None:
    run_id = session.info["run_id"]
    states = list(EntityState)
    batch = [obs(5, 10 + i, state) for i, state in enumerate(states)]
    observations.add_observations(run_id, list(reversed(batch)))  # insertion order must not matter
    session.expire_all()
    assert observations.list_observations(run_id, 5) == batch


def test_list_frame_orders_by_entity(session: Session, observations: ObservationRepository) -> None:
    run_id = session.info["run_id"]
    observations.add_observations(run_id, [obs(6, 4), obs(5, 4), obs(5, 5)])
    assert observations.list_frame(run_id, 4) == [obs(5, 4), obs(6, 4)]


def test_empty_batch_is_a_noop(session: Session, observations: ObservationRepository) -> None:
    observations.add_observations(session.info["run_id"], [])
    assert count(session, models.EntityObservation) == 0


def test_duplicate_within_batch_is_rejected_before_any_write(
    session: Session, observations: ObservationRepository
) -> None:
    run_id = session.info["run_id"]
    with pytest.raises(PersistenceError, match="entity_id=5, frame_id=3"):
        observations.add_observations(run_id, [obs(5, 3), obs(6, 4), obs(5, 3)])
    assert count(session, models.EntityObservation) == 0
    assert entity_range(session, run_id, 5) is None


def test_duplicate_against_stored_rolls_back_the_whole_batch(
    session: Session, observations: ObservationRepository
) -> None:
    run_id = session.info["run_id"]
    observations.add_observations(run_id, [obs(5, 10), obs(5, 12)])
    with pytest.raises(PersistenceError):
        # frame 20 is new but frame 12 is stored: nothing from this batch may persist
        observations.add_observations(run_id, [obs(5, 20), obs(5, 12), obs(7, 1)])
    assert [o.frame_id for o in observations.list_observations(run_id, 5)] == [10, 12]
    assert entity_range(session, run_id, 5) == (10, 12)  # range not extended by the failed batch
    assert entity_range(session, run_id, 7) is None
    # the session survives and earlier work is intact
    observations.add_observations(run_id, [obs(5, 13)])
    assert entity_range(session, run_id, 5) == (10, 13)


def test_observations_are_scoped_by_run(session: Session, observations: ObservationRepository) -> None:
    run_id = session.info["run_id"]
    other_run = models.Run(camera_id=session.scalar(select(models.Camera.id)), source="other.mp4")
    session.add(other_run)
    session.flush()
    observations.add_observations(run_id, [obs(5, 1)])
    observations.add_observations(other_run.id, [obs(5, 1)])  # same entity and frame ids, different run
    assert len(observations.list_observations(run_id, 5)) == 1
    assert len(observations.list_observations(other_run.id, 5)) == 1


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def proximity(status: EventStatus, opened: int = 3, closed: int | None = None, ids: tuple[int, int] = (0, 1)) -> Event:
    return Event(EventType.PROXIMITY_HAZARD, ids, status, opened, closed, None)


def intrusion(zone: str, status: EventStatus = EventStatus.OPEN, closed: int | None = None, entity: int = 0) -> Event:
    return Event(EventType.ZONE_INTRUSION, (entity,), status, 3, closed, zone)


def test_open_then_close_updates_the_same_row(session: Session, events: EventRepository) -> None:
    run_id = session.info["run_id"]
    opened_id = events.save_event(run_id, proximity(EventStatus.OPEN))
    closed = proximity(EventStatus.CLOSED, closed=9)
    closed_id = events.save_event(run_id, closed)
    assert closed_id == opened_id
    assert count(session, models.Event) == 1
    assert events.list_events(run_id) == [closed]


def test_saves_are_idempotent(session: Session, events: EventRepository) -> None:
    run_id = session.info["run_id"]
    first = events.save_event(run_id, proximity(EventStatus.OPEN))
    assert events.save_event(run_id, proximity(EventStatus.OPEN)) == first
    closed = proximity(EventStatus.CLOSED, closed=9)
    events.save_event(run_id, closed)
    assert events.save_event(run_id, closed) == first
    assert count(session, models.Event) == 1


def test_event_may_first_arrive_already_closed(session: Session, events: EventRepository) -> None:
    run_id = session.info["run_id"]
    closed = proximity(EventStatus.CLOSED, closed=9)
    events.save_event(run_id, closed)
    assert events.list_events(run_id, EventStatus.CLOSED) == [closed]
    assert events.list_events(run_id, EventStatus.OPEN) == []


def test_closed_event_cannot_be_reopened_or_reclosed(session: Session, events: EventRepository) -> None:
    run_id = session.info["run_id"]
    closed = proximity(EventStatus.CLOSED, closed=9)
    events.save_event(run_id, closed)
    with pytest.raises(PersistenceError, match="illegal transition"):
        events.save_event(run_id, proximity(EventStatus.OPEN))
    with pytest.raises(PersistenceError, match="illegal transition"):
        events.save_event(run_id, proximity(EventStatus.CLOSED, closed=12))
    assert events.list_events(run_id) == [closed]  # stored event untouched


def test_same_entities_on_another_open_frame_is_a_different_event(
    session: Session, events: EventRepository
) -> None:
    run_id = session.info["run_id"]
    a = events.save_event(run_id, proximity(EventStatus.OPEN, opened=3))
    b = events.save_event(run_id, proximity(EventStatus.OPEN, opened=8))
    assert a != b
    assert [e.opened_frame_id for e in events.list_events(run_id)] == [3, 8]


def test_zone_is_part_of_event_identity(session: Session, events: EventRepository) -> None:
    run_id = session.info["run_id"]
    a = events.save_event(run_id, intrusion("gate"))
    b = events.save_event(run_id, intrusion("press"))
    assert a != b
    events.save_event(run_id, intrusion("gate", EventStatus.CLOSED, closed=7))
    stored = {e.zone_name: e.status for e in events.list_events(run_id)}
    assert stored == {"gate": EventStatus.CLOSED, "press": EventStatus.OPEN}


def test_event_for_unknown_entity_is_rejected_and_session_survives(
    session: Session, events: EventRepository
) -> None:
    run_id = session.info["run_id"]
    with pytest.raises(PersistenceError):
        events.save_event(run_id, intrusion("gate", entity=42))  # entity 42 has no observations yet
    assert count(session, models.Event) == 0
    events.save_event(run_id, intrusion("gate", entity=2))  # session still usable
    assert count(session, models.Event) == 1


def test_events_are_scoped_by_run(session: Session, events: EventRepository) -> None:
    run_id = session.info["run_id"]
    events.save_event(run_id, proximity(EventStatus.OPEN))
    assert events.list_events(run_id + 1000) == []