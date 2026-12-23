"""EntityObservation mapper, round-trip and parity tests (ADR-0013 section 4).

The database constraints for observations are INFERRED from the tracker's usage
and ADR-0006 (box is None exactly when LOST; a present box is strictly ordered).
If the parity test fails against the real contract, the contract wins: fix the
constraint in db/models.py, not the test.
"""

import itertools
from typing import Any

import pytest
from sqlalchemy.orm import Session

from sentinel_vision.data.contracts import BoundingBox
from sentinel_vision.db import mappers, models
from sentinel_vision.state.entity import EntityObservation, EntityState

from .conftest import db_accepts

# (x_min, y_min, x_max, y_max) or None. Includes inverted and degenerate boxes.
BOXES = (
    None,
    (0.0, 0.0, 10.0, 10.0),
    (1.5, 2.25, 100.125, 50.0),
    (10.0, 0.0, 0.0, 10.0),  # x inverted
    (0.0, 10.0, 10.0, 0.0),  # y inverted
    (5.0, 0.0, 5.0, 10.0),  # zero width
)


def _build(fields: dict[str, Any]) -> EntityObservation:
    coords = fields["box"]
    return EntityObservation(
        entity_id=fields["entity_id"],
        state=fields["state"],
        bounding_box=None
        if coords is None
        else BoundingBox(x_min=coords[0], y_min=coords[1], x_max=coords[2], y_max=coords[3]),
        class_label="person",
        frame_id=fields["frame_id"],
    )


def _accepts(fields: dict[str, Any]) -> bool:
    try:
        _build(fields)
    except ValueError:
        return False
    return True


def _cases() -> list[dict[str, Any]]:
    return [
        {"state": state, "box": box, "frame_id": frame_id, "entity_id": entity_id}
        for state, box, frame_id, entity_id in itertools.product(
            EntityState, BOXES, (-1, 0, 7), (0, 1, -1)
        )
    ]


def _row(run_id: int, f: dict[str, Any]) -> models.EntityObservation:
    c = f["box"] or (None, None, None, None)
    return models.EntityObservation(
        run_id=run_id,
        entity_id=f["entity_id"],
        frame_id=f["frame_id"],
        state=f["state"].name,
        class_label="person",
        x_min=c[0],
        y_min=c[1],
        x_max=c[2],
        y_max=c[3],
    )


def test_lost_observation_maps_to_null_box() -> None:
    obs = EntityObservation(
        entity_id=1, state=EntityState.LOST, bounding_box=None, class_label="person", frame_id=9
    )
    row = mappers.observation_to_row(obs, run_id=3)
    assert (row.x_min, row.y_min, row.x_max, row.y_max) == (None, None, None, None)
    assert row.state == "LOST"
    assert mappers.observation_from_row(row) == obs


def test_visible_observation_maps_box_columns() -> None:
    box = BoundingBox(x_min=1.0, y_min=2.0, x_max=3.0, y_max=4.0)
    obs = EntityObservation(
        entity_id=2, state=EntityState.VISIBLE, bounding_box=box, class_label="person", frame_id=4
    )
    row = mappers.observation_to_row(obs, run_id=3)
    assert (row.x_min, row.y_min, row.x_max, row.y_max) == (1.0, 2.0, 3.0, 4.0)
    assert mappers.observation_from_row(row) == obs


def test_row_with_unknown_state_raises_mapping_error() -> None:
    row = models.EntityObservation(
        id=5,
        run_id=1,
        entity_id=0,
        frame_id=1,
        state="VANISHED",
        class_label="person",
        x_min=0.0,
        y_min=0.0,
        x_max=1.0,
        y_max=1.0,
    )
    with pytest.raises(mappers.MappingError, match="entity_observations row id=5"):
        mappers.observation_from_row(row)


def test_lost_row_that_carries_a_box_raises_mapping_error() -> None:
    row = models.EntityObservation(
        id=6,
        run_id=1,
        entity_id=0,
        frame_id=1,
        state="LOST",
        class_label="person",
        x_min=0.0,
        y_min=0.0,
        x_max=1.0,
        y_max=1.0,
    )
    with pytest.raises(mappers.MappingError):
        mappers.observation_from_row(row)


def test_partly_null_box_raises_mapping_error() -> None:
    row = models.EntityObservation(
        id=7,
        run_id=1,
        entity_id=0,
        frame_id=1,
        state="VISIBLE",
        class_label="person",
        x_min=0.0,
        y_min=None,
        x_max=1.0,
        y_max=1.0,
    )
    with pytest.raises(mappers.MappingError, match="partly NULL"):
        mappers.observation_from_row(row)


def test_observation_constraint_parity(session: Session) -> None:
    run_id = session.info["run_id"]
    cases = _cases()
    mismatches = [
        (f, _accepts(f), db_accepts(session, _row(run_id, f)))
        for f in cases
        if _accepts(f) != db_accepts(session, _row(run_id, f))
    ]
    assert len(cases) > 200
    assert not mismatches, mismatches[:5]


def test_observation_round_trip(session: Session) -> None:
    run_id = session.info["run_id"]
    originals = []
    seen = set()
    for f in _cases():
        combo = (f["state"], f["box"])
        if f["frame_id"] < 0 or f["entity_id"] < 0 or combo in seen:
            continue
        if not _accepts(f):
            continue
        seen.add(combo)
        # unique frame per observation: the table allows one row per (entity, frame)
        originals.append(_build({**f, "frame_id": len(originals), "entity_id": 0}))
    assert {o.state for o in originals} == set(EntityState)  # every state is exercised
    rows = [mappers.observation_to_row(o, run_id) for o in originals]
    session.add_all(rows)
    session.flush()
    ids = [r.id for r in rows]
    session.expire_all()
    for original, row_id in zip(originals, ids, strict='True'):
        loaded = session.get(models.EntityObservation, row_id)
        assert loaded is not None
        assert mappers.observation_from_row(loaded) == original