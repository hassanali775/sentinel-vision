"""Fixtures for persistence tests.

DB-backed tests need a real PostgreSQL (CHECK, regex and index behaviour differ
from SQLite) and are skipped unless SENTINEL_TEST_DATABASE_URL is set, e.g.
    postgresql+psycopg2://user:pass@localhost:5432/sentinel_test
The schema is dropped and recreated per test session: point it at a scratch
database, never the real one.
"""

import os
from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from sentinel_vision.db import models

ENTITY_IDS = (0, 1, 2)


@pytest.fixture(scope="session")
def engine() -> Iterator[Engine]:
    url = os.environ.get("SENTINEL_TEST_DATABASE_URL")
    if not url:
        pytest.skip("SENTINEL_TEST_DATABASE_URL not set")
    eng = create_engine(url)
    models.Base.metadata.drop_all(eng)
    models.Base.metadata.create_all(eng)
    yield eng
    models.Base.metadata.drop_all(eng)
    eng.dispose()


@pytest.fixture()
def session(engine: Engine) -> Iterator[Session]:
    """A session inside an outer transaction that is always rolled back."""
    connection = engine.connect()
    outer = connection.begin()
    sess = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        camera = models.Camera(name="test-cam")
        sess.add(camera)
        sess.flush()
        run = models.Run(camera_id=camera.id, source="test.mp4")
        sess.add(run)
        sess.flush()
        for entity_id in ENTITY_IDS:
            sess.add(
                models.TrackedEntity(
                    run_id=run.id,
                    entity_id=entity_id,
                    first_seen_frame=0,
                    last_seen_frame=100,
                )
            )
        sess.flush()
        sess.info["run_id"] = run.id
        yield sess
    finally:
        sess.close()
        outer.rollback()
        connection.close()


def db_accepts(session: Session, row: object) -> bool:
    """True if the database accepts ``row``; the attempt is always rolled back."""
    from sqlalchemy.exc import IntegrityError

    savepoint = session.begin_nested()
    try:
        session.add(row)
        session.flush()
        accepted = True
    except IntegrityError:
        accepted = False
    savepoint.rollback()
    return accepted
