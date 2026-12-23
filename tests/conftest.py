"""Fixtures shared by the tests: a PostGIS database in a Docker container."""

from collections.abc import Iterator
from uuid import uuid4

import pytest
from dashboard.db.data_model import Base
from sqlalchemy import Engine, create_engine, make_url, text


@pytest.fixture(scope="session")
def postgis_url() -> Iterator[str]:
    """URL of a PostGIS server, started once for all tests. Tests that need it are
    skipped if Docker is not available."""

    testcontainers = pytest.importorskip("testcontainers.community.postgres")
    try:
        container = testcontainers.PostgresContainer(
            "postgis/postgis:17-3.5", driver="psycopg"
        )
        container.start()
    except Exception as exc:
        pytest.skip(f"Docker not available: {exc}")
    yield container.get_connection_url()
    container.stop()


@pytest.fixture(scope="module")
def engine(postgis_url: str) -> Iterator[Engine]:
    """Engine of an empty database with all tables. Each test file gets its own
    database, so the files don't see each other's data."""

    name = f"test_{uuid4().hex}"
    # CREATE DATABASE can't run in a transaction
    server = create_engine(postgis_url, isolation_level="AUTOCOMMIT")
    with server.connect() as connection:
        connection.execute(text(f"CREATE DATABASE {name}"))
    server.dispose()

    engine = create_engine(make_url(postgis_url).set(database=name))
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()
