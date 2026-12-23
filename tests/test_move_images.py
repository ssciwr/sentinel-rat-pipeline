"""Tests for moving analyzed images to the processed folder."""

import os
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from dashboard.db.data_model import Camera, ImageCapture
from sqlalchemy import Engine, delete
from sqlalchemy.orm import Session

from sentinel_rat_pipeline import move_images
from sentinel_rat_pipeline.config import Settings
from sentinel_rat_pipeline.move_images import DayToMove, days_to_move, move_image

TZ = "Europe/Berlin"
LOCATION = "SRID=4326;POINT(80.6 7.3)"
CUTOFF = datetime(2026, 12, 1, 12, tzinfo=UTC)
CONTENT = b"image content"


@pytest.fixture
def engine(engine: Engine) -> Iterator[Engine]:
    """The database of conftest.py, emptied after each test."""
    yield engine
    with Session(engine) as session, session.begin():
        session.execute(delete(ImageCapture))
        session.execute(delete(Camera))


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    watch, processed = tmp_path / "watch", tmp_path / "processed"
    watch.mkdir()
    processed.mkdir()
    monkeypatch.setattr(
        move_images,
        "settings",
        Settings(watch_folder=str(watch), processed_folder=str(processed)),
    )
    return watch, processed


def _add_camera(session: Session, name: str) -> int:
    camera = Camera(name=name, location=LOCATION)
    session.add(camera)
    session.flush()
    return camera.id


def _add_image(
    session: Session,
    camera_id: int,
    path: str,
    captured_at: datetime = datetime(2026, 11, 1, 20, tzinfo=UTC),
    analyzed_at: datetime | None = CUTOFF,
    file_status: str = "in_watch_folder",
) -> int:
    image = ImageCapture(
        camera_id=camera_id,
        image_path=path,
        location=LOCATION,
        captured_at=captured_at,
        analyzed_at=analyzed_at,
        file_status=file_status,
    )
    session.add(image)
    session.flush()
    return image.id


def _write(folder: Path, path: str) -> Path:
    file = folder / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(CONTENT)
    return file


def _files(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def test_days_to_move_splits_days_at_analysis_time(engine) -> None:
    berlin = ZoneInfo(TZ)
    with Session(engine) as session, session.begin():
        cam = _add_camera(session, "cam01")
        before_noon = _add_image(
            session, cam, "a.jpg", datetime(2026, 11, 2, 11, 59, tzinfo=berlin)
        )
        evening = _add_image(
            session, cam, "b.jpg", datetime(2026, 11, 1, 20, tzinfo=berlin)
        )
        noon = _add_image(
            session, cam, "c.jpg", datetime(2026, 11, 2, 12, tzinfo=berlin)
        )

        assert days_to_move(session, CUTOFF, TZ) == [
            DayToMove(date(2026, 11, 1), cam, [evening, before_noon]),
            DayToMove(date(2026, 11, 2), cam, [noon]),
        ]


@pytest.mark.parametrize("analyzed_at", [None, CUTOFF + timedelta(seconds=1)])
def test_days_to_move_one_image_holds_back_the_day_of_its_camera(
    engine, analyzed_at: datetime | None
) -> None:
    with Session(engine) as session, session.begin():
        cam1, cam2 = _add_camera(session, "cam01"), _add_camera(session, "cam02")
        _add_image(session, cam1, "cam01/a.jpg")
        _add_image(session, cam1, "cam01/late.jpg", analyzed_at=analyzed_at)
        other = _add_image(session, cam2, "cam02/a.jpg")

        assert days_to_move(session, CUTOFF, TZ) == [
            DayToMove(date(2026, 11, 1), cam2, [other])
        ]


def test_days_to_move_ignores_images_not_in_the_watch_folder(engine) -> None:
    with Session(engine) as session, session.begin():
        cam = _add_camera(session, "cam01")
        _add_image(session, cam, "moved.jpg", file_status="moved")
        # not analyzed, but gone: doesn't hold back the day
        _add_image(session, cam, "missing.jpg", analyzed_at=None, file_status="missing")
        image = _add_image(session, cam, "a.jpg")

        assert days_to_move(session, CUTOFF, TZ) == [
            DayToMove(date(2026, 11, 1), cam, [image])
        ]


@pytest.mark.parametrize("path", ["cam01/a.jpg", "cam01/2026-11/a.jpg", "a.jpg"])
def test_move_image_keeps_the_folder_structure(engine, folders, path: str) -> None:
    watch, processed = folders
    source = _write(watch, path)
    os.utime(source, (1_000_000, 1_000_000))
    with Session(engine) as session, session.begin():
        image_id = _add_image(session, _add_camera(session, "cam01"), path)

    with Session(engine) as session:
        assert move_image(session, image_id, CUTOFF)

    assert _files(watch) == []
    assert _files(processed) == [path]
    assert (processed / path).read_bytes() == CONTENT
    assert (processed / path).stat().st_mtime == 1_000_000
    with Session(engine) as session:
        image = session.get(ImageCapture, image_id)
        assert image.file_status == "moved"
        assert image.stored_path == str(processed / path)
        assert image.image_path == path


@pytest.mark.parametrize(
    ("analyzed_at", "file_status"),
    [
        (None, "in_watch_folder"),
        (CUTOFF + timedelta(seconds=1), "in_watch_folder"),
        (CUTOFF, "missing"),
    ],
)
def test_move_image_checks_the_image_again(
    engine, folders, analyzed_at: datetime | None, file_status: str
) -> None:
    watch, processed = folders
    _write(watch, "a.jpg")
    with Session(engine) as session, session.begin():
        cam = _add_camera(session, "cam01")
        image_id = _add_image(
            session, cam, "a.jpg", analyzed_at=analyzed_at, file_status=file_status
        )

    with Session(engine) as session:
        assert not move_image(session, image_id, CUTOFF)

    assert _files(watch) == ["a.jpg"]
    assert _files(processed) == []


def _fail(*args, **kwargs):
    raise OSError("failed")


@pytest.mark.parametrize("step", ["copy", "verify", "database"])
def test_move_image_keeps_the_original_if_a_step_fails(
    engine, folders, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    watch, processed = folders
    _write(watch, "a.jpg")
    with Session(engine) as session, session.begin():
        image_id = _add_image(session, _add_camera(session, "cam01"), "a.jpg")
    if step == "copy":
        monkeypatch.setattr(move_images.shutil, "copy2", _fail)
    elif step == "verify":
        monkeypatch.setattr(move_images.filecmp, "cmp", lambda *a, **k: False)
    else:
        monkeypatch.setattr(move_images.image_crud, "mark_image_as_moved", _fail)

    with Session(engine) as session, pytest.raises(OSError):
        move_image(session, image_id, CUTOFF)

    assert _files(watch) == ["a.jpg"]
    # no partial copy is left; a complete one is only there if the database failed
    assert _files(processed) == (["a.jpg"] if step == "database" else [])
    with Session(engine) as session:
        assert session.get(ImageCapture, image_id).file_status == "in_watch_folder"


def test_move_image_never_overwrites_a_file(engine, folders) -> None:
    watch, processed = folders
    _write(watch, "a.jpg")
    (processed / "a.jpg").write_bytes(b"other image")
    with Session(engine) as session, session.begin():
        image_id = _add_image(session, _add_camera(session, "cam01"), "a.jpg")

    with Session(engine) as session, pytest.raises(FileExistsError):
        move_image(session, image_id, CUTOFF)

    assert _files(watch) == ["a.jpg"]
    assert (processed / "a.jpg").read_bytes() == b"other image"


@pytest.mark.parametrize("path", ["/data/images/a.jpg", "../a.jpg"])
def test_move_image_rejects_paths_outside_the_watch_folder(
    engine, folders, path: str
) -> None:
    with Session(engine) as session, session.begin():
        image_id = _add_image(session, _add_camera(session, "cam01"), path)

    with Session(engine) as session, pytest.raises(ValueError, match="outside"):
        move_image(session, image_id, CUTOFF)
