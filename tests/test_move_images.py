"""Tests for moving analyzed images to the processed folder."""

import os
import runpy
import signal
import sys
import threading
from collections.abc import Iterator
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest
from dashboard.db.data_model import Camera, ImageCapture
from sqlalchemy import Engine, create_engine, delete
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from sentinel_rat_pipeline import config, health, move_images
from sentinel_rat_pipeline.config import Settings
from sentinel_rat_pipeline.move_images import (
    DayToMove,
    days_to_move,
    main,
    move_image,
    next_monthly_run,
    run_move,
    run_scheduler,
    setup_errors,
)

TZ = "Europe/Berlin"
LOCATION = "SRID=4326;POINT(80.6 7.3)"
CUTOFF = datetime(2026, 12, 1, 12, tzinfo=UTC)
CONTENT = b"image content"
# run_move at this time moves images analyzed at or before CUTOFF
NOW = CUTOFF + timedelta(days=45)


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


def test_move_image_works_if_the_owner_cannot_be_changed(
    engine, folders, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    watch, processed = folders
    owner = _write(watch, "cam01/a.jpg").stat()
    with Session(engine) as session, session.begin():
        image_id = _add_image(session, _add_camera(session, "cam01"), "cam01/a.jpg")
    changed = []

    def not_permitted(path: Path, uid: int, gid: int) -> None:
        changed.append((path, uid, gid))
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(move_images.os, "chown", not_permitted)
    caplog.set_level("DEBUG", logger=move_images.logger.name)

    with Session(engine) as session:
        assert move_image(session, image_id, CUTOFF)

    assert _files(watch) == []
    assert _files(processed) == ["cam01/a.jpg"]
    # tried for the new sub-folder and the copy, with the owner of the original
    targets = [processed / "cam01", processed / "cam01/.a.jpg.part"]
    assert changed == [(path, owner.st_uid, owner.st_gid) for path in targets]
    for path in targets:
        assert f"Could not change the owner of {path}" in caplog.text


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


def _status(engine, image_id: int) -> tuple[str, str | None]:
    with Session(engine) as session:
        image = session.get(ImageCapture, image_id)
        return image.file_status, image.stored_path


def test_run_move_moves_only_days_that_are_due(engine, folders) -> None:
    watch, processed = folders
    paths = ["cam01/a.jpg", "cam01/b.jpg", "cam02/a.jpg", "cam02/late.jpg"]
    for path in paths:
        _write(watch, path)
    with Session(engine) as session, session.begin():
        cam1, cam2 = _add_camera(session, "cam01"), _add_camera(session, "cam02")
        for path in paths[:2]:
            _add_image(session, cam1, path)
        _add_image(session, cam2, paths[2])
        _add_image(session, cam2, paths[3], analyzed_at=CUTOFF + timedelta(days=1))

    assert run_move(engine, TZ, now=NOW) is True
    assert _files(processed) == paths[:2]
    assert _files(watch) == paths[2:]

    # the late image is old enough one day later
    assert run_move(engine, TZ, now=NOW + timedelta(days=1)) is True
    assert _files(processed) == paths
    assert _files(watch) == []


def test_run_move_continues_after_a_failed_image(
    engine, folders, caplog: pytest.LogCaptureFixture
) -> None:
    watch, processed = folders
    for path in ("a.jpg", "b.jpg", "c.jpg"):
        _write(watch, path)
    (processed / "b.jpg").write_bytes(b"other image")
    with Session(engine) as session, session.begin():
        cam = _add_camera(session, "cam01")
        ids = [_add_image(session, cam, f"{name}.jpg") for name in "abc"]

    assert run_move(engine, TZ, now=NOW) is False

    assert _files(watch) == ["b.jpg"]
    assert (processed / "b.jpg").read_bytes() == b"other image"
    assert [_status(engine, i)[0] for i in ids] == ["moved", "in_watch_folder", "moved"]
    assert "already exists and is different" in caplog.text


def test_run_move_reuses_the_copy_if_the_database_update_failed(
    engine, folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch, processed = folders
    _write(watch, "a.jpg")
    with Session(engine) as session, session.begin():
        image_id = _add_image(session, _add_camera(session, "cam01"), "a.jpg")
    with monkeypatch.context() as patch:
        patch.setattr(move_images.image_crud, "mark_image_as_moved", _fail)
        assert run_move(engine, TZ, now=NOW) is False
    assert _files(watch) == _files(processed) == ["a.jpg"]

    assert run_move(engine, TZ, now=NOW) is True

    assert _files(watch) == []
    assert _files(processed) == ["a.jpg"]
    assert _status(engine, image_id) == ("moved", str(processed / "a.jpg"))


def test_run_move_removes_the_original_left_by_an_interrupted_run(
    engine, folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch, processed = folders
    _write(watch, "cam01/a.jpg")
    with Session(engine) as session, session.begin():
        image_id = _add_image(session, _add_camera(session, "cam01"), "cam01/a.jpg")
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", _fail)
        assert run_move(engine, TZ, now=NOW) is False
        # the original can still not be removed
        assert run_move(engine, TZ, now=NOW) is False
    assert _status(engine, image_id)[0] == "moved"
    assert _files(watch) == ["cam01/a.jpg"]

    assert run_move(engine, TZ, now=NOW) is True

    assert _files(watch) == []
    assert (processed / "cam01/a.jpg").read_bytes() == CONTENT


@pytest.mark.parametrize("stored", [None, b"other image"])
def test_run_move_keeps_an_original_that_differs_from_the_stored_copy(
    engine, folders, caplog: pytest.LogCaptureFixture, stored: bytes | None
) -> None:
    watch, processed = folders
    _write(watch, "a.jpg")
    if stored is not None:
        (processed / "a.jpg").write_bytes(stored)
    with Session(engine) as session, session.begin():
        cam = _add_camera(session, "cam01")
        image_id = _add_image(session, cam, "a.jpg", file_status="moved")
        session.get(ImageCapture, image_id).stored_path = str(processed / "a.jpg")

    # trying again would not help, so it is not a failure
    assert run_move(engine, TZ, now=NOW) is True

    assert (watch / "a.jpg").read_bytes() == CONTENT
    assert "missing or different" in caplog.text


def test_run_move_skips_an_image_whose_file_is_not_found(
    engine, folders, caplog: pytest.LogCaptureFixture
) -> None:
    _, processed = folders
    with Session(engine) as session, session.begin():
        image_id = _add_image(session, _add_camera(session, "cam01"), "cam01/a.jpg")

    assert run_move(engine, TZ, now=NOW) is True

    assert list(processed.iterdir()) == []
    assert _status(engine, image_id) == ("in_watch_folder", None)
    assert "the file is not found" in caplog.text


def test_run_move_stops_if_the_database_is_not_available(folders) -> None:
    watch, _ = folders
    _write(watch, "a.jpg")
    offline = create_engine("postgresql+psycopg://user:pass@127.0.0.1:1/db")

    assert run_move(offline, TZ, now=NOW) is False
    assert _files(watch) == ["a.jpg"]


def test_run_move_stops_if_the_database_fails_during_the_run(
    engine, folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def disconnected(session, image_id, analyzed_before):
        calls.append(image_id)
        raise OperationalError("statement", {}, Exception("connection lost"))

    monkeypatch.setattr(move_images, "move_image", disconnected)
    with Session(engine) as session, session.begin():
        cam = _add_camera(session, "cam01")
        ids = [_add_image(session, cam, f"{name}.jpg") for name in "ab"]

    assert run_move(engine, TZ, now=NOW) is False
    assert calls == ids[:1]


def _use_folders(
    monkeypatch: pytest.MonkeyPatch, watch: Path, processed: Path, **kwargs
) -> None:
    monkeypatch.setattr(
        move_images,
        "settings",
        Settings(watch_folder=str(watch), processed_folder=str(processed), **kwargs),
    )


def test_setup_errors_accepts_separate_folders(folders) -> None:
    watch, processed = folders
    (watch / "cam01").mkdir()
    (processed / "cam01").mkdir()

    assert setup_errors() == []


@pytest.mark.parametrize("missing", ["watch", "processed"])
def test_setup_errors_reports_a_missing_folder(folders, missing: str) -> None:
    folder = dict(zip(("watch", "processed"), folders, strict=True))[missing]
    folder.rmdir()

    assert setup_errors() == [
        f"The {missing} folder does not exist or is not a directory: {folder}"
    ]
    # it is not created: the images would end up in the container, not on the host
    assert not folder.exists()


@pytest.mark.parametrize(
    ("watch", "processed"),
    [("a", "a"), ("a", "a/processed"), ("a", "a/b/processed"), ("a/watch", "a")],
)
def test_setup_errors_rejects_nested_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watch: str, processed: str
) -> None:
    for path in (watch, processed):
        (tmp_path / path).mkdir(parents=True, exist_ok=True)
    _use_folders(monkeypatch, tmp_path / watch, tmp_path / processed)

    (error,) = setup_errors()
    assert "inside each other" in error


def test_setup_errors_finds_nested_folders_with_unrelated_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # like two Docker mounts: the path of the processed folder hides where it is
    (tmp_path / "watch/processed").mkdir(parents=True)
    (tmp_path / "mount").symlink_to(tmp_path / "watch/processed")
    _use_folders(monkeypatch, tmp_path / "watch", tmp_path / "mount")

    (error,) = setup_errors()
    assert "inside each other" in error


def test_setup_errors_reports_another_analysis_time(
    folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_folders(monkeypatch, *folders, analysis_time=time(6, 0))

    (error,) = setup_errors()
    assert "ANALYSIS_TIME is 06:00:00 here but 12:00:00" in error


def _berlin(*args: int) -> datetime:
    return datetime(*args, tzinfo=ZoneInfo(TZ))


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        # later this month, later this day, exactly now, next month, next year
        (_berlin(2026, 11, 1, 9), _berlin(2026, 11, 15, 13)),
        (_berlin(2026, 11, 15, 12, 59), _berlin(2026, 11, 15, 13)),
        (_berlin(2026, 11, 15, 13), _berlin(2026, 12, 15, 13)),
        (_berlin(2027, 1, 31, 9), _berlin(2027, 2, 15, 13)),
        (_berlin(2026, 12, 23, 9), _berlin(2027, 1, 15, 13)),
    ],
)
def test_next_monthly_run(now: datetime, expected: datetime) -> None:
    assert next_monthly_run(now, 15, time(13, 0)) == expected


class _Clock:
    """Clock and stop event: waiting only advances the clock, until `end`."""

    def __init__(self, now: datetime, end: datetime) -> None:
        self.now, self.end = now, end

    def wait(self, timeout: float) -> bool:
        self.now += timedelta(seconds=timeout)
        return self.now >= self.end


def _run_scheduler(
    monkeypatch: pytest.MonkeyPatch, start: datetime, end: datetime, results: list[bool]
) -> list[tuple[datetime, bool]]:
    """Run the scheduler from start to end. Return the time of each run, and whether
    the service was healthy before it."""

    # in UTC, so that waiting takes real time when the clocks change
    clock = _Clock(start.astimezone(UTC), end.astimezone(UTC))

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.now.astimezone(tz)

    monkeypatch.setattr(move_images, "datetime", FakeDatetime)
    healthy: list[bool] = []
    monkeypatch.setattr(move_images, "report_healthy", healthy.append)
    runs = []

    def fake_run_move(engine, tz) -> bool:
        runs.append((clock.now.astimezone(ZoneInfo(TZ)), healthy[-1]))
        return results.pop(0)

    monkeypatch.setattr(move_images, "run_move", fake_run_move)
    run_scheduler(MagicMock(), TZ, 15, time(13, 0), clock)
    assert healthy[-1] is False  # stopped
    return runs


def test_run_scheduler_runs_monthly_also_when_the_clocks_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the clocks change on 28 March 2027; nothing runs at the start
    runs = _run_scheduler(
        monkeypatch, _berlin(2027, 2, 20, 9), _berlin(2027, 5, 1), [True, True]
    )

    assert runs == [
        (_berlin(2027, 3, 15, 13), True),
        (_berlin(2027, 4, 15, 13), True),
    ]


def test_run_scheduler_tries_a_failed_run_again_two_weeks_later(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    runs = _run_scheduler(
        monkeypatch,
        _berlin(2026, 11, 1),
        _berlin(2027, 1, 20),
        [False, False, False, True, True],  # whether each run succeeded
    )

    assert runs == [
        (_berlin(2026, 11, 15, 13), True),  # healthy status before the run
        (_berlin(2026, 11, 29, 13), False),
        (_berlin(2026, 12, 13, 13), False),
        # the monthly run comes before the next retry
        (_berlin(2026, 12, 15, 13), False),
        (_berlin(2027, 1, 15, 13), True),
    ]
    assert "trying again at 2026-11-29T13:00:00+01:00" in caplog.text


def test_main_once_moves_the_images_that_are_due(
    engine, folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch, processed = folders
    url = engine.url.render_as_string(hide_password=False)
    _use_folders(monkeypatch, watch, processed, database_url=url)
    now = datetime.now(UTC)
    with Session(engine) as session, session.begin():
        cam = _add_camera(session, "cam01")
        for name, days in (("due", 46), ("recent", 44)):
            _write(watch, f"cam01/{name}.jpg")
            moment = now - timedelta(days=days)
            _add_image(session, cam, f"cam01/{name}.jpg", moment, moment)

    assert main(["--once"]) == 0
    assert _files(processed) == ["cam01/due.jpg"]
    assert _files(watch) == ["cam01/recent.jpg"]


def test_main_once_returns_1_if_the_run_failed(
    folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_folders(monkeypatch, *folders, database_url="postgresql+psycopg://db/x")
    monkeypatch.setattr(move_images, "run_move", lambda *args: False)

    assert main(["--once"]) == 1


def test_main_does_not_start_with_setup_errors(
    folders,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    watch, _ = folders
    _use_folders(monkeypatch, watch, watch, database_url="postgresql+psycopg://db/x")
    health_file = tmp_path / "healthy"
    health_file.touch()  # from before a restart of the container
    monkeypatch.setattr(health, "settings", Settings(health_file=health_file))
    scheduler = MagicMock()
    monkeypatch.setattr(move_images, "run_scheduler", scheduler)

    assert main([]) == 1

    scheduler.assert_not_called()
    assert not health_file.exists()
    assert "inside each other" in caplog.text


def test_main_runs_the_scheduler_until_sigterm(
    folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_folders(
        monkeypatch,
        *folders,
        database_url="postgresql+psycopg://db/x",
        move_images_day=3,
        move_images_time=time(4, 0),
    )
    scheduler, signal_mock = MagicMock(), MagicMock()
    monkeypatch.setattr(move_images, "run_scheduler", scheduler)
    monkeypatch.setattr(move_images.signal, "signal", signal_mock)

    assert main([]) == 0

    _, tz, day, at, stop = scheduler.call_args.args
    assert (tz, day, at) == (TZ, 3, time(4, 0))
    assert isinstance(stop, threading.Event)
    signum, handler = signal_mock.call_args.args
    assert signum == signal.SIGTERM
    handler(signum, None)
    assert stop.is_set()


def test_module_exits_with_the_code_of_main(monkeypatch: pytest.MonkeyPatch) -> None:
    # run as `python -m`, without DATABASE_URL, so main returns 1 before any work
    monkeypatch.setattr(config, "settings", Settings(database_url=""))
    monkeypatch.setattr(sys, "argv", ["move_images", "--once"])
    monkeypatch.delitem(sys.modules, move_images.__name__)

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module(move_images.__name__, run_name="__main__")

    assert exit_info.value.code == 1
