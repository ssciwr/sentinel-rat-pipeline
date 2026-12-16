"""Tests for the daily analysis scheduler."""

import runpy
import sys
import threading
from datetime import date, datetime, time
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest
from dashboard.db.data_model import (
    AnalysisDay,
    Base,
    Camera,
    DailyAnalysisResult,
    Event,
    ImageCapture,
    MLModel,
    ObjectDetection,
    SpeciesClassification,
    Taxonomy,
)
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session

from sentinel_rat_pipeline import config, daily_analysis, health
from sentinel_rat_pipeline.config import Settings

TZ = "Europe/Berlin"


def _local(day: date, hour: int) -> datetime:
    return datetime.combine(day, time(hour), tzinfo=ZoneInfo(TZ))


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (_local(date(2026, 10, 1), 10), _local(date(2026, 10, 2), 0)),
        (_local(date(2026, 10, 1), 0), _local(date(2026, 10, 2), 0)),
    ],
)
def test_next_run_is_the_next_midnight(now: datetime, expected: datetime) -> None:
    assert daily_analysis.next_run(now, time(0, 0)) == expected


def test_next_run_later_today() -> None:
    now = _local(date(2026, 10, 1), 0)
    assert daily_analysis.next_run(now, time(1, 30)) == datetime(
        2026, 10, 1, 1, 30, tzinfo=ZoneInfo(TZ)
    )


def test_run_scheduler_catches_up_then_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    run_pending = MagicMock()
    monkeypatch.setattr(daily_analysis, "run_pending", run_pending)
    stop = threading.Event()
    stop.set()

    daily_analysis.run_scheduler(MagicMock(), TZ, time(0, 0), stop)

    run_pending.assert_called_once()


class _RecordingStop:
    """Stop event that records the wait timeout and stops after `waits` waits."""

    def __init__(self, waits: int = 1) -> None:
        self.timeouts: list[float] = []
        self.waits = waits

    def wait(self, timeout: float) -> bool:
        self.timeouts.append(timeout)
        return len(self.timeouts) >= self.waits


def _freeze_now(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return now.astimezone(tz)

    monkeypatch.setattr(daily_analysis, "datetime", FrozenDatetime)


@pytest.mark.parametrize(
    ("now", "expected_hours"),
    [
        # clocks go forward at 02:00 on 2026-03-29: noon to 03:00 is 14 real hours
        (datetime(2026, 3, 28, 12, 0, tzinfo=ZoneInfo("Europe/Amsterdam")), 14),
        # clocks go back at 03:00 on 2026-10-25: noon to 03:00 is 16 real hours
        (datetime(2026, 10, 24, 12, 0, tzinfo=ZoneInfo("Europe/Amsterdam")), 16),
    ],
)
def test_run_scheduler_waits_real_time_across_dst(
    monkeypatch: pytest.MonkeyPatch, now: datetime, expected_hours: int
) -> None:
    monkeypatch.setattr(daily_analysis, "run_pending", MagicMock())
    _freeze_now(monkeypatch, now)
    stop = _RecordingStop()

    daily_analysis.run_scheduler(MagicMock(), "Europe/Amsterdam", time(3, 0), stop)

    assert stop.timeouts == [expected_hours * 3600]


def test_run_scheduler_survives_run_pending_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_pending = MagicMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr(daily_analysis, "run_pending", run_pending)
    stop = _RecordingStop(waits=2)

    daily_analysis.run_scheduler(MagicMock(), TZ, time(0, 0), stop)

    # the catch-up run and the first scheduled run both failed, yet it kept going
    assert run_pending.call_count == 2
    assert len(stop.timeouts) == 2


class _HealthRecordingStop(_RecordingStop):
    """Stop event that also records whether the health file exists while waiting."""

    def __init__(self, health_file: Path, waits: int = 1) -> None:
        super().__init__(waits)
        self.health_file = health_file
        self.healthy: list[bool] = []

    def wait(self, timeout: float) -> bool:
        self.healthy.append(self.health_file.exists())
        return super().wait(timeout)


@pytest.mark.parametrize(
    ("run_pending", "healthy"),
    [
        (MagicMock(return_value=True), True),
        (MagicMock(return_value=False), False),  # a day failed
        (MagicMock(side_effect=RuntimeError("boom")), False),
    ],
)
def test_run_scheduler_is_healthy_while_the_last_run_succeeded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run_pending, healthy: bool
) -> None:
    health_file = tmp_path / "healthy"
    health_file.touch()  # left over from before a restart of the container
    monkeypatch.setattr(health, "settings", Settings(health_file=health_file))
    monkeypatch.setattr(daily_analysis, "run_pending", run_pending)
    stop = _HealthRecordingStop(health_file)

    daily_analysis.run_scheduler(MagicMock(), TZ, time(0, 0), stop)

    assert stop.healthy == [healthy]
    assert not health_file.exists()  # stopped


def test_run_scheduler_recovers_health_after_a_failed_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    health_file = tmp_path / "healthy"
    monkeypatch.setattr(health, "settings", Settings(health_file=health_file))
    monkeypatch.setattr(
        daily_analysis, "run_pending", MagicMock(side_effect=[False, True])
    )
    stop = _HealthRecordingStop(health_file, waits=2)

    daily_analysis.run_scheduler(MagicMock(), TZ, time(0, 0), stop)

    assert stop.healthy == [False, True]


def test_run_day_reports_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    crud = MagicMock()
    crud.compute_daily_results.side_effect = ValueError("unrecognized detection model")
    monkeypatch.setattr(daily_analysis, "daily_analysis_result_crud", crud)
    monkeypatch.setattr(daily_analysis, "Session", MagicMock())

    assert daily_analysis.run_day(MagicMock(), date(2026, 10, 1), TZ) is False


@pytest.mark.parametrize("recompute", [False, True])
def test_run_day_passes_configured_thresholds(
    monkeypatch: pytest.MonkeyPatch, recompute: bool
) -> None:
    crud = MagicMock()
    crud.compute_daily_results.return_value = []
    monkeypatch.setattr(daily_analysis, "daily_analysis_result_crud", crud)
    monkeypatch.setattr(daily_analysis, "Session", MagicMock())
    monkeypatch.setattr(
        daily_analysis,
        "settings",
        Settings(det_conf_threshold=0.4, clas_conf_threshold=0.6),
    )

    assert daily_analysis.run_day(
        MagicMock(), date(2026, 10, 1), TZ, recompute=recompute
    )

    kwargs = crud.compute_daily_results.call_args.kwargs
    assert kwargs == {
        "recompute": recompute,
        "det_threshold": 0.4,
        "clas_threshold": 0.6,
    }


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, MagicMock]:
    monkeypatch.setattr(
        daily_analysis, "settings", Settings(database_url="postgresql://fake/db")
    )
    monkeypatch.setattr(daily_analysis, "create_engine", MagicMock())
    run_day = MagicMock(return_value=True)
    run_pending = MagicMock(return_value=True)
    monkeypatch.setattr(daily_analysis, "run_day", run_day)
    monkeypatch.setattr(daily_analysis, "run_pending", run_pending)
    return run_day, run_pending


def test_main_date_runs_one_day(cli) -> None:
    run_day, run_pending = cli

    assert daily_analysis.main(["--date", "2026-10-01", "--recompute"]) == 0

    run_day.assert_called_once()
    assert run_day.call_args.args[1:] == (date(2026, 10, 1), TZ)
    assert run_day.call_args.kwargs == {"recompute": True}
    run_pending.assert_not_called()


@pytest.mark.parametrize(("succeeded", "exit_code"), [(True, 0), (False, 1)])
def test_main_recompute_all(
    cli, monkeypatch: pytest.MonkeyPatch, succeeded: bool, exit_code: int
) -> None:
    run_day, run_pending = cli
    run_recompute_all = MagicMock(return_value=succeeded)
    monkeypatch.setattr(daily_analysis, "run_recompute_all", run_recompute_all)

    assert daily_analysis.main(["--recompute-all"]) == exit_code

    run_recompute_all.assert_called_once()
    assert run_recompute_all.call_args.args[1:] == (TZ,)
    run_day.assert_not_called()
    run_pending.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["--recompute-all", "--once"],
        ["--recompute-all", "--date", "2026-10-01"],
        ["--recompute-all", "--recompute"],
    ],
)
def test_main_recompute_all_excludes_other_modes(cli, args: list[str]) -> None:
    with pytest.raises(SystemExit):
        daily_analysis.main(args)


def test_run_recompute_all_passes_configured_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    crud = MagicMock()
    crud.recompute_all.return_value = MagicMock(recomputed=[], skipped=[])
    monkeypatch.setattr(daily_analysis, "daily_analysis_result_crud", crud)
    monkeypatch.setattr(daily_analysis, "Session", MagicMock())
    monkeypatch.setattr(
        daily_analysis,
        "settings",
        Settings(det_conf_threshold=0.4, clas_conf_threshold=0.6),
    )
    today = date(2026, 10, 2)

    assert daily_analysis.run_recompute_all(MagicMock(), TZ, today=today) is True

    assert crud.recompute_all.call_args.args[1:] == (today, TZ)
    assert crud.recompute_all.call_args.kwargs == {
        "det_threshold": 0.4,
        "clas_threshold": 0.6,
    }


def test_run_recompute_all_logs_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    crud = MagicMock()
    crud.recompute_all.side_effect = ValueError("database is gone")
    monkeypatch.setattr(daily_analysis, "daily_analysis_result_crud", crud)
    monkeypatch.setattr(daily_analysis, "Session", MagicMock())

    assert daily_analysis.run_recompute_all(MagicMock(), TZ) is False


def test_main_once_runs_pending_days(cli) -> None:
    run_day, run_pending = cli
    run_pending.return_value = False

    assert daily_analysis.main(["--once"]) == 1

    run_pending.assert_called_once()
    run_day.assert_not_called()


def test_main_recompute_requires_date(cli) -> None:
    with pytest.raises(SystemExit):
        daily_analysis.main(["--once", "--recompute"])


def test_main_refuses_an_analysis_time_other_than_the_dashboards(
    cli, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, run_pending = cli
    monkeypatch.setattr(
        daily_analysis,
        "settings",
        Settings(database_url="postgresql://fake/db", analysis_time=time(6, 0)),
    )

    assert daily_analysis.main(["--once"]) == 1

    run_pending.assert_not_called()


@pytest.mark.parametrize(
    "setting", ["event_gap_seconds", "single_image_event_length_seconds"]
)
def test_main_refuses_event_settings_other_than_the_dashboards(
    cli, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    _, run_pending = cli
    monkeypatch.setattr(
        daily_analysis,
        "settings",
        Settings(database_url="postgresql://fake/db", **{setting: 5}),
    )

    assert daily_analysis.main(["--once"]) == 1

    run_pending.assert_not_called()


def test_main_requires_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daily_analysis, "settings", Settings(database_url=""))

    assert daily_analysis.main(["--once"]) == 1


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        # before noon, the day that started at noon yesterday is still running
        (_local(date(2026, 10, 2), 11), date(2026, 10, 1)),
        (_local(date(2026, 10, 2), 12), date(2026, 10, 2)),
        (_local(date(2026, 10, 2), 23), date(2026, 10, 2)),
    ],
)
def test_run_pending_aggregates_days_before_the_current_day(
    monkeypatch: pytest.MonkeyPatch, now: datetime, expected: date
) -> None:
    crud = MagicMock()
    crud.pending_days.return_value = []
    monkeypatch.setattr(daily_analysis, "daily_analysis_result_crud", crud)
    monkeypatch.setattr(daily_analysis, "Session", MagicMock())
    _freeze_now(monkeypatch, now)

    assert daily_analysis.run_pending(MagicMock(), TZ) is True

    assert crud.pending_days.call_args.kwargs == {"before": expected, "tz": TZ}


def test_run_pending_reports_failed_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    crud = MagicMock()
    crud.pending_days.side_effect = ValueError("database is gone")
    monkeypatch.setattr(daily_analysis, "daily_analysis_result_crud", crud)
    monkeypatch.setattr(daily_analysis, "Session", MagicMock())
    run_day = MagicMock()
    monkeypatch.setattr(daily_analysis, "run_day", run_day)

    assert daily_analysis.run_pending(MagicMock(), TZ, today=date(2026, 10, 2)) is False

    run_day.assert_not_called()


def test_main_without_mode_runs_scheduler_until_sigterm(
    cli, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_day, run_pending = cli
    run_scheduler = MagicMock()
    monkeypatch.setattr(daily_analysis, "run_scheduler", run_scheduler)
    signal_mock = MagicMock()
    monkeypatch.setattr(daily_analysis.signal, "signal", signal_mock)

    assert daily_analysis.main([]) == 0

    run_scheduler.assert_called_once()
    _, tz, at, stop = run_scheduler.call_args.args
    assert (tz, at) == (TZ, time(12, 0))
    run_day.assert_not_called()
    run_pending.assert_not_called()

    # `docker stop` sends SIGTERM, whose handler stops the scheduler
    signum, handler = signal_mock.call_args.args
    assert signum == daily_analysis.signal.SIGTERM
    assert not stop.is_set()
    handler(signum, None)
    assert stop.is_set()


def test_module_exits_with_the_code_of_main(monkeypatch: pytest.MonkeyPatch) -> None:
    # run as `python -m`, without DATABASE_URL, so main returns 1 before any work
    monkeypatch.setattr(config, "settings", Settings(database_url=""))
    monkeypatch.setattr(sys, "argv", ["daily_analysis", "--once"])
    # executed fresh, as in `python -m`, not on top of the imported module
    monkeypatch.delitem(sys.modules, daily_analysis.__name__)

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module(daily_analysis.__name__, run_name="__main__")

    assert exit_info.value.code == 1


# --- integration test against a real PostGIS database ---


@pytest.fixture(scope="module")
def engine():
    testcontainers = pytest.importorskip("testcontainers.community.postgres")
    try:
        container = testcontainers.PostgresContainer(
            "postgis/postgis:17-3.5", driver="psycopg"
        )
        container.start()
    except Exception as exc:
        pytest.skip(f"Docker not available: {exc}")

    engine = create_engine(container.get_connection_url())
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()
    container.stop()


def _add_image(session: Session, captured_at: datetime, path: str) -> None:
    camera = session.scalar(select(Camera))
    rat = session.scalar(select(Taxonomy))
    det_model, clas_model = session.scalars(select(MLModel).order_by(MLModel.id))
    image = ImageCapture(
        camera=camera,
        image_path=path,
        location="SRID=4326;POINT(80.6 7.3)",
        captured_at=captured_at,
    )
    detection = ObjectDetection(
        image_capture=image,
        ml_model=det_model,
        confidence=0.9,
        bbox={},
        detected_class="animal",
    )
    session.add(
        SpeciesClassification(
            object_detection=detection,
            taxonomy=rat,
            ml_model=clas_model,
            confidence=0.8,
        )
    )


def test_run_pending_aggregates_past_days_once(engine) -> None:
    yesterday, today = date(2026, 10, 1), date(2026, 10, 2)
    with Session(engine) as session, session.begin():
        session.add_all(
            [
                Camera(name="CAM01", location="SRID=4326;POINT(80.6 7.3)"),
                Taxonomy(genus="Rattus", species="rattus"),
                MLModel(name="megadetector", task="detection"),
                MLModel(name="rodent-classifier", task="classification"),
            ]
        )
    with Session(engine) as session, session.begin():
        _add_image(session, _local(yesterday, 20), "CAM01_a.jpg")
        # after midnight, still the night of yesterday
        _add_image(session, _local(today, 3), "CAM01_c.jpg")
        _add_image(session, _local(today, 20), "CAM01_b.jpg")

    assert daily_analysis.run_pending(engine, TZ, today=today) is True
    # nothing left to aggregate before today
    assert daily_analysis.run_pending(engine, TZ, today=today) is True

    with Session(engine) as session:
        # the two images of the night are 7 hours apart, so they are two events
        rows = session.scalars(select(DailyAnalysisResult)).all()
        assert [(row.analysis_day.start_time, row.event_count) for row in rows] == [
            (_local(yesterday, 12), 2)
        ]
        events = session.scalars(select(Event).order_by(Event.start_time)).all()
        assert [(event.start_time, event.max_n) for event in events] == [
            (_local(yesterday, 20), 1),
            (_local(today, 3), 1),
        ]
        analyzed = dict(
            session.execute(
                select(ImageCapture.image_path, ImageCapture.analyzed_at.is_not(None))
            ).all()
        )
        assert analyzed == {
            "CAM01_a.jpg": True,
            "CAM01_b.jpg": False,
            "CAM01_c.jpg": True,
        }


def _seed(engine) -> None:
    with Session(engine) as session, session.begin():
        session.execute(
            text(
                "TRUNCATE camera, taxonomy, ml_model, image_capture, analysis_day, "
                "event, daily_analysis_result RESTART IDENTITY CASCADE"
            )
        )
        session.add_all(
            [
                Camera(name="CAM01", location="SRID=4326;POINT(80.6 7.3)"),
                Taxonomy(genus="Rattus", species="rattus"),
                MLModel(name="megadetector", task="detection"),
                MLModel(name="rodent-classifier", task="classification"),
            ]
        )


def _use_thresholds(monkeypatch: pytest.MonkeyPatch, clas_threshold: float) -> None:
    monkeypatch.setattr(
        daily_analysis, "settings", Settings(clas_conf_threshold=clas_threshold)
    )


def _rows(engine) -> list[tuple[int, float]]:
    """(event_count, clas_threshold of its analysis day) of the result rows."""
    with Session(engine) as session:
        return [
            (row.event_count, row.analysis_day.clas_threshold)
            for row in session.scalars(select(DailyAnalysisResult))
        ]


def _day_thresholds(engine) -> list[float]:
    """clas_threshold of the analysis days, also of those without events."""
    with Session(engine) as session:
        return list(session.scalars(select(AnalysisDay.clas_threshold)))


def test_run_recompute_all_applies_new_thresholds(
    engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    yesterday, today = date(2026, 10, 1), date(2026, 10, 2)
    _seed(engine)
    with Session(engine) as session, session.begin():
        _add_image(
            session, _local(yesterday, 20), "CAM01_a.jpg"
        )  # classification confidence 0.8

    _use_thresholds(monkeypatch, 0.5)
    assert daily_analysis.run_pending(engine, TZ, today=today) is True
    assert _rows(engine) == [(1, 0.5)]

    # a higher threshold filters the result out, a lower one brings it back
    _use_thresholds(monkeypatch, 0.9)
    assert daily_analysis.run_recompute_all(engine, TZ, today=today) is True
    assert _rows(engine) == []
    # the day is still analyzed, without events
    assert _day_thresholds(engine) == [0.9]

    _use_thresholds(monkeypatch, 0.3)
    assert daily_analysis.run_recompute_all(engine, TZ, today=today) is True
    assert _rows(engine) == [(1, 0.3)]


def test_run_recompute_all_keeps_results_of_deleted_images(
    engine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    yesterday, today = date(2026, 10, 1), date(2026, 10, 2)
    _seed(engine)
    with Session(engine) as session, session.begin():
        _add_image(session, _local(yesterday, 20), "CAM01_a.jpg")
        _add_image(session, _local(yesterday, 21), "CAM01_b.jpg")

    _use_thresholds(monkeypatch, 0.5)
    assert daily_analysis.run_pending(engine, TZ, today=today) is True
    with Session(engine) as session, session.begin():
        session.delete(
            session.scalar(
                select(ImageCapture).where(ImageCapture.image_path == "CAM01_a.jpg")
            )
        )

    _use_thresholds(monkeypatch, 0.3)
    # a skipped camera and day is not a failure
    assert daily_analysis.run_recompute_all(engine, TZ, today=today) is True

    # the two images an hour apart are two events, which the day keeps
    assert _rows(engine) == [(2, 0.5)]
    assert "some of its images were deleted" in caplog.text
