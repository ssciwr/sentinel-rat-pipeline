"""Daily analysis of the stored detections.

Groups the detections of the images of each past day into events, per camera,
detection model and species, using ``compute_daily_results`` of the
sentinel-rat-dashboard data model. It writes the ``analysis_day`` (one row per camera
and day), ``event`` and ``daily_analysis_result`` (the events of a day summarized,
per detection model and species) tables. Images of a species at most
EVENT_GAP_SECONDS apart belong to the same event.

A day runs from ANALYSIS_TIME (by default noon) on its date to ANALYSIS_TIME on the
next date (in ANALYSIS_TZ), so that a whole night falls into one day (see
``day_bounds`` of sentinel-rat-dashboard).

Run the scheduler, which aggregates every day at ANALYSIS_TIME (in ANALYSIS_TZ), when
a day ends, all past days that have images not aggregated yet::

    python -m sentinel_rat_pipeline.daily_analysis

Or run it once and exit, e.g. with ``docker run``::

    python -m sentinel_rat_pipeline.daily_analysis --once
    python -m sentinel_rat_pipeline.daily_analysis --date 2026-10-01 [--recompute]

Or rebuild all past days, e.g. after DET_CONF_THRESHOLD, CLAS_CONF_THRESHOLD,
EVENT_GAP_SECONDS or SINGLE_IMAGE_EVENT_LENGTH_SECONDS changed::

    python -m sentinel_rat_pipeline.daily_analysis --recompute-all
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from dashboard.db.analysis_result import DAY_START, daily_analysis_result_crud, day_of
from dashboard.db.event import EVENT_GAP, SINGLE_IMAGE_EVENT_LENGTH
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from sentinel_rat_pipeline.config import settings
from sentinel_rat_pipeline.health import report_healthy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_day(engine: Engine, day: date, tz: str, recompute: bool = False) -> bool:
    """Aggregate one day. Return False if it failed."""
    try:
        with Session(engine) as session:
            rows = daily_analysis_result_crud.compute_daily_results(
                session,
                day,
                tz,
                recompute=recompute,
                det_threshold=settings.det_conf_threshold,
                clas_threshold=settings.clas_conf_threshold,
            )
            logger.info("Daily analysis of %s: %s result row(s)", day, len(rows))
    except Exception:
        logger.exception("Daily analysis of %s failed", day)
        return False
    return True


def current_day(tz: str) -> date:
    """Return the day (from ANALYSIS_TIME to ANALYSIS_TIME in tz) that is running
    now, which can't be aggregated yet. Before ANALYSIS_TIME, it is the day of
    yesterday's date."""
    return day_of(datetime.now(UTC), tz)


def run_pending(engine: Engine, tz: str, today: date | None = None) -> bool:
    """Aggregate every day before today (the current day, see current_day) that has
    images not aggregated yet, e.g. the day that ended last, days missed while not
    running, or days with late images. Return False if a day failed."""
    today = today or current_day(tz)
    try:
        with Session(engine) as session:
            days = daily_analysis_result_crud.pending_days(session, before=today, tz=tz)
    except Exception:
        logger.exception("Could not look up the days to aggregate")
        return False

    if not days:
        logger.info("Daily analysis: no days to aggregate")
    # aggregate every day, even if an earlier one failed
    results = [run_day(engine, day, tz) for day in days]
    return all(results)


def run_recompute_all(engine: Engine, tz: str, today: date | None = None) -> bool:
    """Rebuild the results of every day before today (the current day, see
    current_day) with the configured thresholds. Return False if it failed. A camera
    and day that was skipped, since some of its images were deleted, keeps its
    results and is not a failure."""
    today = today or current_day(tz)
    try:
        with Session(engine) as session:
            result = daily_analysis_result_crud.recompute_all(
                session,
                today,
                tz,
                det_threshold=settings.det_conf_threshold,
                clas_threshold=settings.clas_conf_threshold,
            )
    except Exception:
        logger.exception("Recomputing the daily analysis failed")
        return False

    logger.info(
        "Recomputed the daily analysis of %s camera(s) and day(s), skipped %s",
        len(result.recomputed),
        len(result.skipped),
    )
    for day, camera_id in result.skipped:
        logger.warning(
            "Daily analysis of %s for camera %s keeps its results and thresholds, "
            "since some of its images were deleted",
            day,
            camera_id,
        )
    return True


def next_run(now: datetime, at: time) -> datetime:
    """Return the first time `at` after `now`, in the timezone of `now`."""
    run = datetime.combine(now.date(), at, tzinfo=now.tzinfo)
    if run <= now:
        run = datetime.combine(now.date() + timedelta(days=1), at, tzinfo=now.tzinfo)
    return run


def run_scheduler(
    engine: Engine, tz: str, at: time, stop: threading.Event | None = None
) -> None:
    """Catch up on pending days, then aggregate every day at `at` (in tz)
    until `stop` is set."""
    stop = stop or threading.Event()
    zone = ZoneInfo(tz)

    def run_pending_safely() -> None:
        # an unexpected error must not kill the scheduler; retry at the next run
        try:
            ok = run_pending(engine, tz)
        except Exception:
            logger.exception("Daily analysis run failed")
            ok = False
        # healthy while the last run succeeded, so a failing run shows up in
        # `docker ps`, not only in the logs
        report_healthy(ok)

    # not healthy before the first run, also after a restart of the container,
    # which keeps the health file of the previous run
    report_healthy(False)
    run_pending_safely()
    while True:
        now = datetime.now(zone)
        run = next_run(now, at)
        logger.info("Next daily analysis at %s", run.isoformat())
        # compare timestamps: subtracting datetimes of the same zone ignores a
        # DST change between them, which would make the wait an hour off
        if stop.wait(run.timestamp() - now.timestamp()):
            logger.info("Daily analysis scheduler stopped")
            report_healthy(False)
            return
        run_pending_safely()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sentinel_rat_pipeline.daily_analysis",
        description=(
            "Aggregate the stored detections per day. Without options, run the "
            "scheduler, which aggregates every day at ANALYSIS_TIME."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once",
        action="store_true",
        help="aggregate all past days with images not aggregated yet, then exit",
    )
    mode.add_argument(
        "--date",
        type=date.fromisoformat,
        help=(
            "aggregate one day (YYYY-MM-DD: from ANALYSIS_TIME on that date to "
            "ANALYSIS_TIME on the next date, in ANALYSIS_TZ), then exit"
        ),
    )
    mode.add_argument(
        "--recompute-all",
        action="store_true",
        help="rebuild all past days with the configured thresholds, then exit",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="with --date: rebuild the day from all its images",
    )
    args = parser.parse_args(argv)
    if args.recompute and args.date is None:
        parser.error("--recompute requires --date")

    if not settings.database_url:
        logger.error("DATABASE_URL is not set")
        return 1

    # pre-ping replaces pooled connections that died between the daily runs,
    # e.g. after a DB restart, instead of failing the run
    engine = create_engine(settings.database_url, pool_pre_ping=True)
    tz = settings.analysis_tz
    # the dashboard reads ANALYSIS_TIME itself; both must see the same value
    if settings.analysis_time != DAY_START:
        logger.error(
            "ANALYSIS_TIME is %s here but %s in sentinel-rat-dashboard",
            settings.analysis_time,
            DAY_START,
        )
        return 1
    # the same for the event settings
    for name, here, dashboard in (
        ("EVENT_GAP_SECONDS", settings.event_gap_seconds, EVENT_GAP),
        (
            "SINGLE_IMAGE_EVENT_LENGTH_SECONDS",
            settings.single_image_event_length_seconds,
            SINGLE_IMAGE_EVENT_LENGTH,
        ),
    ):
        if timedelta(seconds=here) != dashboard:
            logger.error(
                "%s is %s here but %s in sentinel-rat-dashboard",
                name,
                here,
                dashboard.total_seconds(),
            )
            return 1
    logger.info(
        "Daily analysis in timezone %s, days start at %s, events with gaps up to %s",
        tz,
        DAY_START.isoformat("minutes"),
        EVENT_GAP,
    )

    if args.date is not None:
        return 0 if run_day(engine, args.date, tz, recompute=args.recompute) else 1
    if args.once:
        return 0 if run_pending(engine, tz) else 1
    if args.recompute_all:
        return 0 if run_recompute_all(engine, tz) else 1

    # stop cleanly on `docker stop`
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    run_scheduler(engine, tz, settings.analysis_time, stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
