"""Entrypoint for the Sentinel Rat Pipeline."""

from __future__ import annotations

import logging

from pathlib import Path

from sqlalchemy.exc import InterfaceError, OperationalError

from sentinel_rat_pipeline.config import settings
from sentinel_rat_pipeline.scripts.persist_results import (
    delete_result,
    existing_image_paths,
    persist_results,
    restore_missing_images,
)
from sentinel_rat_pipeline.scripts.run_analysis import (
    ModelError,
    run_analysis_remote,
)
from sentinel_rat_pipeline.scripts.watch_inputs import start_watch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def on_new_images(image_paths: list[str]) -> list[str]:
    """Analyze a batch of newly detected images and persist each result.

    Convert the container-internal paths to paths relative to the host's
    watch folder before passing them downstream so the stored ``image_path``
    matches what an operator sees on the host filesystem. Batches larger than
    ``settings.max_batch_size`` are split and sent to the ML service in chunks.
    Images outside the watch folder are skipped.

    Return the images to try again later: those not analyzed because the ML service
    was not available, and those not stored because the database was not ready
    """
    # host-relative path -> container path, which is where the file is read
    file_paths = {
        host_path: image_path
        for image_path in image_paths
        if (host_path := _host_path(image_path)) is not None
    }
    host_paths = list(file_paths)

    logger.info("*** on_new_images callback entered: %s image(s) ***", len(host_paths))
    size = settings.max_batch_size
    retry: list[str] = []
    for start in range(0, len(host_paths), size):
        try:
            retry += _analyze_and_persist(host_paths[start : start + size], file_paths)
        except Exception as exc:
            # the next chunks would fail as well, or, after a timeout, reach the service
            # while it is still working on this one
            retry += host_paths[start:]
            logger.error("Analysis failed, %s image(s) left: %s", len(retry), exc)
            break
    return [file_paths[host_path] for host_path in retry]


def _analyze_and_persist(
    host_paths: list[str], file_paths: dict[str, str]
) -> list[str]:
    """Send one chunk to the ML service and persist each of its results. Return the
    images that could not be stored because the database was not available."""
    try:
        results = run_analysis_remote(host_paths)
    except ModelError as exc:
        if len(host_paths) == 1:
            logger.error("Skipping %s: %s", host_paths[0], exc)
            return []
        # find the image the model fails on, so that the others are stored
        logger.warning("%s, analyzing them in two halves", exc)
        half = len(host_paths) // 2
        return _analyze_and_persist(host_paths[:half], file_paths) + (
            _analyze_and_persist(host_paths[half:], file_paths)
        )
    logger.info("Analysis results: %s", results)

    retry = []
    results_by_path = {result.get("image_path"): result for result in results}
    for host_path in host_paths:
        result = results_by_path.get(host_path)
        if result is None:
            logger.error("ML service returned no result for %s", host_path)
            continue
        # one transaction per image, so a failing image doesn't drop the batch
        try:
            persist_results(host_path, result, file_path=file_paths[host_path])
            logger.info("Persisted result for %s", host_path)
        except (OperationalError, InterfaceError) as exc:
            logger.error("Database not available for %s: %s", host_path, exc)
            retry.append(host_path)
        except Exception as exc:
            logger.error("Persistence failed for %s: %s", host_path, exc)
    return retry


def _host_path(image_path: str) -> str | None:
    """Host-relative path of an image, or None if it is outside the watch
    folder (then it has no camera folder and is skipped)."""
    try:
        return _to_host_relative(image_path)
    except ValueError:
        logger.error(
            "Skipping %s: outside the watch folder %s",
            image_path,
            settings.watch_folder,
        )
        return None


def _unprocessed_images(image_paths: list[str]) -> list[str]:
    """Drop images that are already stored in the database or that are
    outside the watch folder. Stored images marked missing are back, so they
    are restored."""
    host_paths = {
        image_path: host_path
        for image_path in image_paths
        if (host_path := _host_path(image_path)) is not None
    }
    stored = existing_image_paths(list(host_paths.values()))
    if stored:
        logger.info("Skipping %s image(s) already in the database", len(stored))
        restore_missing_images(sorted(stored))
    return [path for path, host in host_paths.items() if host not in stored]


def _to_host_relative(container_path: str) -> str:
    """Strip the container watch folder prefix to yield a host-relative path."""
    from pathlib import PurePosixPath

    watch = PurePosixPath(settings.watch_folder)
    path = PurePosixPath(container_path)
    try:
        return str(path.relative_to(watch))
    except ValueError:
        # the watcher reports paths under the resolved watch folder
        return str(path.relative_to(Path(settings.watch_folder).resolve()))


def on_image_deleted(image_path: str) -> None:
    logger.info("*** on_image_deleted callback entered: %s ***", image_path)
    host_relative = _to_host_relative(image_path)
    try:
        delete_result(host_relative)
        logger.info("Delete issued for %s", host_relative)
    except Exception as exc:
        logger.error("Delete failed for %s: %s", host_relative, exc)


def main() -> None:
    logger.info("Starting Sentinel Rat Pipeline")

    logger.info(
        "Loaded settings: watch_folder=%s database_url=%s ml_pipeline_url=%s",
        settings.watch_folder,
        settings.database_url,
        settings.ml_pipeline_url,
    )

    watch_path = Path(settings.watch_folder)
    if not watch_path.exists() or not watch_path.is_dir():
        logger.error(
            "Watch folder does not exist or is not a directory: %s", watch_path
        )
        return

    if not settings.database_url:
        logger.error("DATABASE_URL is not set")
        return

    logger.info("Watch folder: %s", watch_path)
    logger.info("ML service: %s", settings.ml_pipeline_url)
    logger.info("Database: %s", settings.database_url)
    logger.info("Batch window: %ss", settings.batch_window_seconds)
    logger.info("Max batch size: %s", settings.max_batch_size)
    logger.info("Process backlog: %s", settings.process_backlog)
    logger.info("Force delete images in DB: %s", settings.force_delete_image_in_db)

    if not settings.process_backlog:
        logger.info("Skipping existing images (PROCESS_BACKLOG is disabled)")

    # the backlog is handled inside start_watch, after the observer is running,
    # so images added meanwhile are not missed
    logger.info(
        "Entering watchdog loop (batch window %ss)...", settings.batch_window_seconds
    )
    start_watch(
        on_new_images,
        on_deleted=on_image_deleted,
        process_backlog=settings.process_backlog,
        backlog_filter=_unprocessed_images,
    )


if __name__ == "__main__":
    main()
