"""Tests for watch_inputs helper."""

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock

import pytest

from sentinel_rat_pipeline import health
from sentinel_rat_pipeline.config import Settings
from sentinel_rat_pipeline.scripts import watch_inputs
from sentinel_rat_pipeline.scripts.watch_inputs import (
    ImageBatcher,
    ImageCreatedHandler,
    ImageDeletedHandler,
    _claim,
    _is_image,
    _split_stable,
    _wait_for_stable_file,
    list_images,
    queue_backlog,
)


@pytest.fixture(autouse=True)
def fast_stability_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Speed up the stable-file polling and reset the dedup state per test."""
    monkeypatch.setattr(watch_inputs, "STABLE_INTERVAL", 0.01)
    monkeypatch.setattr(watch_inputs, "STABLE_TIMEOUT", 0.5)
    monkeypatch.setattr(watch_inputs, "_SEEN", {})


def _wait_until_called(mock: MagicMock, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not mock.called and time.monotonic() < deadline:
        time.sleep(0.01)


def _event(src_path: str, is_directory: bool = False):
    return type(
        "Event",
        (),
        {"is_directory": is_directory, "src_path": src_path, "dest_path": ""},
    )()


class FakeObserver:
    """Stand-in for watchdog's Observer that records what start_watch does."""

    def __init__(self) -> None:
        self.handlers: list[tuple[object, str, bool]] = []
        self.started = self.stopped = self.joined = False

    def schedule(self, handler, path: str, recursive: bool = False) -> None:
        self.handlers.append((handler, path, recursive))

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def join(self) -> None:
        self.joined = True

    def is_alive(self) -> bool:
        return self.started and not self.stopped


@pytest.fixture
def fake_observer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeObserver:
    monkeypatch.setattr(watch_inputs, "settings", Settings(watch_folder=str(tmp_path)))
    observer = FakeObserver()
    monkeypatch.setattr(watch_inputs, "Observer", lambda: observer)
    return observer


def _stop_watch_on_sleep(
    monkeypatch: pytest.MonkeyPatch, before_stop=lambda: None
) -> None:
    """Make the watch loop's first sleep run ``before_stop`` and then stop the
    watcher as Ctrl+C would."""

    def sleep(_: float) -> None:
        before_stop()
        raise KeyboardInterrupt

    monkeypatch.setattr(
        watch_inputs, "time", SimpleNamespace(sleep=sleep, monotonic=time.monotonic)
    )


def _use_health_file(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    monkeypatch.setattr(health, "settings", Settings(health_file=path))


def test_start_watch_is_healthy_while_the_observer_runs(
    fake_observer: FakeObserver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    health_file = tmp_path.parent / f"{tmp_path.name}-healthy"
    health_file.touch()  # left over from before a restart of the container
    _use_health_file(monkeypatch, health_file)
    at_start: list[bool] = []
    start = fake_observer.start

    def start_and_record() -> None:
        at_start.append(health_file.exists())
        start()

    fake_observer.start = start_and_record
    in_loop: list[bool] = []
    _stop_watch_on_sleep(monkeypatch, lambda: in_loop.append(health_file.exists()))

    watch_inputs.start_watch(lambda batch: None)

    assert at_start == [False]  # the old file was removed
    assert in_loop == [True]
    assert not health_file.exists()  # stopped


def test_start_watch_is_unhealthy_when_the_observer_died(
    fake_observer: FakeObserver,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    health_file = tmp_path.parent / f"{tmp_path.name}-healthy"
    _use_health_file(monkeypatch, health_file)
    fake_observer.is_alive = lambda: False
    in_loop: list[bool] = []
    _stop_watch_on_sleep(monkeypatch, lambda: in_loop.append(health_file.exists()))

    watch_inputs.start_watch(lambda batch: None)

    assert in_loop == [False]
    assert "watchdog observer stopped" in caplog.text


def test_list_images_empty(tmp_path: Path) -> None:
    assert list_images(str(tmp_path)) == []


def test_list_images_with_image(tmp_path: Path) -> None:
    (tmp_path / "photo.jpg").write_text("jpg")
    (tmp_path / "note.txt").write_text("txt")
    result = list_images(str(tmp_path))
    assert result == [str(tmp_path / "photo.jpg")]


def test_list_images_includes_sub_folders(tmp_path: Path) -> None:
    (tmp_path / "top.jpg").write_text("jpg")
    (tmp_path / "cam01" / "2026-10").mkdir(parents=True)
    (tmp_path / "cam01" / "a.jpg").write_text("jpg")
    (tmp_path / "cam01" / "2026-10" / "b.png").write_text("png")
    (tmp_path / "cam01" / "dir.jpg").mkdir()  # a folder, not an image
    result = list_images(str(tmp_path))
    assert sorted(result) == [
        str(tmp_path / "cam01" / "2026-10" / "b.png"),
        str(tmp_path / "cam01" / "a.jpg"),
        str(tmp_path / "top.jpg"),
    ]


def test_is_image(tmp_path: Path) -> None:
    assert _is_image(str(tmp_path / "a.jpg"))
    assert _is_image(str(tmp_path / "b.jpeg"))
    assert _is_image(str(tmp_path / "c.JPG"))
    assert not _is_image(str(tmp_path / "d.txt"))
    assert not _is_image(str(tmp_path / ""))  # empty suffix (Windows copy event)


def test_image_created_handler_filters_non_images(tmp_path: Path) -> None:
    received: list[str] = []
    handler = ImageCreatedHandler(received.append)

    # Non-image src_path is rejected immediately, no blocking
    event = type(
        "Event",
        (),
        {"is_directory": False, "src_path": str(tmp_path / "doc.txt"), "dest_path": ""},
    )()  # type: ignore[arg-type]
    handler.on_created(event)
    assert received == []


def test_image_created_handler_schedules_thread(tmp_path: Path) -> None:
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"jpg")
    mock_callback = MagicMock()
    handler = ImageCreatedHandler(mock_callback)

    event = type(
        "Event", (), {"is_directory": False, "src_path": str(image), "dest_path": ""}
    )()  # type: ignore[arg-type]
    handler.on_created(event)
    # callback is invoked from a daemon thread once the file is stable
    _wait_until_called(mock_callback)
    mock_callback.assert_called_once_with(str(image))


def test_image_created_handler_skips_already_claimed_image(tmp_path: Path) -> None:
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"jpg")
    assert _claim(str(image))
    mock_callback = MagicMock()

    ImageCreatedHandler(mock_callback).on_created(_event(str(image)))

    time.sleep(0.1)  # a scheduled thread would have called back by now
    mock_callback.assert_not_called()


def test_image_deleted_handler_ignores_non_images(tmp_path: Path) -> None:
    mock_callback = MagicMock()
    handler = ImageDeletedHandler(mock_callback)

    handler.on_deleted(_event(""))
    handler.on_deleted(_event(str(tmp_path / "cam01"), is_directory=True))
    handler.on_deleted(_event(str(tmp_path / "doc.txt")))

    mock_callback.assert_not_called()


def test_image_deleted_handler_calls_back_and_forgets_image(tmp_path: Path) -> None:
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"jpg")
    assert _claim(str(image))
    image.unlink()
    mock_callback = MagicMock()

    ImageDeletedHandler(mock_callback).on_deleted(_event(str(image)))

    mock_callback.assert_called_once_with(str(image))
    # if the image is put back, it is processed again
    assert str(image) not in watch_inputs._SEEN


def test_image_deleted_handler_survives_callback_error(tmp_path: Path) -> None:
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"jpg")
    assert _claim(str(image))
    image.unlink()
    mock_callback = MagicMock(side_effect=RuntimeError("database down"))

    ImageDeletedHandler(mock_callback).on_deleted(_event(str(image)))

    mock_callback.assert_called_once_with(str(image))
    # the deletion was not handled, so the image stays claimed
    assert str(image) in watch_inputs._SEEN


def test_wait_for_stable_file_skips_already_seen(tmp_path: Path) -> None:
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"jpg")
    mock_callback = MagicMock()

    _wait_for_stable_file(str(image), mock_callback)
    _wait_for_stable_file(str(image), mock_callback)

    mock_callback.assert_called_once_with(str(image))


def test_wait_for_stable_file_gives_up_on_missing_file(tmp_path: Path) -> None:
    mock_callback = MagicMock()

    _wait_for_stable_file(str(tmp_path / "missing.jpg"), mock_callback)

    mock_callback.assert_not_called()


def test_batcher_collects_images_within_window() -> None:
    mock_callback = MagicMock()
    batcher = ImageBatcher(mock_callback, window=0.2)

    batcher.add("a.jpg")
    batcher.add("b.jpg")
    batcher.add("a.jpg")  # duplicates are ignored
    mock_callback.assert_not_called()  # window still open

    _wait_until_called(mock_callback)
    mock_callback.assert_called_once_with(["a.jpg", "b.jpg"])


def test_batcher_opens_new_window_after_flush() -> None:
    mock_callback = MagicMock()
    batcher = ImageBatcher(mock_callback, window=0.05)

    batcher.add("a.jpg")
    _wait_until_called(mock_callback)
    mock_callback.reset_mock()

    batcher.add("b.jpg")
    _wait_until_called(mock_callback)
    mock_callback.assert_called_once_with(["b.jpg"])


def test_batcher_processes_one_batch_at_a_time() -> None:
    batches: list[list[str]] = []
    started, finish = threading.Event(), threading.Event()

    def slow_callback(batch: list[str]) -> None:
        batches.append(batch)
        started.set()
        assert finish.wait(5)

    batcher = ImageBatcher(slow_callback, window=0.05)
    batcher.add("a.jpg")
    assert started.wait(5)

    # arrive in several windows while a.jpg is still being processed
    batcher.add("b.jpg")
    time.sleep(0.2)
    batcher.add("c.jpg")
    batcher.add("removed.jpg")
    time.sleep(0.2)
    batcher.discard("removed.jpg")
    assert batches == [["a.jpg"]]

    finish.set()
    batcher.flush()  # returns after the waiting batch
    assert batches == [["a.jpg"], ["b.jpg", "c.jpg"]]


def test_batcher_discard_removes_pending_image() -> None:
    mock_callback = MagicMock()
    batcher = ImageBatcher(mock_callback, window=60)

    batcher.add("a.jpg")
    batcher.add("b.jpg")
    batcher.discard("a.jpg")
    batcher.discard("missing.jpg")
    batcher.flush()

    mock_callback.assert_called_once_with(["b.jpg"])


def _images(folder: Path, *names: str) -> list[str]:
    for name in names:
        (folder / name).write_bytes(b"jpg")
    return [str(folder / name) for name in names]


def _wait_for_batches(batches: list[list[str]], count: int) -> None:
    deadline = time.monotonic() + 5
    while len(batches) < count and time.monotonic() < deadline:
        time.sleep(0.01)


def test_batcher_retries_failed_images_until_they_work(tmp_path: Path) -> None:
    good, failing = _images(tmp_path, "good.jpg", "failing.jpg")
    batches: list[list[str]] = []

    def fails_twice(batch: list[str]) -> list[str]:
        batches.append(batch)
        return [failing] if len(batches) <= 2 else []

    batcher = ImageBatcher(fails_twice, window=0.01, retry_delay=0.05)
    batcher.add(good)
    batcher.add(failing)
    batcher.flush()

    _wait_for_batches(batches, 3)
    time.sleep(0.2)  # no further retry
    assert batches == [[good, failing], [failing], [failing]]


def test_batcher_gives_up_after_max_retries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (image,) = _images(tmp_path, "a.jpg")
    batches: list[list[str]] = []

    def always_fails(batch: list[str]) -> list[str]:
        batches.append(batch)
        return batch

    batcher = ImageBatcher(always_fails, window=0.01, retry_delay=0.02)
    batcher.add(image)

    _wait_for_batches(batches, 6)
    time.sleep(0.2)
    assert len(batches) == 6  # the first try and 5 retries
    assert f"giving up on {image} after 5 retries" in caplog.text
    assert batcher._retries == {}


def test_batcher_gives_up_if_the_filter_keeps_failing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (image,) = _images(tmp_path, "a.jpg")
    retry_filter = MagicMock(side_effect=RuntimeError("database down"))
    batcher = ImageBatcher(
        lambda batch: batch,
        window=0.01,
        retry_delay=0.02,
        retry_filter=retry_filter,
        max_retries=2,
    )
    batcher.add(image)

    deadline = time.monotonic() + 5
    while "giving up" not in caplog.text and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.1)
    assert retry_filter.call_count == 2
    assert f"giving up on {image} after 2 retries" in caplog.text


def test_batcher_counts_retries_anew_after_a_success(tmp_path: Path) -> None:
    (image,) = _images(tmp_path, "a.jpg")
    outcomes = iter([[image], [], [image], []])  # fails, works, fails, works
    batches: list[list[str]] = []

    def callback(batch: list[str]) -> list[str]:
        batches.append(batch)
        return next(outcomes)

    batcher = ImageBatcher(callback, window=0.01, retry_delay=0.02, max_retries=1)
    batcher.add(image)
    _wait_for_batches(batches, 2)
    batcher.add(image)
    _wait_for_batches(batches, 4)

    # image's retry count starts again from zero once it has succeeded
    # so the count after 3rd batch fails is 1, not 2
    # so the 4th batch can run and succeed, instead of being dropped
    assert len(batches) == 4


def test_batcher_does_not_retry_removed_or_stored_images(tmp_path: Path) -> None:
    images = _images(tmp_path, "discarded.jpg", "gone.jpg", "stored.jpg", "left.jpg")
    discarded, gone, stored, left = images
    batches: list[list[str]] = []

    def fails_once(batch: list[str]) -> list[str]:
        batches.append(batch)
        return batch if len(batches) == 1 else []

    batcher = ImageBatcher(
        fails_once,
        window=0.01,
        retry_delay=0.2,
        retry_filter=lambda paths: [p for p in paths if p != stored],
    )
    for image in images:
        batcher.add(image)
    batcher.flush()
    batcher.discard(discarded)
    Path(gone).unlink()

    _wait_for_batches(batches, 2)
    assert batches == [images, [left]]


def test_batcher_keeps_failed_images_while_the_filter_fails(tmp_path: Path) -> None:
    (image,) = _images(tmp_path, "a.jpg")
    batches: list[list[str]] = []

    def fails_once(batch: list[str]) -> list[str]:
        batches.append(batch)
        return batch if len(batches) == 1 else []

    retry_filter = MagicMock(side_effect=[RuntimeError("database down"), [image]])
    batcher = ImageBatcher(
        fails_once, window=0.01, retry_delay=0.05, retry_filter=retry_filter
    )
    batcher.add(image)
    batcher.flush()

    _wait_for_batches(batches, 2)
    assert batches == [[image], [image]]
    assert retry_filter.call_count == 2


def test_batcher_flush_empty_does_not_call() -> None:
    mock_callback = MagicMock()
    ImageBatcher(mock_callback, window=60).flush()
    mock_callback.assert_not_called()


def test_batcher_survives_callback_error() -> None:
    mock_callback = MagicMock(side_effect=RuntimeError("boom"))
    batcher = ImageBatcher(mock_callback, window=60)

    batcher.add("a.jpg")
    batcher.flush()
    batcher.add("b.jpg")
    batcher.flush()

    assert mock_callback.call_count == 2


def test_claim_only_once(tmp_path: Path) -> None:
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"jpg")

    assert _claim(str(image))
    assert not _claim(str(image))
    assert not _claim(str(tmp_path / "missing.jpg"))


def test_split_stable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stable = tmp_path / "stable.jpg"
    changing = tmp_path / "changing.jpg"
    removed = tmp_path / "removed.jpg"
    for image in (stable, changing, removed):
        image.write_bytes(b"jpg")

    def copy_in_progress(_: float) -> None:
        changing.write_bytes(b"jpg, more data")
        removed.unlink()

    monkeypatch.setattr(watch_inputs.time, "sleep", copy_in_progress)

    assert _split_stable([str(stable), str(changing), str(removed)]) == (
        [str(stable)],
        [str(changing)],
    )


def test_queue_backlog_processes_stable_images_at_once(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"jpg")
    (tmp_path / "b.jpg").write_bytes(b"jpg")
    mock_callback = MagicMock()

    queue_backlog(ImageBatcher(mock_callback, window=60), watch_folder=str(tmp_path))

    # flushed right away, without waiting for the batch window
    mock_callback.assert_called_once()
    assert sorted(mock_callback.call_args.args[0]) == [
        str(tmp_path / "a.jpg"),
        str(tmp_path / "b.jpg"),
    ]


def test_queue_backlog_with_empty_folder(tmp_path: Path) -> None:
    mock_callback = MagicMock()
    mock_filter = MagicMock()

    queue_backlog(
        ImageBatcher(mock_callback, window=60),
        backlog_filter=mock_filter,
        watch_folder=str(tmp_path),
    )

    mock_filter.assert_not_called()
    mock_callback.assert_not_called()


def test_queue_backlog_applies_filter(tmp_path: Path) -> None:
    (tmp_path / "stored.jpg").write_bytes(b"jpg")
    (tmp_path / "new.jpg").write_bytes(b"jpg")
    mock_callback = MagicMock()

    queue_backlog(
        ImageBatcher(mock_callback, window=60),
        backlog_filter=lambda paths: [p for p in paths if "new" in p],
        watch_folder=str(tmp_path),
    )

    mock_callback.assert_called_once_with([str(tmp_path / "new.jpg")])


def test_queue_backlog_is_tried_again_if_the_filter_fails(tmp_path: Path) -> None:
    new, stored = _images(tmp_path, "new.jpg", "stored.jpg")
    batches: list[list[str]] = []
    # the database is available at the third try
    backlog_filter = MagicMock(
        side_effect=[ConnectionError("down"), ConnectionError("down"), [new]]
    )
    batcher = ImageBatcher(batches.append, window=60, retry_delay=0.05)

    queue_backlog(batcher, backlog_filter, str(tmp_path))
    assert batches == []  # nothing is processed unchecked

    _wait_for_batches(batches, 1)
    time.sleep(0.2)
    assert batches == [[new]]
    assert backlog_filter.call_count == 3


def test_queue_backlog_gives_up_after_max_retries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _images(tmp_path, "a.jpg")
    callback = MagicMock()
    backlog_filter = MagicMock(side_effect=ConnectionError("down"))
    batcher = ImageBatcher(callback, window=60, retry_delay=0.02, max_retries=2)

    queue_backlog(batcher, backlog_filter, str(tmp_path))

    time.sleep(0.3)
    assert backlog_filter.call_count == 3  # the first try and 2 retries
    assert "giving up the backlog" in caplog.text
    callback.assert_not_called()


def test_queue_backlog_skips_images_claimed_by_watcher(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"jpg")
    (tmp_path / "b.jpg").write_bytes(b"jpg")
    assert _claim(str(tmp_path / "a.jpg"))  # the watcher got there first
    mock_callback = MagicMock()

    queue_backlog(ImageBatcher(mock_callback, window=60), watch_folder=str(tmp_path))

    mock_callback.assert_called_once_with([str(tmp_path / "b.jpg")])


def test_watcher_skips_images_claimed_by_backlog(tmp_path: Path) -> None:
    image = tmp_path / "a.jpg"
    image.write_bytes(b"jpg")
    mock_callback = MagicMock()

    queue_backlog(ImageBatcher(mock_callback, window=60), watch_folder=str(tmp_path))
    _wait_for_stable_file(str(image), mock_callback)

    mock_callback.assert_called_once_with([str(image)])


def test_queue_backlog_waits_for_images_still_being_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = tmp_path / "a.jpg"
    image.write_bytes(b"jpg")
    monkeypatch.setattr(watch_inputs, "_split_stable", lambda paths: ([], list(paths)))
    mock_callback = MagicMock()
    batcher = ImageBatcher(mock_callback, window=0.05)

    queue_backlog(batcher, watch_folder=str(tmp_path))
    mock_callback.assert_not_called()  # nothing ready yet

    # picked up once the per-file check sees it stable
    _wait_until_called(mock_callback)
    mock_callback.assert_called_once_with([str(image)])


def test_start_watch_picks_up_images_in_new_sub_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        watch_inputs,
        "settings",
        Settings(watch_folder=str(tmp_path), batch_window_seconds=0.05),
    )
    received: list[list[str]] = []
    watcher = threading.Thread(
        target=watch_inputs.start_watch, args=(received.append,), daemon=True
    )
    watcher.start()
    time.sleep(0.3)  # let the observer start

    # a camera folder moved in at once, as well as a file in an existing one
    staged = tmp_path.parent / f"{tmp_path.name}-staged" / "cam02"
    staged.mkdir(parents=True)
    (staged / "a.jpg").write_bytes(b"jpg")
    staged.rename(tmp_path / "cam02")
    (tmp_path / "cam02" / "b.jpg").write_bytes(b"jpg")

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and sum(map(len, received)) < 2:
        time.sleep(0.05)
    assert sorted(p for batch in received for p in batch) == [
        str((tmp_path / "cam02" / "a.jpg").resolve()),
        str((tmp_path / "cam02" / "b.jpg").resolve()),
    ]


def test_start_watch_reports_deleted_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        watch_inputs,
        "settings",
        Settings(watch_folder=str(tmp_path), batch_window_seconds=0.05),
    )
    received: list[list[str]] = []
    deleted = MagicMock()
    watcher = threading.Thread(
        target=watch_inputs.start_watch,
        args=(received.append,),
        kwargs={"on_deleted": deleted},
        daemon=True,
    )
    watcher.start()
    time.sleep(0.3)  # let the observer start

    image = tmp_path / "cam01" / "a.jpg"
    image.parent.mkdir()
    image.write_bytes(b"jpg")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not received:
        time.sleep(0.05)
    assert received == [[str(image.resolve())]]

    image.unlink()
    _wait_until_called(deleted)
    deleted.assert_called_once_with(str(image.resolve()))


def test_start_watch_drops_deleted_image_from_pending_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_observer: FakeObserver
) -> None:
    on_batch = MagicMock()
    on_deleted = MagicMock()
    folder = tmp_path.resolve()

    def create_and_delete() -> None:
        deleted_handler, created_handler = (h for h, _, _ in fake_observer.handlers)
        created_handler.callback(str(folder / "a.jpg"))
        created_handler.callback(str(folder / "b.jpg"))
        deleted_handler.on_deleted(_event(str(folder / "a.jpg")))

    _stop_watch_on_sleep(monkeypatch, create_and_delete)

    watch_inputs.start_watch(on_batch, on_deleted=on_deleted, batch_window=60)

    assert [(path, recursive) for _, path, recursive in fake_observer.handlers] == [
        (str(folder), True),
        (str(folder), True),
    ]
    on_deleted.assert_called_once_with(str(folder / "a.jpg"))
    # stopping flushes the pending batch, without the deleted image
    on_batch.assert_called_once_with([str(folder / "b.jpg")])
    assert fake_observer.started
    assert fake_observer.stopped
    assert fake_observer.joined


def test_start_watch_without_on_deleted_only_watches_new_images(
    monkeypatch: pytest.MonkeyPatch, fake_observer: FakeObserver
) -> None:
    on_batch = MagicMock()
    _stop_watch_on_sleep(monkeypatch)

    watch_inputs.start_watch(on_batch)

    assert [type(h) for h, _, _ in fake_observer.handlers] == [ImageCreatedHandler]
    on_batch.assert_not_called()  # nothing pending when stopped
    assert fake_observer.stopped
    assert fake_observer.joined


def test_start_watch_raises_if_observer_fails_to_start(
    fake_observer: FakeObserver, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail() -> None:
        raise OSError("inotify watch limit reached")

    monkeypatch.setattr(fake_observer, "start", fail)

    with pytest.raises(OSError, match="inotify"):
        watch_inputs.start_watch(MagicMock())


def test_start_watch_processes_backlog_after_observer_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_observer: FakeObserver
) -> None:
    def backlog(*_) -> None:
        # the observer must already run, so no image is missed
        assert fake_observer.started

    mock_backlog = MagicMock(side_effect=backlog)
    monkeypatch.setattr(watch_inputs, "queue_backlog", mock_backlog)
    _stop_watch_on_sleep(monkeypatch)
    backlog_filter = MagicMock()

    watch_inputs.start_watch(
        MagicMock(), process_backlog=True, backlog_filter=backlog_filter
    )

    mock_backlog.assert_called_once_with(ANY, backlog_filter, str(tmp_path.resolve()))
    assert isinstance(mock_backlog.call_args.args[0], ImageBatcher)


def test_start_watch_is_healthy_while_processing_the_backlog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_observer: FakeObserver
) -> None:
    health_file = tmp_path.parent / f"{tmp_path.name}-healthy"
    _use_health_file(monkeypatch, health_file)
    during_backlog: list[bool] = []
    monkeypatch.setattr(
        watch_inputs,
        "queue_backlog",
        lambda *_: during_backlog.append(health_file.exists()),
    )
    _stop_watch_on_sleep(monkeypatch)

    watch_inputs.start_watch(MagicMock(), process_backlog=True)

    assert during_backlog == [True]
