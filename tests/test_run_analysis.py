"""Tests for run_analysis helper."""

from unittest.mock import patch

import httpx
import pytest

from sentinel_rat_pipeline.config import Settings
from sentinel_rat_pipeline.scripts.run_analysis import (
    ModelError,
    run_analysis_remote,
)


@pytest.fixture(autouse=True)
def ml_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sentinel_rat_pipeline.scripts.run_analysis.settings",
        Settings(ml_pipeline_url="http://ml-service/", ml_timeout_seconds=60),
    )


def test_run_analysis_remote() -> None:
    results = [
        {"image_path": "a.jpg", "detections": []},
        {"image_path": "b.jpg", "detections": []},
    ]

    with patch("sentinel_rat_pipeline.scripts.run_analysis.httpx.Client") as MockClient:
        mock_post = MockClient.return_value.__enter__.return_value.post
        mock_post.return_value.raise_for_status.return_value = None
        mock_post.return_value.json.return_value = {"results": results}

        assert run_analysis_remote(["a.jpg", "b.jpg"]) == results

    mock_post.assert_called_once_with(
        "http://ml-service/api/v1/analyze", json={"image_paths": ["a.jpg", "b.jpg"]}
    )


def test_run_analysis_remote_retries_then_fails() -> None:
    with (
        patch("sentinel_rat_pipeline.scripts.run_analysis.httpx.Client") as MockClient,
        patch("sentinel_rat_pipeline.scripts.run_analysis.time.sleep"),
    ):
        mock_post = MockClient.return_value.__enter__.return_value.post
        mock_post.side_effect = ConnectionError("down")

        with pytest.raises(RuntimeError, match="after 3 attempts"):
            run_analysis_remote(["a.jpg"], retries=3)

    assert mock_post.call_count == 3


def test_run_analysis_remote_does_not_repeat_a_request_after_a_timeout() -> None:
    with patch("sentinel_rat_pipeline.scripts.run_analysis.httpx.Client") as MockClient:
        mock_post = MockClient.return_value.__enter__.return_value.post
        mock_post.side_effect = httpx.ReadTimeout("timed out")

        with pytest.raises(RuntimeError, match="ML_TIMEOUT_SECONDS"):
            run_analysis_remote(["a.jpg"])

    mock_post.assert_called_once()
    assert MockClient.call_args.kwargs["timeout"].read == 60


@pytest.mark.parametrize(
    ("status", "error", "requests"), [(500, ModelError, 1), (503, RuntimeError, 2)]
)
def test_run_analysis_remote_repeats_only_if_the_service_is_not_ready(
    status: int, error: type[Exception], requests: int
) -> None:
    with (
        patch("sentinel_rat_pipeline.scripts.run_analysis.httpx.Client") as MockClient,
        patch("sentinel_rat_pipeline.scripts.run_analysis.time.sleep"),
    ):
        mock_post = MockClient.return_value.__enter__.return_value.post
        mock_post.return_value = httpx.Response(
            status, request=httpx.Request("POST", "http://ml-service")
        )

        with pytest.raises(error):
            run_analysis_remote(["a.jpg"], retries=2)

    assert mock_post.call_count == requests
