"""Call the ML pipeline for a batch of images."""

from __future__ import annotations

import logging
import time

import httpx

from sentinel_rat_pipeline.config import settings

logger = logging.getLogger(__name__)


class ModelError(Exception):
    """The ML service is available, but a model failed on an image of the request."""


def run_analysis_remote(
    image_paths: list[str], retries: int = 5, delay: float = 1.0
) -> list[dict]:
    """Analyze several images in one request.

    The ML service receives ``{"image_paths": [...]}`` and answers with
    ``{"results": [...]}``, one result per image carrying its ``image_path``.

    Failed requests are repeated, except if the results don't arrive within
    ``settings.ml_timeout_seconds``: the service may still be working on the request,
    and analyzing the same images twice at the same time would slow it down further.

    Raises:
        ModelError: A model failed on one of the images (HTTP 500), which would happen
            again if the same request was repeated.
        RuntimeError: The service is not available, can't load its models or is too
            slow; the images can be analyzed later.
    """

    url = f"{settings.ml_pipeline_url.rstrip('/')}/api/v1/analyze"
    payload = {"image_paths": image_paths}
    # the service accepts connections quickly, also while it is analyzing images
    timeout = httpx.Timeout(settings.ml_timeout_seconds, connect=10.0)
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, json=payload)
                if response.status_code == httpx.codes.INTERNAL_SERVER_ERROR:
                    raise ModelError(
                        f"ML service failed on {len(image_paths)} image(s)"
                    )
                response.raise_for_status()
                return response.json()["results"]
        except ModelError:
            raise
        except httpx.ReadTimeout as exc:
            raise RuntimeError(
                f"No results from the ML service within {settings.ml_timeout_seconds}s "
                f"for {len(image_paths)} image(s); increase ML_TIMEOUT_SECONDS or "
                "decrease MAX_BATCH_SIZE"
            ) from exc
        except Exception as exc:
            last_exc = exc
            logger.warning("ML service attempt %s/%s failed: %s", attempt, retries, exc)
            time.sleep(delay * attempt)
    raise RuntimeError(f"ML service unavailable after {retries} attempts") from last_exc
