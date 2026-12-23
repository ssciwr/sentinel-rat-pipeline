"""Application configuration for Sentinel Rat Pipeline."""

from __future__ import annotations

from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(populate_by_name=True)

    watch_folder: str = Field(default="/data/images", alias="WATCH_FOLDER_DOCKER")
    # camera of images directly in the watch folder whose metadata has no device_id
    default_camera_name: str = Field(default="hd-zoo-01", alias="DEFAULT_CAMERA_NAME")
    database_url: str = Field(default="", alias="DATABASE_URL")
    ml_pipeline_url: str = Field(
        default="http://sentinel-rat-ml-pipeline:8000", alias="ML_PIPELINE_URL"
    )
    # seconds to wait for the results of one request, i.e. of up to MAX_BATCH_SIZE
    # images, which the ML service analyzes one after the other on the CPU; the first
    # request also waits until the models are downloaded and loaded
    ml_timeout_seconds: float = Field(default=1800.0, gt=0, alias="ML_TIMEOUT_SECONDS")
    # new images are collected for this many seconds, then analyzed as one batch
    batch_window_seconds: float = Field(default=60.0, alias="BATCH_WINDOW_SECONDS")
    # larger batches are split into chunks of at most this many images
    max_batch_size: int = Field(default=50, gt=0, alias="MAX_BATCH_SIZE")
    # images whose analysis failed for a temporary reason, e.g. the ML service or the
    # database was not available, are tried again after this many seconds
    retry_delay_seconds: float = Field(default=300.0, gt=0, alias="RETRY_DELAY_SECONDS")
    # an image that still fails after this many retries is logged and given up; it is
    # tried again at the next startup
    max_retries: int = Field(default=5, ge=0, alias="MAX_RETRIES")
    # analyze images already in the watch folder at startup
    process_backlog: bool = Field(default=True, alias="PROCESS_BACKLOG")
    # delete DB rows of removed images even if they were not analyzed yet
    force_delete_image_in_db: bool = Field(
        default=False, alias="FORCE_DELETE_IMAGE_IN_DB"
    )
    # the daily analysis aggregates a day from ANALYSIS_TIME to ANALYSIS_TIME of the
    # next date in this timezone
    analysis_tz: str = Field(default="Europe/Berlin", alias="ANALYSIS_TZ")
    # local time (in ANALYSIS_TZ) at which the scheduler runs the daily analysis,
    # which is also when a day starts and ends: each run aggregates the day since
    # the previous run. Noon by default, so that a whole night falls into one day.
    # sentinel-rat-dashboard reads the same environment variable; checked at startup
    analysis_time: time = Field(default=time(12, 0), alias="ANALYSIS_TIME")
    # the daily analysis groups the images of a species into events: images at most
    # this many seconds apart belong to the same event (30 minutes by default)
    event_gap_seconds: float = Field(default=1800.0, ge=0, alias="EVENT_GAP_SECONDS")
    # duration of an event whose images were all taken at the same time, e.g. an
    # event of one image
    single_image_event_length_seconds: float = Field(
        default=30.0, ge=0, alias="SINGLE_IMAGE_EVENT_LENGTH_SECONDS"
    )
    # sentinel-rat-dashboard reads the same two environment variables; checked at
    # startup, like ANALYSIS_TIME
    # the daily analysis leaves out results below these confidence thresholds,
    # for all detection and classification models; 0 keeps all results
    det_conf_threshold: float = Field(
        default=0.0, ge=0, le=1, alias="DET_CONF_THRESHOLD"
    )
    clas_conf_threshold: float = Field(
        default=0.0, ge=0, le=1, alias="CLAS_CONF_THRESHOLD"
    )
    # analyzed images are moved from the watch folder to this folder, which has the
    # same structure. The path is stored in the database (stored_path), so it must not
    # change once images were moved
    processed_folder: str = Field(
        default="/data/processed", alias="PROCESSED_FOLDER_DOCKER"
    )
    # day of the month and local time (in ANALYSIS_TZ) at which the images are moved;
    # at most 28, so that no month is skipped
    move_images_day: int = Field(default=15, ge=1, le=28, alias="MOVE_IMAGES_DAY")
    move_images_time: time = Field(default=time(13, 0), alias="MOVE_IMAGES_TIME")
    # images stay in the watch folder for at least this many days after they were
    # analyzed; an analysis day is only moved as a whole (per camera)
    keep_analyzed_days: int = Field(default=45, ge=0, alias="KEEP_ANALYZED_DAYS")
    # file that exists while the service is healthy, for the Docker healthcheck
    # (see health.py); None writes no file
    health_file: Path | None = Field(default=None, alias="HEALTH_FILE")

    @field_validator("analysis_time", "move_images_time")
    @classmethod
    def _local_time(cls, value: time) -> time:
        if value.tzinfo is not None:
            raise ValueError("must be a local time without timezone (see ANALYSIS_TZ)")
        return value

    @field_validator("analysis_tz")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Unknown timezone: {value}") from exc
        return value


settings = Settings()
