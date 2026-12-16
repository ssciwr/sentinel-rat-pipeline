# Sentinel Rat Pipeline

Work in progress...

## Overview

Service that watches a folder (and its per-camera sub-folders) for new images, triggers `sentinel-rat-ml-pipeline` for analysis, and persists results to the PostgreSQL (PostGIS) database.

## Run with Docker Compose (recommended)

From `sentinel-rat/`:

```bash
docker compose up --build
```

The pipeline will watch `watched-images/` on the host and process new images automatically.

No local installation is needed. The container is built from `python:3.13-slim` and installs the package with `uv sync --locked`, so it gets exactly the versions in `uv.lock`, including the commit of `sentinel-rat-dashboard`. To use a newer dashboard in the container, update the lock first (`uv lock --upgrade-package sentinel-rat-dashboard`), then rebuild.

## Run locally (optional)

```bash
uv sync            # or: pip install -e .
export WATCH_FOLDER_DOCKER=/path/to/watched-images
export DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/sentinel_db
export ML_PIPELINE_URL=http://localhost:8000
uv run python -m sentinel_rat_pipeline.main
```

## Example workflow

Given `watched-images/CAM01/image_20260728T170840Z.jpg`:

### 1. Watch
* The images of each camera are stored in a sub-folder of the watch folder named after the camera (e.g. `watched-images/CAM01/`); deeper folders inside it are fine too. 
* `watchdog` detects the new image, also when a whole folder of images is copied or moved in. 
* The first new image opens a 1-minute window (configurable via `BATCH_WINDOW_SECONDS`); all images that arrive within that window are collected and processed together as one batch. 
* Batches larger than `MAX_BATCH_SIZE` (default 50) are split into several requests. 
* Requests are sent one at a time; images that arrive while a batch is analyzed are processed together after it. 
* The pipeline waits up to `ML_TIMEOUT_SECONDS` (default 1800) for the results of a request, and doesn't repeat it after that, since the ML service may still be working on it.

**Failed images are handled as follows:**
* If the ML service is not available, can't load its models or is too slow, or if the database is not available, the images that are not stored yet are tried again after `RETRY_DELAY_SECONDS` (default 300), at most `MAX_RETRIES` times (default 5). An image that still fails is logged (`giving up on ...`) and skipped.
* If a model fails on an image, the batch is split to find that image; it is skipped and logged, and the others are stored. 
* Images that can't be read, or whose camera is not in the database, are skipped and logged. 
* Skipped images are tried again at the next startup, like all images that are not in the database. If the database is not available at startup, this is tried again in the same way (`RETRY_DELAY_SECONDS`, `MAX_RETRIES`).

Images already in the watch folder at startup are processed as well (in batches of at most `MAX_BATCH_SIZE`); set `PROCESS_BACKLOG=false` to skip them. The watcher starts before the folder is listed, so images added meanwhile are not missed; images already stored in the database are skipped, and images still being copied are processed once the copy has finished. Each image is processed only once, even if it is seen by both the backlog and the watcher.

### 2. Analyze
The pipeline calls `sentinel-rat-ml-pipeline` at `/api/v1/analyze` once per batch, with a list of image paths:

```json
{"image_paths": ["CAM01/image_20260728T170840Z.jpg", "CAM01/image_20260728T170905Z.jpg"]}
```

The service returns one result per image, each carrying its `image_path`:

```json
{"results": [{"image_path": "CAM01/image_20260728T170840Z.jpg", "detections": [...]}, ...]}
```

Each result is then persisted on its own, so a failing image does not drop the rest of the batch.

### 3. Persist
Each image result is written in its own transaction into the tables of the [sentinel-rat-dashboard](https://github.com/ssciwr/sentinel-rat-dashboard) data model. For example, the result

```json
{
  "image_path": "CAM01/image_20260728T170840Z.jpg",
  "detection_model": {"name": "megadetector", "version": "v5a"},
  "classification_model": {"name": "rodent-classifier", "version": "0.1"},
  "detections": [
    {
      "detected_class": "animal",
      "confidence": 0.92,
      "bbox": {"x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.5},
      "classifications": [
        {"genus": "Rattus", "species": "rattus", "common_name": "black rat", "confidence": 0.87},
        {"genus": "Rattus", "species": "norvegicus", "common_name": "brown rat", "confidence": 0.1}
      ]
    }
  ]
}
```

is stored as:

`image_capture` — one row per image; `image_path` is relative to the watch folder. The camera must already exist in the `camera` table (matched by name) and is resolved as follows:

- image in a sub-folder: the camera named after the top-level sub-folder (`CAM01`), else the `device_id` in the image's EXIF `ImageDescription` (e.g. `{"device_id": "CAM01"}` or `device_id=CAM01`). If neither names a known camera, the image is skipped with an error.
- image directly in the watch folder: the `device_id` in its EXIF `ImageDescription`, else the camera `DEFAULT_CAMERA_NAME` (default `hd-zoo-01`).

`captured_at` comes from the file name, else from EXIF, else the current time; `location` is the camera's current location.

| id | camera_id | image_path | captured_at | uploaded_at | location |
|----|-----------|------------|-------------|-------------|----------|
| 1 | 1 | CAM01/image_20260728T170840Z.jpg | 2026-07-28 17:08:40+00 | 2026-10-07 09:15:02+00 | POINT(80.6 7.3) |

`object_detection` — one row per detected object.

| id | image_capture_id | det_model_id | confidence | bbox | detected_class |
|----|------------------|--------------|------------|------|----------------|
| 1 | 1 | 1 | 0.92 | {"x_min": 0.1, "y_min": 0.2, "x_max": 0.4, "y_max": 0.5} | animal |

`species_classification` — one row per species candidate of a detection.

| id | object_detection_id | taxonomy_id | clas_model_id | confidence |
|----|---------------------|-------------|---------------|------------|
| 1 | 1 | 1 | 2 | 0.87 |
| 2 | 1 | 2 | 2 | 0.1 |

`ml_model` and `taxonomy` — looked up by name/version/task and genus/species (ignoring upper and lower case), and created only if missing, so they are shared across images. A taxon above genus level (e.g. `rodent`) is stored with an empty `genus` and looked up by all of its names.

> [!NOTE]
> * For now, `is_predator` of `taxonomy` is set to `false` for rodents and to `true` for snakes, owls, peafowl and cats (see `species.py`). It stays empty (not assessed) for all others, and a value that is already set is kept.
>
> * `blank` is the class of SpeciesNet for "no animal here" and is not stored as a species. If it is the most confident candidate, the detection is stored without any species, so it doesn't count in the daily analysis.

| id | name | version | task |
|----|------|---------|------|
| 1 | megadetector | v5a | detection |
| 2 | rodent-classifier | 0.1 | classification |

| id | genus | species | common_name |
|----|-------|---------|-------------|
| 1 | Rattus | rattus | black rat |
| 2 | Rattus | norvegicus | brown rat |

When an image is removed from the watch folder, its `image_capture` row is kept:

- if the image is analyzed (`analyzed_at` is set), its `file_status` is set to `moved`;
- otherwise the image was not meant to leave the watch folder: its `file_status` is set to `missing` and an error is logged. If the image is put back, its `file_status` is set to `in_watch_folder` again (when the watcher sees it, or at the next startup).

Rows already marked `moved` (e.g. by the service that moved the image, together with its `stored_path`) can be deleted from the DB if needed.

With `FORCE_DELETE_IMAGE_IN_DB=true`, the row is deleted instead, together with its detections, classifications and corrections. The daily analysis results of the image are kept for later reference, but its camera and day can't be rebuilt anymore (see the README of sentinel-rat-dashboard).

## Daily analysis

`sentinel_rat_pipeline.daily_analysis` groups the stored detections of each day into **events** per camera, detection model and species, using `compute_daily_results` of [sentinel-rat-dashboard](https://github.com/ssciwr/sentinel-rat-dashboard) (see its README for the rules). An event is a run of images of a species with no gap longer than `EVENT_GAP_SECONDS` between two of them; events are cut at the end of the day. It writes three tables:

* `analysis_day`: one row per camera and day that was analyzed, with the thresholds used and the number of analyzed images, also when the day has no events;
* `event`: one row per event, with its start and end, `duration`, `image_count`, `taxonomy_count`, `max_n` (MaxN) and `avg_confidence`;
* `daily_analysis_result`: one row per analysis day, detection model and species with events, with `event_count`, `total_event_duration` and the most active and most busy event.

The daily analysis runs as its own service (`daily-analysis` in `sentinel-rat/docker-compose.yml`) with the pipeline image, so it doesn't depend on the watcher.

```bash
# scheduler: aggregate every day at ANALYSIS_TIME, and once at startup
python -m sentinel_rat_pipeline.daily_analysis
# aggregate all past days that have images not aggregated yet, then exit
python -m sentinel_rat_pipeline.daily_analysis --once
# aggregate one day, then exit; --recompute rebuilds it from all its images
python -m sentinel_rat_pipeline.daily_analysis --date 2026-10-01 --recompute
# rebuild all past days with the configured thresholds, then exit
python -m sentinel_rat_pipeline.daily_analysis --recompute-all
```

A day runs from `ANALYSIS_TIME` (default noon) on its date to `ANALYSIS_TIME` on the next date in `ANALYSIS_TZ`, so that a whole night falls into one day (see the example below). Each run aggregates every day that has ended and still has images not aggregated yet (`analyzed_at` is `NULL`): the day that ended last, days missed while the scheduler was not running, and days with images that arrived late (they are merged into the stored events, and can extend or join them).

Corrections of already aggregated images are applied by the correction CRUDs in sentinel-rat-dashboard in the same transaction as the correction, so the scheduler doesn't have to look for them. If images of that camera and day were deleted, the correction is saved, but the daily results are not updated and a warning is returned.

**Which day a run covers.** A day is named after the date it **starts** on, and each run aggregates the day that has just ended. With the defaults (`ANALYSIS_TIME=12:00`, `ANALYSIS_TZ=Europe/Berlin`):

| Run at | Aggregates day | Images captured from | to (excluded) |
|---|---|---|---|
| 2026-12-10 12:00 | `2026-12-09` | 2026-12-09 12:00 | 2026-12-10 12:00 |
| 2026-12-11 12:00 | `2026-12-10` | 2026-12-10 12:00 | 2026-12-11 12:00 |

So day `2026-12-10` is the night from Dec 10 into Dec 11, and its results appear after the run at noon on Dec 11, **not** on Dec 10. For example:

* images captured at 2026-12-10 20:00, 2026-12-11 03:00 and 2026-12-11 11:59 all belong to day `2026-12-10` (the same night);
* an image captured at 2026-12-11 12:00 belongs to day `2026-12-11`, aggregated at noon on Dec 12;
* `--date 2026-12-10` and `compute_daily_results(session, date(2026, 12, 10))` rebuild that night;
* its rows in `analysis_day` have `start_time` 2026-12-10 12:00+01:00 (11:00 UTC); the day ends at the start of the next one, and the table has no date column. `event` and `daily_analysis_result` rows point to their `analysis_day`.
* a day is 24 hours, except when the clocks change in Germany: the day the clocks go forward (e.g. `2026-03-28`, noon on Mar 28 to noon on Mar 29) is 23 hours, and the day they go back (e.g. `2026-10-24`) is 25 hours, so that every day still runs from noon to noon in local time.

To see results with other thresholds or event settings, change `DET_CONF_THRESHOLD`, `CLAS_CONF_THRESHOLD`, `EVENT_GAP_SECONDS` or `SINGLE_IMAGE_EVENT_LENGTH_SECONDS`, restart the service so that it uses them for new days, and run `--recompute-all`. It rebuilds every camera and day that has ended, including images moved out of the watch folder. A camera and day with deleted images is skipped with a warning in `daily_analysis_warning` attribute of `DetectionCorrection` and `ClassificationCorrection` of `sentinel-rat-dashboard`, and keeps its events, results and thresholds; this doesn't count as a failure, so the exit code stays `0`.

Settings (environment variables):

* `DATABASE_URL`
* `ANALYSIS_TZ`: timezone in which a day starts and ends (default `Europe/Berlin`); must match the dashboard's
* `ANALYSIS_TIME`: local time of the daily run, which is also when an analysis day starts and ends: each run aggregates the day (24 hours, 23 or 25 when the clocks change) before it (default `12:00`). Must match the dashboard's, which reads the same variable. Changing it moves the day boundaries, so results computed before no longer line up with new ones
* `DET_CONF_THRESHOLD`, `CLAS_CONF_THRESHOLD`: results of all detection and classification models below these confidence thresholds are left out (`0` to `1`, default `0`, which keeps all results); must match the values used in `sentinel-rat-dashboard`'s
* `EVENT_GAP_SECONDS`: images of a species at most this many seconds apart belong to the same event (default `1800`, 30 minutes)
* `SINGLE_IMAGE_EVENT_LENGTH_SECONDS`: duration of an event whose images were all taken at the same time, e.g. an event of one image (default `30`)
* The dashboard reads the same `ANALYSIS_TIME`, `EVENT_GAP_SECONDS` and `SINGLE_IMAGE_EVENT_LENGTH_SECONDS` itself; the scheduler refuses to start if they differ from its own values. Changing the event settings needs `--recompute-all`, since events already stored keep the settings they were built with
* `HEALTH_FILE`: see [Health file](#health-file)

## Health file

With `HEALTH_FILE` set to a path, the watcher and the daily analysis scheduler report their health for the Docker healthcheck (see `health.py`): the file exists while the service is healthy. Without it (the default), no file is written.

* Watcher (`sentinel_rat_pipeline.main`): healthy while the watchdog observer runs, from its start on, so also while the backlog of images at startup is processed. If its thread dies, the process keeps running but no image is processed anymore, so the file is removed and an error is logged.
* Daily analysis scheduler: healthy while its last run (the catch-up at startup or the daily run) succeeded. A failed run removes the file until a later run succeeds. `--once`, `--date` and `--recompute-all` don't write it.

The file is removed at startup, so a file left from before a restart of the container doesn't count. `sentinel-rat/docker-compose.yml` sets `HEALTH_FILE=/tmp/healthy` for both services and checks it with `test -f /tmp/healthy`.

To run it once by hand with Docker, on the network of the `sentinel-rat` stack:

```bash
docker run --rm --network sentinel-rat_sentinel-rat-net \
  -e DATABASE_URL=postgresql+psycopg://sentinel_user:sentinel_pass@db:5432/sentinel_db \
  -e ANALYSIS_TZ=Europe/Berlin \
  sentinel-rat-pipeline:local python -m sentinel_rat_pipeline.daily_analysis --once
```
