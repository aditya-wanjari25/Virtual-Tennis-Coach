"""Recovery policy for analysis jobs that never finished.

Analysis runs in a FastAPI BackgroundTask, i.e. a thread inside the web
process. If that process dies mid-analysis -- a deploy, a crash, or Fly
auto-stopping an idle machine after the user closed the tab -- nothing is left
to finish the job, and its row sits at "processing" forever. The client then
polls a progress screen that never ends.

This module decides what to do with such jobs. It is deliberately pure (plain
values in, a decision out) so the rules are testable without a database or a
running pipeline; main.py does the I/O.

Two separate failure modes, two mechanisms:

  * The process died.   Detected at startup: on a single-instance deployment,
                        any job still pending/processing when the process boots
                        was orphaned by the previous one. Re-run it, because the
                        video is on persistent storage -- up to a retry cap.

  * The process lives,  Detected on read: a job processing for longer than
    but the job hung.   JOB_TIMEOUT_S is reported as failed. A Python thread
                        can't be killed safely, so the hung work isn't stopped;
                        the pipeline checks before writing results and discards
                        them if the job was already failed.

Why not a real queue (Celery/RQ/arq)? Those solve this plus things we don't
need yet: multiple workers, scheduling, distribution. One machine, one process
and a persistent volume make startup recovery sufficient. The assumption that
breaks this is running more than one instance -- see recover_on_startup in
main.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

# Total runs a job gets, including the first. A video that reliably kills the
# process (a decoder segfault, OOM on a pathological file) would otherwise be
# retried on every boot forever, taking the machine down each time.
MAX_ATTEMPTS = int(os.environ.get("JOB_MAX_ATTEMPTS", "2"))

# Normal analyses take 30-90s (longer under emulation). Ten minutes is far past
# any healthy run, so hitting it means something is hung, not slow.
JOB_TIMEOUT_S = int(os.environ.get("JOB_TIMEOUT_S", "600"))

UNFINISHED = ("pending", "processing")

# Player-facing messages. They end up in jobs.error, which the UI shows as-is.
INTERRUPTED_TOO_OFTEN = (
    "The analysis was interrupted and couldn't be completed. Please try uploading the video again."
)
VIDEO_GONE = "The video for this analysis is no longer available. Please upload it again."
TIMED_OUT = "The analysis took too long and was stopped. Please try uploading the video again."


@dataclass(frozen=True)
class Recovery:
    """What to do with one orphaned job: re-run it, or fail it with a reason."""

    requeue: bool
    error: str | None = None


def plan_recovery(attempts: int, video_exists: bool, max_attempts: int = MAX_ATTEMPTS) -> Recovery:
    """Decide the fate of a job found unfinished at startup.

    `attempts` counts runs that have started. A job that was accepted but never
    started (the process died before the background task ran) has 0 and is
    always worth running.
    """
    if not video_exists:
        # Retention purge or a lost volume. Nothing to re-run against.
        return Recovery(requeue=False, error=VIDEO_GONE)
    if attempts >= max_attempts:
        return Recovery(requeue=False, error=INTERRUPTED_TOO_OFTEN)
    return Recovery(requeue=True)


def is_timed_out(status: str, started_at: datetime | None, now: datetime, timeout_s: int = JOB_TIMEOUT_S) -> bool:
    """True if a job has been processing for longer than any healthy run takes.

    Pending jobs are never timed out here: they haven't started, so their age
    says nothing about a hang, and startup recovery owns them.
    """
    if status != "processing" or started_at is None:
        return False
    # The column is timezone-aware and Postgres returns aware values, but a
    # backend that drops the zone (SQLite) must not turn the poll into a 500.
    # We only ever write UTC, so a naive value is UTC.
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)
    return now - started_at > timedelta(seconds=timeout_s)
