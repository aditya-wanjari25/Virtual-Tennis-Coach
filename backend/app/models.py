"""ORM models. Just one table for now: the analysis job that used to
live in the in-memory JOBS dict in main.py."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class JobModel(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    status: Mapped[str] = mapped_column(String, nullable=False)
    # Which part of the pipeline is currently running. Analysis takes ~30s, so
    # the client needs something more informative than a spinner.
    stage: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    # Which hand holds the racket. Stored, not just passed through, because a
    # recovered job is re-run from this row and chat needs it to read metrics.
    hand: Mapped[str] = mapped_column(String, nullable=False, default="right", server_default="right")

    # Recovery bookkeeping (see app/jobs.py). attempts counts runs that have
    # started, so startup recovery can cap retries of a video that keeps killing
    # the process; started_at is when the CURRENT run began, for the timeout.
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    # The evidence behind `feedback`. Previously these were local variables in
    # _process_video and were discarded once it returned -- the analysis was
    # unauditable after the fact and chat had nothing to ground follow-up
    # questions in. JSONB rather than Text so we can query into them later.
    metrics: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    observations: Mapped[dict | None] = mapped_column(JSONB, nullable=True)

    # Where the uploaded video lives, relative to STORAGE_DIR. Retained after
    # analysis so chat's rewatch_swing tool can re-examine a specific swing.
    # Becomes an S3 key when storage moves off local disk.
    video_key: Mapped[str | None] = mapped_column(String, nullable=True)


class UsageEvent(Base):
    """One billable action (an accepted analysis, a chat message), for rate
    limiting. See app/guardrails/rate_limit.py.

    A table rather than counters in memory: limits must survive the restarts
    Fly's auto-stop causes, or stopping the machine would reset everyone's
    allowance. Rows are pruned at startup once they're past every window.
    """

    __tablename__ = "usage_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    # Keyed hash of the client IP, never the IP itself -- we only need to tell
    # clients apart, not know who they are.
    client_key: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    # Every query is "events of this kind [for this client] since T".
    __table_args__ = (Index("ix_usage_events_kind_client_created", "kind", "client_key", "created_at"),)
