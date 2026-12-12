"""Rate limits on the actions that cost money.

Every accepted upload runs a Gemini video call and one or two Claude calls;
every chat message runs a Haiku screen and a Claude agent turn. The upload
guardrails bound the cost of ONE request. Nothing bounded how many requests
arrive -- a loop posting /videos turns straight into an API bill.

Two layers, because each covers the other's gap:

  * Per client (hashed IP), per hour. Stops one person or script hammering
    the app, and is invisible to anyone using it normally.
  * Global, per day, on analyses only. Per-IP limits don't stop someone
    spreading requests across many addresses; a global cap puts a ceiling on
    the worst-case bill whatever the traffic looks like. Chat has no global
    cap because it is already scoped to existing analyses, which are capped.

State lives in Postgres (usage_events) rather than memory so a restart --
which Fly's auto-stop does routinely -- doesn't reset everyone's allowance.
No Redis: one machine with a database already has everything this needs.

Known gap: check-then-record isn't atomic, so two requests arriving in the
same instant can both pass at the boundary. At this traffic level that means a
limit of 5 might occasionally admit 6, which is fine; a hard guarantee would
need a lock or a single conditional INSERT.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import Request
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.models import UsageEvent

logger = logging.getLogger(__name__)

ANALYSIS = "analysis"
CHAT = "chat"

HOUR = timedelta(hours=1)
DAY = timedelta(days=1)


def _limit(name: str, default: int) -> int:
    # 0 disables a limit, for local development and load testing.
    return int(os.environ.get(name, str(default)))


UPLOADS_PER_CLIENT_PER_HOUR = _limit("UPLOADS_PER_CLIENT_PER_HOUR", 5)
ANALYSES_PER_DAY = _limit("ANALYSES_PER_DAY", 50)
CHAT_MESSAGES_PER_CLIENT_PER_HOUR = _limit("CHAT_MESSAGES_PER_CLIENT_PER_HOUR", 30)


@dataclass(frozen=True)
class Limit:
    kind: str
    max_events: int
    window: timedelta
    per_client: bool
    message: str


UPLOAD_LIMITS = (
    Limit(
        ANALYSIS, UPLOADS_PER_CLIENT_PER_HOUR, HOUR, per_client=True,
        message="You've analyzed a lot of videos in the last hour. Please try again a little later.",
    ),
    Limit(
        ANALYSIS, ANALYSES_PER_DAY, DAY, per_client=False,
        message="We've reached today's limit on new analyses. Please try again tomorrow.",
    ),
)

CHAT_LIMITS = (
    Limit(
        CHAT, CHAT_MESSAGES_PER_CLIENT_PER_HOUR, HOUR, per_client=True,
        message="You've sent a lot of questions in the last hour. Please try again a little later.",
    ),
)


class RateLimited(Exception):
    """Carries what the 429 response needs."""

    def __init__(self, message: str, retry_after_s: int) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after_s = retry_after_s


# --- identifying a client ----------------------------------------------------

_SECRET = os.environ.get("RATE_LIMIT_SECRET", "")
if not _SECRET:
    # Fine locally. In production, set it: without a secret the hash is a plain
    # SHA-256 of the IP, and the IPv4 space is small enough to reverse that.
    logger.warning("RATE_LIMIT_SECRET is not set; client keys are unkeyed hashes")


def client_ip(request: Request) -> str:
    """The real client address.

    On Fly every request arrives from Fly's proxy, so request.client is the
    proxy and every user would share one allowance. Fly puts the original
    address in Fly-Client-IP. That header is trusted ONLY when running on Fly
    (which sets FLY_APP_NAME): anywhere else a client could send it themselves
    and pick a fresh identity per request.
    """
    if os.environ.get("FLY_APP_NAME"):
        forwarded = request.headers.get("fly-client-ip")
        if forwarded:
            return forwarded.strip()
    return request.client.host if request.client else "unknown"


def client_key(ip: str) -> str:
    """Stable per IP, not reversible to it (given a secret)."""
    return hmac.new(_SECRET.encode(), ip.encode(), hashlib.sha256).hexdigest()[:32]


# --- the policy ---------------------------------------------------------------

def check(session: Session, limits: tuple[Limit, ...], key: str, now: datetime | None = None) -> None:
    """Raise RateLimited if any limit is already used up. Records nothing."""
    now = now or datetime.now(timezone.utc)
    for limit in limits:
        if limit.max_events <= 0:
            continue
        since = now - limit.window
        query = select(func.count(), func.min(UsageEvent.created_at)).where(
            UsageEvent.kind == limit.kind, UsageEvent.created_at > since
        )
        if limit.per_client:
            query = query.where(UsageEvent.client_key == key)
        count, oldest = session.execute(query).one()
        if count >= limit.max_events:
            raise RateLimited(limit.message, _retry_after(oldest, limit.window, now))


def record(session: Session, kind: str, key: str, now: datetime | None = None) -> None:
    """Count one action. The caller commits, so it lands with the work it pays for."""
    session.add(UsageEvent(kind=kind, client_key=key, created_at=now or datetime.now(timezone.utc)))


def prune(session: Session, now: datetime | None = None) -> int:
    """Delete events older than the longest window. Called at startup."""
    now = now or datetime.now(timezone.utc)
    result = session.execute(delete(UsageEvent).where(UsageEvent.created_at < now - DAY))
    session.commit()
    return result.rowcount or 0


def _retry_after(oldest: datetime | None, window: timedelta, now: datetime) -> int:
    """Seconds until the oldest event in the window ages out and frees a slot."""
    if oldest is None:
        return int(window.total_seconds())
    if oldest.tzinfo is None:  # SQLite drops the zone; we only ever write UTC
        oldest = oldest.replace(tzinfo=timezone.utc)
    return max(1, int((oldest + window - now).total_seconds()) + 1)
