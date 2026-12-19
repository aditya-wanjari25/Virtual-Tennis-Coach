"""Small wrappers around the Langfuse client.

Everything here swallows its own exceptions. Tracing calls sit inside the
request path now -- the chat guardrail runs before every reply, and the upload
route records its own outcome -- so an error from the observability layer would
surface to a player as a failed request. Losing a span is the right trade
against losing the response it describes.

The existing update_current_generation calls in analyst and perception are
unguarded; those run inside a background job where a raised exception becomes a
failed job rather than a 500, so the exposure is different.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langfuse import get_client, propagate_attributes

logger = logging.getLogger(__name__)


def record(**fields) -> None:
    """Attach input/output/metadata to the current span."""
    try:
        get_client().update_current_span(**fields)
    except Exception:
        logger.debug("Could not record span fields", exc_info=True)


def score(name: str, value: str) -> None:
    """Attach a categorical score to the current span.

    A score rather than only a metadata field because scores are what Langfuse
    aggregates: "how many messages did we refuse this week" is a chart over
    these, where the same value buried in metadata is a text search.

    No `comment` parameter, deliberately. It was here, and it never persisted:
    across four score names every fetched row came back with comment=None. The
    reason now travels in span metadata instead, which is verified to survive.
    A parameter that looks like it records something and doesn't is worse than
    no parameter at all.
    """
    try:
        get_client().score_current_span(name=name, value=value, data_type="CATEGORICAL")
    except Exception:
        logger.debug("Could not record span score", exc_info=True)


def fail(message: str) -> None:
    """Mark the current span as an error.

    For failures the code catches and handles itself. Langfuse only sees an
    exception that escapes an @observe'd function, so a job that fails and
    records the error on its row would otherwise trace as a success.
    """
    record(level="ERROR", status_message=message[:500])


@contextmanager
def _guarded(make_cm) -> Iterator[None]:
    """Enter a Langfuse context manager without letting Langfuse fail the body.

    If entering or leaving the context fails, the body still runs and its own
    exceptions still propagate unchanged: only the tracing is lost.
    """
    try:
        cm = make_cm()
        cm.__enter__()
    except Exception:
        logger.debug("Could not open tracing context", exc_info=True)
        yield
        return
    try:
        yield
    except BaseException as e:
        try:
            cm.__exit__(type(e), e, e.__traceback__)
        except Exception:
            logger.debug("Could not close tracing context", exc_info=True)
        raise
    else:
        try:
            cm.__exit__(None, None, None)
        except Exception:
            logger.debug("Could not close tracing context", exc_info=True)


def job_session(job_id: str) -> Any:
    """Group everything traced inside this block under the job's Langfuse session.

    One video's upload, analysis and every chat turn are separate traces (they
    happen in separate requests). Tagging them all with session_id=job_id lets
    Langfuse show them together as one session. Applies to the current span and
    every span opened inside the block.
    """
    return _guarded(lambda: propagate_attributes(session_id=job_id))


def step(name: str) -> Any:
    """A child span timing one stage of work that isn't a model call.

    Input and output aren't captured automatically: these stages pass pose
    arrays around, which are large and useless in a trace. Use record() inside
    the block to attach a small summary instead.
    """
    return _guarded(lambda: get_client().start_as_current_observation(name=name, as_type="span"))
