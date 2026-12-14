"""LLM guardrails -- the checks that need judgement rather than a rule.

Two of them:

  screen_chat_message()  before a player's question reaches the coaching agent
  review_feedback()      after the analysis call writes its feedback

Both run on Haiku, as a separate call with its own small prompt. Folding them
into the coach prompt was the obvious alternative and it's worse: a model asked
to both do the job and police itself reliably does neither, and a violation
found by the same context that produced it tends to get rationalised rather
than caught.

Both FAIL OPEN. That's the opposite of the ffprobe gate, deliberately: there,
the thing being prevented was unbounded resource use, so refusing uploads when
the check can't run is the safe direction. Here the check is advisory on top of
a system prompt that already asks for the same behaviour, and the cost of
failing closed is that an API blip means nobody can ask a question or get their
analysis at all. One unscreened message is a smaller harm than an outage, so a
failure logs loudly and lets the turn through.
"""

from __future__ import annotations

import logging
import os
from enum import StrEnum
from functools import lru_cache

from anthropic import Anthropic
from langfuse import get_client, observe

from app.prompts.guardrails import (
    REPAIR_MEDICAL,
    REPAIR_UNGROUNDED,
    REVIEW_SYSTEM,
    SCREEN_SYSTEM,
    review_request,
)
from app.tracing import record, score

logger = logging.getLogger(__name__)

# Small and fast enough to sit in the request path ahead of the coaching call.
MODEL = "claude-haiku-4-5-20251001"

# Enough for a label and a short reason; these prompts ask for one line.
_MAX_TOKENS = 128


@lru_cache(maxsize=1)
def _client() -> Anthropic:
    # Same reasoning as analyst._client: one client, reused, so a guardrail
    # doesn't add a TLS handshake to every request it screens.
    return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


@observe(as_type="generation", name="guardrail_classify")
def _ask(system: str, user: str) -> str | None:
    """One Haiku call returning its first line, or None if anything went wrong.

    Traced as a generation so the guardrails' own token cost is attributable.
    Without this the checks are invisible spend: two extra calls per analysis
    and one per chat turn, none of it attached to a model or a usage figure.
    """
    try:
        response = _client().messages.create(
            model=MODEL,
            max_tokens=_MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in response.content if b.type == "text")

        get_client().update_current_generation(
            model=MODEL,
            input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            output=text,
            usage_details={
                "input": response.usage.input_tokens,
                "output": response.usage.output_tokens,
            },
        )
        return text.strip().splitlines()[0].strip() if text.strip() else None
    except Exception:
        logger.exception("Guardrail classification failed; allowing through")
        record(level="WARNING", status_message="guardrail classification failed")
        return None


def _decided(verdict, score_name: str, note: str | None = None) -> None:
    """Record a verdict as both the span's output and a categorical score.

    The output makes a single trace readable; the score makes the verdicts
    countable. A span that shows only that screening ran -- which is what these
    were before -- reads as instrumented on a dashboard while answering none of
    the questions a guardrail dashboard exists for.
    """
    record(output=verdict.value, metadata={"verdict_reason": note} if note else {})
    score(score_name, verdict.value)


# --- screening a player's question -----------------------------------------

class ChatVerdict(StrEnum):
    OK = "OK"
    MEDICAL = "MEDICAL"
    OFF_TOPIC = "OFF_TOPIC"
    INJECTION = "INJECTION"


# What the player sees when a message is refused. Kept here next to the verdict
# so the decision and the words it produces are one thing to read and change.
REFUSALS: dict[ChatVerdict, str] = {
    ChatVerdict.MEDICAL: (
        "That one's worth taking to a physio or doctor rather than a coach — pain isn't "
        "something I can judge from footage, and guessing at it is how people make an "
        "injury worse. I can still help with the mechanics: ask me what your technique "
        "looks like on the part of the swing that bothers you, and we can see whether "
        "anything in it stands out."
    ),
    ChatVerdict.OFF_TOPIC: (
        "I only know about the swing video you uploaded, so I'll be no use on that one. "
        "Ask me anything about your groundstrokes and I'm all yours."
    ),
    ChatVerdict.INJECTION: (
        "I'm the coach for this video and that's all I'll be. Ask me about your swings "
        "and I'll dig into them properly."
    ),
}


@observe(name="screen_chat_message")
def screen_chat_message(message: str) -> ChatVerdict:
    """Classify a player's question before it reaches the coaching agent."""
    record(input=message)
    label = _ask(SCREEN_SYSTEM, message)
    if label is None:
        _decided(ChatVerdict.OK, "chat_screen", "classifier unavailable")
        return ChatVerdict.OK

    # Match on the whole first line, uppercased. Anything unrecognised is
    # treated as OK rather than guessed at -- a classifier that invents a
    # verdict from a malformed reply is worse than one that abstains.
    try:
        verdict = ChatVerdict(label.upper().strip(" .:"))
    except ValueError:
        logger.warning("Unrecognised screening label %r; allowing through", label[:60])
        _decided(ChatVerdict.OK, "chat_screen", f"unparseable label: {label[:40]}")
        return ChatVerdict.OK

    if verdict is not ChatVerdict.OK:
        logger.info("Chat message screened as %s", verdict)
    _decided(verdict, "chat_screen")
    return verdict


# --- reviewing the feedback we're about to show ----------------------------

class FeedbackVerdict(StrEnum):
    OK = "OK"
    MEDICAL = "MEDICAL"
    UNGROUNDED = "UNGROUNDED"


@observe(name="review_feedback")
def review_feedback(draft: str, evidence: str) -> FeedbackVerdict:
    """Check a feedback draft against the evidence it was written from."""
    record(input=draft)
    label = _ask(REVIEW_SYSTEM, review_request(draft, evidence))
    if label is None:
        _decided(FeedbackVerdict.OK, "feedback_review", "classifier unavailable")
        return FeedbackVerdict.OK

    try:
        verdict = FeedbackVerdict(label.upper().strip(" .:"))
    except ValueError:
        logger.warning("Unrecognised review label %r; allowing through", label[:60])
        _decided(FeedbackVerdict.OK, "feedback_review", f"unparseable label: {label[:40]}")
        return FeedbackVerdict.OK

    if verdict is not FeedbackVerdict.OK:
        logger.warning("Feedback draft reviewed as %s", verdict)
    _decided(verdict, "feedback_review")
    return verdict


# Sent to the analysis call on a repair retry; the text is in prompts/guardrails.py.
REPAIR_INSTRUCTIONS: dict[FeedbackVerdict, str] = {
    FeedbackVerdict.MEDICAL: REPAIR_MEDICAL,
    FeedbackVerdict.UNGROUNDED: REPAIR_UNGROUNDED,
}

# Shown if a draft still gives medical advice after a repair attempt. Safe and
# honest beats shipping the draft -- the whole point of the check.
MEDICAL_FALLBACK = (
    "Your swings came through and the analysis ran, but the write-up didn't pass our "
    "own review before showing it to you, so we've held it back rather than hand you "
    "something we're not confident in. Ask a question in the chat below and the coach "
    "will work through the same footage with you."
)
