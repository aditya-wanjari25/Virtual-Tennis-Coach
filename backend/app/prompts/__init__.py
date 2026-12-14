"""Every prompt the app sends to a model, in one place.

One module per area, so a prompt can be read, reviewed and iterated on
without touching the code that calls the model:

  coaching.py     Claude Sonnet -- the analysis call that writes the feedback
  chat.py         Claude Sonnet -- the LangGraph chat agent
  perception.py   Gemini -- watching the whole clip, and re-watching one swing
  guardrails.py   Claude Haiku -- screening chat input, reviewing feedback,
                  and the repair instructions sent after a failed review
  metrics.py      how to read the pose metrics, shared by coaching and chat
  containment.py  the framing appended to any prompt that receives untrusted
                  text, so it is identical everywhere it is used

Not here, deliberately:
  - Player-facing copy (refusals, the medical fallback) stays in
    guardrails/classify.py next to the verdicts that produce it. It is shown
    to the player, not sent to a model.
  - Chat tool descriptions stay as docstrings in agent/chat_tools.py.
    LangChain's @tool builds each tool's schema from its docstring, so moving
    the text would mean wiring it back in by hand.
  - handedness.describe() stays with the handedness logic it summarises.
"""
