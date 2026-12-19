"""Chat agent -- follow-up questions about an analysed video.

This is the part of the project that genuinely needs LangGraph. Unlike the
analysis path (a fixed sequence, now a plain function), chat:

  - LOOPS: agent -> tools -> agent -> ... until the model stops asking for tools
  - BRANCHES: a conditional edge decides tool-call vs done, per turn
  - has PERSISTENT STATE: the conversation survives between HTTP requests,
    checkpointed in Postgres and keyed by thread_id
  - lets the MODEL decide what happens next, rather than us hardcoding it

    START -> agent --(tool calls?)--> tools --+
               ^                              |
               +------------------------------+
               |
               +--(no)--> END
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Annotated, TypedDict

from langfuse import observe
from langfuse.langchain import CallbackHandler
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from psycopg_pool import ConnectionPool

from app.agent.chat_tools import CHAT_TOOLS
from app.db import get_session, libpq_url
from app.guardrails.classify import REFUSALS, ChatVerdict, screen_chat_message
from app.guardrails.containment import contain
from app.models import JobModel
from app.prompts.chat import CHAT_SYSTEM_PROMPT, FEEDBACK_PREAMBLE, FEEDBACK_UNAVAILABLE
from app.tracing import job_session, record

MODEL = "claude-sonnet-5"

def system_prompt_for(feedback: str | None) -> str:
    """The chat system prompt for one job, with the feedback it refers to.

    The base prompt tells the model "you already gave them written feedback;
    they can see it". Until this existed that was untrue from the model's side:
    the feedback was in the database and on the player's screen, but in none of
    the chat's context. Asked "why does that matter?" or "what should I work on
    first?", the model had to reconstruct what it had probably said from the
    metrics -- or invent it.

    Up front rather than behind a tool: it's ~300 words and relevant to nearly
    every question, so a tool would be called almost every turn, and a model
    that forgot to call it would answer about feedback it hadn't read.

    Contained, because it is model-written text built partly from Gemini's
    observations of the video, so it can carry what the video carried.
    Appended after the static prompt so the shared prefix stays cacheable.
    """
    if not feedback:
        return f"{CHAT_SYSTEM_PROMPT}\n{FEEDBACK_UNAVAILABLE}"
    return (
        f"{CHAT_SYSTEM_PROMPT}\n{FEEDBACK_PREAMBLE}\n"
        f"{contain(feedback, source='coaching-feedback')}"
    )


def _prompt_messages(state: "ChatState") -> list[AnyMessage]:
    """Everything the chat model sees on one call: the job's system prompt, then
    the conversation so far (including earlier tool calls and their results)."""
    prompt = system_prompt_for(_feedback_for(state["job_id"]))
    return [SystemMessage(content=prompt), *state["messages"]]


def _feedback_for(job_id: str) -> str | None:
    session = get_session()
    try:
        job = session.get(JobModel, job_id)
        return job.feedback if job else None
    finally:
        session.close()


class ChatState(TypedDict):
    # add_messages is a reducer: nodes return only NEW messages and LangGraph
    # appends them, rather than each node rebuilding the whole history.
    messages: Annotated[list[AnyMessage], add_messages]
    # Read by the tools via InjectedState; never shown to the model.
    job_id: str


@lru_cache(maxsize=1)
def _checkpointer() -> PostgresSaver:
    """Postgres-backed conversation persistence, one pool for the process.

    PostgresSaver.from_conn_string is a context manager, which doesn't suit a
    checkpointer that has to outlive a single request -- so we own the pool and
    construct the saver directly. Note it wants a raw libpq URL; DATABASE_URL is
    SQLAlchemy-flavoured (postgresql+psycopg://) and needs the driver stripped.
    """
    pool = ConnectionPool(conninfo=libpq_url(), max_size=5, kwargs={"autocommit": True})
    saver = PostgresSaver(pool)
    saver.setup()  # idempotent; creates the checkpoint tables on first run
    _pools.append(pool)
    return saver


# Pools opened by _checkpointer(), so the app can close them on shutdown.
# Without this, psycopg_pool logs "couldn't stop thread ... within 5.0 seconds"
# at exit because its worker threads are still running.
_pools: list[ConnectionPool] = []


def close_pools() -> None:
    for pool in _pools:
        pool.close()
    _pools.clear()


@lru_cache(maxsize=1)
def _tracer() -> CallbackHandler:
    """Langfuse's LangChain callback handler.

    This is what makes the chat feature visible at all. Everything the graph
    does -- the agent loop, which tool it chose, how many iterations it took,
    per-turn token usage -- reaches Langfuse through here. Without it the only
    chat span that existed was rewatch_swing's own, which, having no parent,
    emitted an orphan trace: a Gemini cost with nothing to attribute it to.
    """
    return CallbackHandler()


@lru_cache(maxsize=1)
def _graph():
    model = ChatAnthropic(
        model=MODEL,
        max_tokens=2048,
        api_key=os.environ["ANTHROPIC_API_KEY"],
    ).bind_tools(CHAT_TOOLS)

    def agent(state: ChatState) -> dict:
        # System prompt is prepended per call rather than stored in state, so it
        # stays editable without rewriting every checkpointed conversation.
        #
        # The feedback is read from the job row here, by the job_id already in
        # state. Passing it in through the run's `configurable` looked neater but
        # was checked and rejected: LangGraph writes configurable values into
        # every checkpoint's metadata, which would copy the feedback into each
        # saved step of the conversation. One primary-key read per model call is
        # noise next to the model call itself.
        response = model.invoke(_prompt_messages(state))
        return {"messages": [response]}

    graph = StateGraph(ChatState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(CHAT_TOOLS))

    graph.add_edge(START, "agent")
    # tools_condition routes to "tools" when the last message has tool calls,
    # otherwise to END. This is the conditional edge the analysis path never had.
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")  # the cycle

    return graph.compile(checkpointer=_checkpointer())


def _text_of(message) -> str:
    """Flatten a message's content to plain text.

    LangChain message content is either a string or a list of content blocks --
    Sonnet 5 runs adaptive thinking by default, so a reply often arrives as
    [{'type': 'thinking', ...}, {'type': 'text', 'text': ...}]. Returning that
    list raw fails response validation and would leak reasoning to the client.
    """
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def record_turn(graph, config: dict, job_id: str, message: str, reply: str) -> None:
    """Write a question and its answer into graph state without running the graph.

    Needed because a refused turn still has to exist in the conversation. The
    client refetches history from the checkpointer after every send, so a reply
    that was only returned over HTTP would appear once and then vanish on the
    refetch -- leaving the player looking at their own question with no answer
    under it.
    """
    graph.update_state(
        config,
        {"messages": [HumanMessage(content=message), AIMessage(content=reply)], "job_id": job_id},
    )


@observe(name="chat_turn")
def ask(job_id: str, message: str) -> str:
    """Send one user message; returns the assistant's reply.

    Wrapped in a span so the whole turn is one trace: the guardrail screen and
    the agent run nest under it instead of each emitting its own disconnected
    trace, which is what happened before.

    History is loaded and saved automatically by the checkpointer, keyed on
    thread_id -- so the caller passes only the new message, not the transcript.
    """
    # job_id on the span is what makes a trace findable from a support
    # question: without it there is no way back from "this answer was wrong"
    # to the turn that produced it. The session groups the turn with the
    # video's upload and analysis.
    record(input=message, metadata={"job_id": job_id})
    with job_session(job_id):
        return _turn(job_id, message)


def _turn(job_id: str, message: str) -> str:
    config = {"configurable": {"thread_id": job_id}}

    # Screened before the agent runs, so a refused message never reaches the
    # model, the tools, or the video. The refusal is recorded as a real turn
    # rather than returned on the side -- see record_turn.
    verdict = screen_chat_message(message)
    if verdict is not ChatVerdict.OK:
        reply = REFUSALS[verdict]
        record_turn(_graph(), config, job_id, message, reply)
        record(output=reply)
        return reply

    result = _graph().invoke(
        {"messages": [{"role": "user", "content": message}], "job_id": job_id},
        config={**config, "callbacks": [_tracer()]},
    )
    reply = _text_of(result["messages"][-1])
    record(output=reply)
    return reply


def history(job_id: str) -> list[dict]:
    """Past turns for a conversation, for rendering the UI on page load."""
    config = {"configurable": {"thread_id": job_id}}
    state = _graph().get_state(config)
    if not state.values:
        return []

    out: list[dict] = []
    for m in state.values.get("messages", []):
        role = getattr(m, "type", None)
        if role not in ("human", "ai"):
            continue  # skip tool calls/results -- internal, not conversation
        text = _text_of(m)
        if text.strip():
            out.append({"role": "user" if role == "human" else "assistant", "content": text})
    return out
