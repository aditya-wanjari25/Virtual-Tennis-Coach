"""FastAPI app: upload a swing video, get back coaching feedback.

Processing (pose extraction + metrics + the LangGraph agent) takes real
time -- too long to block an HTTP request -- so uploads kick off a
background task and the client polls for the result. Job state lives in
Postgres so it survives restarts and works across multiple workers.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from langfuse import get_client, observe
from pydantic import BaseModel, ConfigDict, Field

from app.agent.analyst import analyze as analyze_swings
from app.agent.chat import ask as chat_ask, close_pools, history as chat_history
from app.analysis.handedness import Hand, as_right_handed
from app.analysis.metrics import compute_swing_metrics
from app.analysis.overlay import pose_track, save_track, track_path
from app.analysis.perception import analyze_video
from app.analysis.phases import segment_swings
from app.analysis.pose_extraction import extract_pose_sequence
from app.db import get_session
from app.guardrails import (
    MAX_CHAT_CHARS,
    VideoRejected,
    check_filename,
    stream_to_disk,
    validate_video_file,
)
from app.guardrails import rate_limit
from app.guardrails.content import NOT_TENNIS, check_tennis
from app.jobs import TIMED_OUT, UNFINISHED, is_timed_out, plan_recovery
from app.models import JobModel
from app.tracing import fail, job_session, record, score, step

load_dotenv()
# Tags every trace with where it came from. Production sets this to
# "production" in fly.toml; anything else (local dev, the compose stack) is
# "development", so local runs can't be mistaken for real traffic in Langfuse.
# Set before the first traced call, which is when the Langfuse client reads it.
os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", "development")

logger = logging.getLogger(__name__)


VIDEO_RETENTION_DAYS = int(os.environ.get("VIDEO_RETENTION_DAYS", "7"))


def _purge_old_videos() -> None:
    """Delete stored videos past the retention window.

    We stopped deleting videos after analysis so chat's rewatch_swing could use
    them, which left storage growing without bound. This is the replacement --
    a sweep at startup, which is enough for a single-instance deployment. Object
    storage lifecycle rules replace it when this moves to S3.
    """
    if not STORAGE_DIR.exists():
        return
    cutoff = time.time() - VIDEO_RETENTION_DAYS * 86400
    freed = 0
    for path in STORAGE_DIR.iterdir():
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                freed += path.stat().st_size
                path.unlink()
        except OSError:
            logger.warning("Could not purge %s", path.name, exc_info=True)
    if freed:
        logger.info("Purged %.1f MB of videos older than %d days", freed / 1e6, VIDEO_RETENTION_DAYS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _purge_old_videos()
    # After the purge, so a job whose video was just purged is failed with a
    # clear reason rather than re-run against a missing file.
    # Old usage events are past every limit window; nothing reads them again.
    try:
        with get_session() as session:
            rate_limit.prune(session)
    except Exception:
        logger.exception("Pruning usage events failed; continuing")

    # Best-effort: a failure here must not stop the app from booting. Unrecovered
    # jobs stay stuck (the pre-recovery behaviour) and get another chance at the
    # next start, whereas a crash here would take uploads, chat and the health
    # check down with it.
    try:
        recovered = _recover_interrupted_jobs()
    except Exception:
        logger.exception("Job recovery failed; starting without it")
        recovered = []
    if recovered:
        # A daemon thread rather than awaiting: the machine must answer health
        # checks and serve the polling client while the backlog runs.
        threading.Thread(target=_run_recovered, args=(recovered,), name="job-recovery", daemon=True).start()
    yield
    get_client().flush()  # make sure any in-flight traces are sent before the process exits
    close_pools()  # checkpointer connection pools


app = FastAPI(title="baseline.ai", lifespan=lifespan)

# Which browser origins may call this API. Comma-separated env var so the
# deployed frontend's origin can be set per environment -- hardcoding localhost
# means every request from a deployed frontend fails CORS.
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

STORAGE_DIR = Path(__file__).parents[1] / "storage" / "videos"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    ERROR = "error"


class Stage(str, Enum):
    """Pipeline steps, surfaced so the client can show real progress rather
    than a spinner for the ~30s an analysis takes."""

    TRACKING = "tracking"   # pose extraction + swing segmentation
    WATCHING = "watching"   # Gemini video perception
    COACHING = "coaching"   # Claude writes the feedback


class Job(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: JobStatus
    stage: Stage | None = None
    created_at: datetime
    feedback: str | None = None
    error: str | None = None
    hand: Hand = "right"
    # Lets the UI say "3 swings analysed" without shipping the whole payload.
    swing_count: int | None = None


class UploadResponse(BaseModel):
    job_id: str


@observe(name="analyze_swing_video")
def _process_video(job_id: str, video_path: Path) -> None:
    record(metadata={"job_id": job_id})
    with job_session(job_id):
        _run_analysis(job_id, video_path)


def _run_analysis(job_id: str, video_path: Path) -> None:
    session = get_session()
    try:
        job = session.get(JobModel, job_id)
        job.status = JobStatus.PROCESSING
        # Counted and stamped before any work, and committed straight away: if
        # this run kills the process, startup recovery needs to know it started.
        job.attempts += 1
        job.started_at = datetime.now(timezone.utc)
        job.error = None
        session.commit()

        def stage(name: str) -> None:
            job.stage = name
            session.commit()

        # Read from the row rather than passed in, so a recovered re-run gets
        # the same handedness as the original upload.
        hand = job.hand

        stage(Stage.TRACKING)
        # Before anything else, and before any paid call: is this tennis at
        # all? See guardrails/content.py. Part of the tracking stage rather
        # than a stage of its own -- to the player it's all "looking at the
        # video", and a rejection reads the same either way.
        with step("tennis_check"):
            verdict = check_tennis(video_path)
            record(output=verdict.summary())
        logger.info("Tennis check for %s: %s", job_id, verdict.summary())
        if not verdict.is_tennis:
            raise ValueError(NOT_TENNIS)

        # The CPU stages get spans of their own: they are most of an analysis's
        # wall time, and without them a trace shows only the model calls.
        with step("pose_extraction"):
            pose = extract_pose_sequence(video_path)
            record(output={"frames": len(pose)})
        # Metrics always run on a right-handed pose; see analysis/handedness.py.
        # Swing indices and timestamps are unchanged by the mirror, so `swings`
        # still lines up with the real video for perception below.
        analysis_pose = as_right_handed(pose, hand)
        with step("swing_detection"):
            swings = segment_swings(analysis_pose, hand="right")
            record(output={"swings": len(swings)})
        if not swings:
            raise ValueError("No swings detected in video")
        with step("swing_metrics"):
            swing_metrics = [asdict(compute_swing_metrics(analysis_pose, s, hand="right")) for s in swings]

        # Returns None on failure rather than raising -- perception is
        # supplementary, so losing it degrades the analysis to metrics-only
        # instead of failing the job.
        stage(Stage.WATCHING)
        observations = analyze_video(video_path, pose, swings, hand=hand)

        stage(Stage.COACHING)
        feedback = analyze_swings(swing_metrics, observations, hand=hand)

        if not _still_ours(session, job):
            return
        # For the results page's skeleton overlay. Supplementary, like
        # perception: an analysis without it is still a complete analysis.
        try:
            save_track(pose_track(pose), track_path(STORAGE_DIR, job_id))
        except Exception:
            logger.warning("Could not save pose track for %s", job_id, exc_info=True)
        # Persist the evidence, not just the conclusion: chat grounds follow-up
        # questions in these, and without them the feedback is unauditable.
        job.metrics = swing_metrics
        job.observations = observations
        job.feedback = feedback
        job.status = JobStatus.DONE
        job.stage = None
        session.commit()
    except Exception as e:
        # Handled here rather than raised, so Langfuse would never see it:
        # without this a failed job traces exactly like a successful one.
        fail(str(e))
        session.rollback()
        job = session.get(JobModel, job_id)
        if job is not None and _still_ours(session, job):
            job.error = str(e)
            job.status = JobStatus.ERROR
            session.commit()
    finally:
        session.close()
        # The video is deliberately NOT deleted here -- chat's rewatch_swing
        # tool needs it to re-examine a specific swing. _purge_old_videos
        # bounds storage instead.


def _still_ours(session, job: JobModel) -> bool:
    """Whether this run may still write its outcome.

    False once the job has been failed by the timeout check while this run was
    hung. The run can't be killed, so it may finish later; without this check a
    late result would flip a job the client already saw fail back to "done".
    """
    session.refresh(job)
    if job.status != JobStatus.PROCESSING:
        logger.warning("Discarding result for job %s: already %s", job.id, job.status)
        return False
    return True


def _recover_interrupted_jobs() -> list[tuple[str, Path]]:
    """Find jobs a previous process left unfinished; fail or re-queue each.

    Every pending/processing row at boot is orphaned ONLY because this runs a
    single process on a single machine: nothing else could be working on them.
    With more than one instance, a booting machine would steal jobs another is
    mid-way through -- at that point this needs a lease (a heartbeat column, or
    SELECT ... FOR UPDATE SKIP LOCKED) or a real queue.

    Returns the jobs to re-run. Running them is the caller's job, so this stays
    quick and startup isn't held up by analyses.
    """
    session = get_session()
    requeue: list[tuple[str, Path]] = []
    try:
        orphans = session.query(JobModel).filter(JobModel.status.in_(UNFINISHED)).order_by(JobModel.created_at).all()
        for job in orphans:
            video_path = STORAGE_DIR / job.video_key if job.video_key else None
            plan = plan_recovery(job.attempts, video_path is not None and video_path.is_file())
            if plan.requeue:
                job.status = JobStatus.PENDING
                job.stage = None
                requeue.append((job.id, video_path))
            else:
                job.status = JobStatus.ERROR
                job.stage = None
                job.error = plan.error
            logger.info("Recovered job %s (attempts=%d): %s", job.id, job.attempts, "requeued" if plan.requeue else "failed")
        session.commit()
    finally:
        session.close()
    return requeue


def _enforce(session, limits, key: str) -> None:
    """Rate-limit check as an HTTP 429. Retry-After lets well-behaved clients
    (and our own UI's copy) know when to come back instead of guessing."""
    try:
        rate_limit.check(session, limits, key)
    except rate_limit.RateLimited as e:
        logger.info("Rate limited (%s): %s", key[:8], e.message)
        record(output=e.message, metadata={"retry_after_s": e.retry_after_s})
        score("rate_limited", "yes")
        raise HTTPException(status_code=429, detail=e.message, headers={"Retry-After": str(e.retry_after_s)}) from e


def _run_recovered(jobs: list[tuple[str, Path]]) -> None:
    """Re-run recovered jobs one at a time.

    Sequential on purpose: a backlog after an outage would otherwise start N
    pose extractions at once on a 1 GB machine, which is how you get the OOM
    that orphans them all again.
    """
    for job_id, video_path in jobs:
        _process_video(job_id, video_path)


@app.post("/videos", response_model=UploadResponse)
@observe(name="upload_video")
async def upload_video(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile,
    # Optional with a default, so older clients that don't send it keep working.
    # Literal makes FastAPI reject anything else with a 422 before any work.
    hand: Hand = Form("right"),
) -> UploadResponse:
    # Limits first, before reading the body: a client that's over its allowance
    # shouldn't get to push 100 MB at us just to be told no.
    key = rate_limit.client_key(rate_limit.client_ip(request))
    with get_session() as session:
        _enforce(session, rate_limit.UPLOAD_LIMITS, key)

    # Validate before the job row and background task exist, so a bad upload
    # gets an immediate, specific error instead of becoming a job the client
    # only discovers has failed ~30s later behind a polling spinner.
    #
    # stream_to_disk also replaces the unbounded read loop that used to live
    # here: it streams in chunks (so a 100MB upload isn't a 100MB memory spike)
    # AND stops at the size cap, which the old loop had no notion of.
    video_path: Path | None = None
    try:
        suffix = check_filename(file.filename)
        job_id = str(uuid.uuid4())
        video_path = STORAGE_DIR / f"{job_id}{suffix}"
        await stream_to_disk(file, video_path)
        validate_video_file(video_path)
    except VideoRejected as e:
        # unlink is idempotent here -- stream_to_disk cleans up its own partial
        # writes, so this is for the probe rejecting a fully-written file.
        if video_path is not None:
            video_path.unlink(missing_ok=True)
        logger.info("Rejected upload (%d): %s", e.status, e.detail)
        # Recorded as well as logged. A rejection that only exists in stdout
        # can't answer "are real users hitting these limits" -- which is the
        # signal that tells us a limit is set wrong rather than working.
        record(output=e.detail, metadata={"status": e.status})
        score("upload_outcome", "rejected")
        raise HTTPException(status_code=e.status, detail=e.detail) from e

    session = get_session()
    try:
        session.add(JobModel(id=job_id, status=JobStatus.PENDING, video_key=video_path.name, hand=hand))
        # Same commit as the job: an analysis is counted if and only if it exists.
        # Rejected uploads above don't count -- they cost an ffprobe, not an LLM.
        rate_limit.record(session, rate_limit.ANALYSIS, key)
        session.commit()
    except Exception:
        # Without a row nothing will ever reference this file: not the pipeline,
        # not recovery, not the retention purge's bookkeeping. Remove it now.
        video_path.unlink(missing_ok=True)
        raise
    finally:
        session.close()

    background_tasks.add_task(_process_video, job_id, video_path)

    # Only accepted uploads join the job's session: a rejected one has no job.
    with job_session(job_id):
        record(metadata={"job_id": job_id, "hand": hand})
        score("upload_outcome", "accepted")
    return UploadResponse(job_id=job_id)


class Swing(BaseModel):
    """One swing, as the UI needs it.

    Metrics are deliberately NOT sent as raw values. Our rotation figures are
    angles of a 2D projected shoulder line from a back view -- the absolute
    number isn't in units a player thinks in, and quoting it implies precision
    we don't have. What IS trustworthy is how a quantity compares across the
    swings in one video, so each metric ships as a 0-1 position within this
    video's own range, for relative bars rather than numbers.
    """

    index: int
    contact_time_s: float
    observations: dict[str, str] = {}
    relative: dict[str, float] = {}


# Metrics worth comparing across swings, with player-facing labels.
_COMPARABLE = {
    "max_shoulder_rotation_during_backswing_deg": "Shoulder turn",
    "stance_width_at_contact": "Stance width",
    "swing_path_width": "Swing size",
    "arm_extension_at_contact": "Arm extension",
}


def _relative(metrics: list[dict], key: str) -> list[float | None]:
    """Each swing's value as a 0-1 position within this video's own range."""
    raw = [m.get(key) for m in metrics]
    vals = [abs(v) for v in raw if isinstance(v, (int, float))]
    if len(vals) < 2:
        return [None] * len(raw)
    lo, hi = min(vals), max(vals)
    span = hi - lo
    return [
        None if not isinstance(v, (int, float)) else (0.5 if span == 0 else (abs(v) - lo) / span)
        for v in raw
    ]


@app.get("/videos/{job_id}/swings", response_model=list[Swing])
async def get_swings(job_id: str) -> list[Swing]:
    """Per-swing breakdown, so the UI can show the evidence behind the feedback."""
    session = get_session()
    try:
        job = session.get(JobModel, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        metrics, observations = job.metrics or [], job.observations or {}
    finally:
        session.close()

    obs_by_index = {s.get("swing_index"): s for s in observations.get("swings", [])}
    rel = {label: _relative(metrics, key) for key, label in _COMPARABLE.items()}

    out = []
    for i, m in enumerate(metrics):
        obs = obs_by_index.get(i + 1, {})
        out.append(
            Swing(
                index=i + 1,
                contact_time_s=m.get("contact_time_s", 0.0),
                observations={
                    k: v for k, v in obs.items()
                    if k != "swing_index" and isinstance(v, str) and v.strip()
                },
                relative={label: vals[i] for label, vals in rel.items() if vals[i] is not None},
            )
        )
    return out


@app.get("/videos/{job_id}/file")
async def get_video_file(job_id: str) -> FileResponse:
    """Serve the uploaded video back for playback.

    FileResponse handles HTTP range requests, which is what makes seeking work
    in a <video> element -- without 206 responses the browser can only play
    from the start.
    """
    session = get_session()
    try:
        job = session.get(JobModel, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        key = job.video_key
    finally:
        session.close()

    if not key:
        raise HTTPException(status_code=404, detail="No video stored for this analysis")

    # Guard against a crafted video_key escaping the storage directory.
    path = (STORAGE_DIR / key).resolve()
    if not path.is_relative_to(STORAGE_DIR.resolve()) or not path.exists():
        raise HTTPException(status_code=404, detail="Video file is no longer available")

    return FileResponse(path, media_type="video/mp4")


@app.get("/videos/{job_id}/pose")
async def get_pose_track(job_id: str) -> Response:
    """The pose track behind the analysis, for the skeleton overlay.

    Stored gzipped and sent as-is with Content-Encoding: gzip, so the browser
    inflates it and the server never does: a 90s clip's track is ~5x smaller
    on the wire this way. 404 for analyses from before tracks were kept, which
    the UI reads as "no overlay for this one".
    """
    session = get_session()
    try:
        if session.get(JobModel, job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
    finally:
        session.close()

    # job_id came from the URL, but it has just matched a row, and ids are
    # server-generated UUIDs -- so it can't name a path outside STORAGE_DIR.
    path = track_path(STORAGE_DIR, job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="No pose track for this analysis")

    return Response(
        content=path.read_bytes(),
        media_type="application/json",
        headers={
            "Content-Encoding": "gzip",
            # Not cached by the browser: a re-analysis or backfill rewrites
            # the file, and a stale track is a skeleton out of step with the
            # video. It's small, and the UI holds it for the page's lifetime.
            "Cache-Control": "no-cache",
        },
    )


class ChatRequest(BaseModel):
    # Capped so a scripted request can't run up an unbounded token bill. Far
    # above anything typed into a chat box; it's a ceiling, not a budget.
    message: str = Field(min_length=1, max_length=MAX_CHAT_CHARS)


class ChatMessage(BaseModel):
    role: str
    content: str


@app.post("/videos/{job_id}/chat", response_model=ChatMessage)
async def post_chat(job_id: str, body: ChatRequest, request: Request) -> ChatMessage:
    """Ask a follow-up question about a completed analysis.

    Conversation history is held by the LangGraph checkpointer, keyed on
    job_id, so the client sends only the new message.
    """
    session = get_session()
    try:
        job = session.get(JobModel, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != JobStatus.DONE:
            raise HTTPException(status_code=409, detail=f"Analysis is {job.status}, not ready for questions")
        key = rate_limit.client_key(rate_limit.client_ip(request))
        _enforce(session, rate_limit.CHAT_LIMITS, key)
        # Recorded before the call, not after: the model calls cost money whether
        # or not the turn succeeds, and a failing turn retried in a loop is
        # exactly the pattern this limit is for.
        rate_limit.record(session, rate_limit.CHAT, key)
        session.commit()
    finally:
        session.close()

    # The agent loop is blocking (LLM + tool calls); run it off the event loop
    # so it doesn't stall other requests.
    reply = await run_in_threadpool(chat_ask, job_id, body.message)
    return ChatMessage(role="assistant", content=reply)


@app.get("/videos/{job_id}/chat", response_model=list[ChatMessage])
async def get_chat(job_id: str) -> list[ChatMessage]:
    """Past conversation turns, for restoring the UI on load."""
    turns = await run_in_threadpool(chat_history, job_id)
    return [ChatMessage(**t) for t in turns]


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe for the platform. Deliberately does not touch the DB --
    it answers 'is this process up', not 'is everything healthy', so a slow
    database can't cause the platform to kill an otherwise-fine machine."""
    return {"status": "ok"}


@app.get("/videos/{job_id}", response_model=Job)
async def get_video_status(job_id: str) -> Job:
    session = get_session()
    try:
        job = session.get(JobModel, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        # Checked here, where the client is already polling, rather than by a
        # sweeper thread: a hung job only matters to someone waiting on it.
        if is_timed_out(job.status, job.started_at, datetime.now(timezone.utc)):
            logger.warning("Job %s timed out after attempt %d", job.id, job.attempts)
            job.status = JobStatus.ERROR
            job.stage = None
            job.error = TIMED_OUT
            session.commit()
        result = Job.model_validate(job)
        result.swing_count = len(job.metrics) if job.metrics else None
        return result
    finally:
        session.close()


# --- Static frontend -------------------------------------------------------
# Mounted LAST, on purpose. A mount at "/" matches everything, so registering
# it before the API routes above would shadow them all. In production the
# Docker build drops the compiled Vite output here; in local dev the directory
# doesn't exist and the frontend runs separately on the Vite dev server, which
# is why this is conditional rather than assumed.
STATIC_DIR = Path(__file__).parents[1] / "static"

if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
else:
    logger.info("No static/ directory — API only (frontend served by Vite in dev)")
