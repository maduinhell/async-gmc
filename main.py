"""FastAPI application exposing the async AI endpoints.

Endpoints
---------
- ``GET  /``                      -- service info + endpoint list
- ``POST /chat-sync``             -- BEFORE: blocking, synchronous version (for comparison)
- ``POST /chat``                  -- AFTER : async, timeout-protected, error-handled version
- ``POST /study-pack-sequential`` -- summary + quiz + flashcards, awaited one-by-one
- ``POST /study-pack``            -- the SAME three outputs, run CONCURRENTLY with asyncio.gather
- ``POST /study-pack-background`` -- kicks the pack off in a BackgroundTask; poll /status/{job_id}
- ``GET  /status/{job_id}``       -- poll the background job above
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Dict

from fastapi import BackgroundTasks, FastAPI, HTTPException

from app import ai_service
from app.models import (
    BackgroundJobAccepted,
    ChatRequest,
    ChatResponse,
    ChatSyncResponse,
    ErrorResponse,
    JobStatus,
    StudyPack,
    StudyPackRequest,
)

# Configure logging so errors actually surface somewhere useful.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("async-ai-backend.main")

app = FastAPI(
    title="Async AI Backend",
    version="1.0.0",
    description="A learning project showing async/await, timeouts and concurrency.",
)

# --- Tunables ----------------------------------------------------------------
CHAT_TIMEOUT = 3.0          # seconds the /chat endpoint will wait for the AI
STUDY_PACK_TIMEOUT = 6.0    # seconds the /study-pack endpoint will wait overall
SYNC_BLOCK_TIME = 1.0       # seconds the blocking /chat-sync simulates

# In-memory store for the background-task demo. (Fine for a demo; a real app
# would use Redis or a database so results survive restarts.)
_bg_jobs: Dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Info / health
# ---------------------------------------------------------------------------
@app.get("/")
def root() -> dict:
    return {
        "name": "Async AI Backend",
        "version": "1.0.0",
        "endpoints": [
            "/chat-sync (blocking 'before')",
            "/chat (async, timeout-protected)",
            "/study-pack-sequential (three outputs, awaited one-by-one)",
            "/study-pack (three outputs, concurrent via asyncio.gather)",
            "/study-pack-background (background task demo) + /status/{job_id}",
        ],
    }


# ---------------------------------------------------------------------------
# 1-6. The upgraded /chat endpoint (and its blocking 'before' twin)
# ---------------------------------------------------------------------------
@app.post("/chat-sync", response_model=ChatSyncResponse)
def chat_sync(req: ChatRequest) -> ChatSyncResponse:
    """BEFORE -- a plain synchronous endpoint.

    It is a normal ``def`` (not ``async def``) so FastAPI runs it in a thread
    pool: the worker thread is fully blocked for ``SYNC_BLOCK_TIME`` seconds and
    cannot do anything else. This is the version we are upgrading *from*.
    """
    start = time.perf_counter()
    time.sleep(SYNC_BLOCK_TIME)  # stand-in for a blocking AI SDK call
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    snippet = req.prompt if len(req.prompt) <= 60 else req.prompt[:57] + "..."
    return ChatSyncResponse(
        reply=f"[sync] AI reply to '{snippet}': simulated blocking response.",
        elapsed_ms=elapsed_ms,
        note="Blocking: a worker thread was occupied for the whole duration.",
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """AFTER -- the async, hardened version.

    Why ``async def`` here (and not on ``/chat-sync``)? Because this endpoint
    actually ``await``s an async operation (:func:`ai_service.generate_chat_response`),
    which itself ``await``s ``asyncio.sleep`` (or a real ``httpx`` call). An
    ``async def`` endpoint that never awaits would *harm* throughput (it would
    block the event loop), so we only mark it ``async`` when there is a real
    await inside -- which there is.

    Reliability features:

    * **Timeout** via ``asyncio.wait_for``: the AI call can never make the
      endpoint hang forever.
    * **Friendly errors**: 504 on timeout, 503 on a transient AI-service
      failure, 500 on anything unexpected (logged with a traceback).
    """
    # The test seam: ask the service to be deliberately slow so we can exercise
    # the timeout path deterministically. Cleared in ``finally``.
    if req.force_slow:
        ai_service.configure(latency_override=10.0)

    start = time.perf_counter()
    try:
        # The single most important line in this file:
        #   await asyncio.wait_for(<async call>, timeout=...)
        # If the coroutine does not finish in CHAT_TIMEOUT seconds, wait_for
        # cancels it and raises asyncio.TimeoutError.
        reply = await asyncio.wait_for(
            ai_service.generate_chat_response(req.prompt),
            timeout=CHAT_TIMEOUT,
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return ChatResponse(reply=reply, elapsed_ms=elapsed_ms)
    except asyncio.TimeoutError:
        # The AI call was too slow -- tell the client to retry, don't hang.
        logger.warning("/chat timed out after %.1fs (prompt=%r)", CHAT_TIMEOUT, req.prompt)
        raise HTTPException(
            status_code=504,
            detail="The AI service took too long to respond. Please retry in a moment.",
        )
    except ai_service.AIServiceError as exc:
        # A transient failure from the (simulated) AI provider.
        logger.warning("/chat AI service error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=f"The AI service is temporarily unavailable: {exc}.",
        )
    except HTTPException:
        # Re-raise FastAPI's own exceptions untouched.
        raise
    except Exception as exc:  # noqa: BLE001 - last-resort guard
        # Something we did not anticipate. Log the traceback, return a generic
        # message so we never leak internals to the client.
        logger.exception("/chat unexpected error")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while contacting the AI service.",
        )
    finally:
        if req.force_slow:
            ai_service.configure(latency_override=None)


# ---------------------------------------------------------------------------
# 7-9. The concurrent /study-pack endpoint (and its sequential twin)
# ---------------------------------------------------------------------------
@app.post("/study-pack-sequential", response_model=StudyPack)
async def study_pack_sequential(req: StudyPackRequest) -> StudyPack:
    """Generate summary, quiz and flashcards ONE AFTER ANOTHER.

    Each ``await`` finishes before the next starts, so the total wall-clock
    time is roughly ``summary_latency + quiz_latency + flashcards_latency``.
    Kept here purely so the report can compare it against the concurrent
    version.
    """
    start = time.perf_counter()
    summary = await ai_service.generate_summary(req.text)
    quiz = await ai_service.generate_quiz(req.text)
    flashcards = await ai_service.generate_flashcards(req.text)
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    return StudyPack(
        summary=summary,
        quiz=quiz,
        flashcards=flashcards,
        elapsed_ms=elapsed_ms,
        mode="sequential",
    )


@app.post("/study-pack", response_model=StudyPack)
async def study_pack(req: StudyPackRequest) -> StudyPack:
    """Generate summary, quiz AND flashcards CONCURRENTLY.

    The three calls are independent (none needs the output of another), so we
    hand them all to :func:`asyncio.gather`. The event loop runs them at the
    same time: while one is ``await``ing its (simulated) network call, the
    others are making progress too. The total wall-clock time is roughly the
    *max* of the three latencies, not their sum.

    The whole ``gather`` is wrapped in ``asyncio.wait_for`` so a single slow
    task cannot make the endpoint hang forever.
    """
    start = time.perf_counter()
    try:
        summary, quiz, flashcards = await asyncio.wait_for(
            asyncio.gather(
                ai_service.generate_summary(req.text),
                ai_service.generate_quiz(req.text),
                ai_service.generate_flashcards(req.text),
            ),
            timeout=STUDY_PACK_TIMEOUT,
        )
    except asyncio.TimeoutError:
        logger.warning("/study-pack timed out after %.1fs", STUDY_PACK_TIMEOUT)
        raise HTTPException(
            status_code=504,
            detail="Study-pack generation timed out. Please try a shorter text or retry.",
        )
    except ai_service.AIServiceError as exc:
        logger.warning("/study-pack AI service error: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=f"The AI service is temporarily unavailable: {exc}.",
        )
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        logger.exception("/study-pack unexpected error")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while generating the study pack.",
        )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    return StudyPack(
        summary=summary,
        quiz=quiz,
        flashcards=flashcards,
        elapsed_ms=elapsed_ms,
        mode="concurrent",
    )


# ---------------------------------------------------------------------------
# 10. Optional: a BackgroundTasks demonstration
# ---------------------------------------------------------------------------
async def _run_study_pack_job(job_id: str, text: str) -> None:
    """Runs *after* the /study-pack-background response has been sent.

    FastAPI ``BackgroundTasks`` will ``await`` this coroutine on the event loop
    once the HTTP response is on its way to the client -- so the client does not
    have to wait for the (slow) generation to finish before getting an answer.
    """
    _bg_jobs[job_id] = {"status": "running", "result": None, "error": None}
    try:
        summary, quiz, flashcards = await asyncio.gather(
            ai_service.generate_summary(text),
            ai_service.generate_quiz(text),
            ai_service.generate_flashcards(text),
        )
        pack = StudyPack(
            summary=summary,
            quiz=quiz,
            flashcards=flashcards,
            elapsed_ms=0,
            mode="concurrent (background)",
        )
        _bg_jobs[job_id] = {"status": "done", "result": pack, "error": None}
    except Exception as exc:  # noqa: BLE001
        logger.exception("background study-pack job %s failed", job_id)
        _bg_jobs[job_id] = {"status": "failed", "result": None, "error": str(exc)}


@app.post("/study-pack-background", response_model=BackgroundJobAccepted)
async def study_pack_background(
    req: StudyPackRequest, background_tasks: BackgroundTasks
) -> BackgroundJobAccepted:
    """Accept a study-pack request and process it in the background.

    Returns immediately with a ``job_id``; the client polls
    ``GET /status/{job_id}`` until ``status`` is ``done`` or ``failed``.
    """
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    _bg_jobs[job_id] = {"status": "pending", "result": None, "error": None}
    # An async function as a background task is awaited by Starlette after the
    # response is sent -- this is the "fire-and-forget" pattern.
    background_tasks.add_task(_run_study_pack_job, job_id, req.text)
    return BackgroundJobAccepted(
        job_id=job_id,
        status="pending",
        poll=f"/status/{job_id}",
    )


@app.get("/status/{job_id}", response_model=JobStatus)
def get_status(job_id: str) -> JobStatus:
    job = _bg_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job id: {job_id}")
    return JobStatus(
        job_id=job_id,
        status=job["status"],
        result=job["result"],
        error=job["error"],
    )


# Expose the error model for OpenAPI / type hints.
_ = ErrorResponse
