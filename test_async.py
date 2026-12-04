"""Tests for the async AI backend.

Run with::

    pytest -q

These tests use FastAPI's ``TestClient`` (a synchronous wrapper around
``httpx``) so we can ``assert`` on the responses directly. The TestClient runs
the app's async endpoints on a real event loop, so ``await``/``asyncio.gather``
behave exactly as they would in production.
"""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app import ai_service
from app.main import app, CHAT_TIMEOUT, SYNC_BLOCK_TIME

client = TestClient(app)

SAMPLE_TEXT = (
    "Photosynthesis converts light energy into chemical energy stored in glucose. "
    "Plants draw water from the soil and carbon dioxide from the air. "
    "Sunlight absorbed by chlorophyll powers the reaction. "
    "Oxygen is released into the atmosphere as a byproduct. "
    "The glucose produced fuels plant growth and respiration."
)


# ---------------------------------------------------------------------------
# /chat
# ---------------------------------------------------------------------------
def test_chat_returns_a_string_not_a_coroutine_object():
    """The endpoint must return the final result, not an un-awaited coroutine."""
    resp = client.post("/chat", json={"prompt": "Explain async/await simply."})
    assert resp.status_code == 200
    data = resp.json()
    assert "reply" in data
    assert isinstance(data["reply"], str)
    # A classic async bug is returning the coroutine object itself. Its repr
    # would start with "<coroutine" -- make sure that never happens.
    assert not data["reply"].startswith("<coroutine")
    assert "elapsed_ms" in data and data["elapsed_ms"] >= 0


def test_chat_async_endpoint_is_actually_async():
    """An async endpoint should free the event loop while it waits.

    We assert the *wall-clock* behaviour we care about: the reply arrives and
    the recorded elapsed time is consistent with the simulated async latency
    (around 1s), not a near-zero value that would imply a synchronous return.
    """
    start = time.perf_counter()
    resp = client.post("/chat", json={"prompt": "hello"})
    wall = time.perf_counter() - start
    assert resp.status_code == 200
    # The simulated AI call sleeps ~1s, so wall time should be at least that.
    assert wall >= 0.9


def test_chat_timeout_returns_504_with_friendly_message():
    """When the AI call is slow, the endpoint must time out and return 504."""
    resp = client.post(
        "/chat",
        json={"prompt": "this should time out", "force_slow": True},
    )
    assert resp.status_code == 504
    detail = resp.json()["detail"].lower()
    # Friendly, human-readable -- no stack trace, no coroutine repr.
    assert "too long" in detail or "timed out" in detail or "retry" in detail
    # And it must NOT be the raw asyncio error string.
    assert "coroutine" not in detail
    # The override is cleared in `finally`, so a follow-up normal call works:
    followup = client.post("/chat", json={"prompt": "after timeout"})
    assert followup.status_code == 200


def test_chat_timeout_value_matches_config():
    """The endpoint should give up in roughly CHAT_TIMEOUT seconds, not 10s."""
    start = time.perf_counter()
    resp = client.post("/chat", json={"prompt": "slow", "force_slow": True})
    elapsed = time.perf_counter() - start
    assert resp.status_code == 504
    # Should bail around CHAT_TIMEOUT, definitely far below the 10s override.
    assert elapsed < CHAT_TIMEOUT + 1.5


def test_chat_rejects_empty_prompt():
    resp = client.post("/chat", json={"prompt": ""})
    assert resp.status_code == 422  # pydantic validation error


# ---------------------------------------------------------------------------
# /chat-sync (the 'before') -- kept only for the comparison
# ---------------------------------------------------------------------------
def test_chat_sync_is_blocking():
    resp = client.post("/chat-sync", json={"prompt": "hi"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["elapsed_ms"] >= int(SYNC_BLOCK_TIME * 1000) - 50
    assert "blocking" in data["note"].lower()


# ---------------------------------------------------------------------------
# /study-pack vs /study-pack-sequential
# ---------------------------------------------------------------------------
def test_study_pack_returns_all_three_outputs():
    resp = client.post("/study-pack", json={"text": SAMPLE_TEXT})
    assert resp.status_code == 200
    pack = resp.json()
    assert pack["mode"] == "concurrent"
    assert pack["summary"].startswith("Summary:")
    assert len(pack["quiz"]) == 3
    for q in pack["quiz"]:
        assert {"question", "options", "answer"} <= set(q)
    assert len(pack["flashcards"]) >= 1
    for c in pack["flashcards"]:
        assert {"front", "back"} <= set(c)


def test_concurrent_is_faster_than_sequential():
    """asyncio.gather should beat awaiting the three calls one-by-one."""
    r_concurrent = client.post("/study-pack", json={"text": SAMPLE_TEXT})
    r_sequential = client.post("/study-pack-sequential", json={"text": SAMPLE_TEXT})
    assert r_concurrent.status_code == 200
    assert r_sequential.status_code == 200

    c_ms = r_concurrent.json()["elapsed_ms"]
    s_ms = r_sequential.json()["elapsed_ms"]
    # Concurrent ~= max(1.2, 1.5, 1.0) = ~1.5s ; sequential ~= 1.2+1.5+1.0 = ~3.7s.
    assert c_ms < s_ms
    # Sanity bounds: concurrent should be well under the sequential time.
    assert c_ms < 2500
    assert s_ms > 3000


def test_concurrent_and_sequential_produce_same_shape():
    """Both modes return the same fields -- only the timing/mode differ."""
    for ep in ("/study-pack", "/study-pack-sequential"):
        resp = client.post("/study-pack", json={"text": SAMPLE_TEXT}) if ep == "/study-pack" \
            else client.post("/study-pack-sequential", json={"text": SAMPLE_TEXT})
        pack = resp.json()
        assert {"summary", "quiz", "flashcards", "elapsed_ms", "mode"} <= set(pack)


# ---------------------------------------------------------------------------
# Background-task demo
# ---------------------------------------------------------------------------
def test_background_job_completes():
    """A background job should end up 'done' with a full study pack."""
    resp = client.post("/study-pack-background", json={"text": SAMPLE_TEXT})
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]
    assert resp.json()["status"] == "pending"

    # TestClient runs background tasks before returning the response, so the
    # job is very likely already finished. Poll a few times just in case.
    status = None
    for _ in range(20):
        status = client.get(f"/status/{job_id}").json()
        if status["status"] in ("done", "failed"):
            break
        time.sleep(0.3)

    assert status is not None
    assert status["status"] == "done", status
    assert status["result"] is not None
    assert len(status["result"]["quiz"]) == 3


def test_status_unknown_job_returns_404():
    resp = client.get("/status/does-not-exist")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Direct service-level check
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ai_service_chat_is_a_real_string_when_awaited():
    """Calling the service without await would return a coroutine; awaiting it
    must yield a plain string -- this is the bug the endpoint guards against."""
    coro = ai_service.generate_chat_response("hi")
    import inspect

    assert inspect.iscoroutine(coro)  # before await: a coroutine object
    result = await coro
    assert isinstance(result, str)
    assert "AI reply" in result
