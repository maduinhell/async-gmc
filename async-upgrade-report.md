# Async Upgrade Report — Async AI Backend

**Project:** `async-ai-backend` (FastAPI)
**Date:** 2026-12-04
**Goal:** Upgrade a blocking AI endpoint so slow/external AI calls are handled asynchronously, with timeouts, friendly error handling, and concurrent multi-output generation.

No real AI API key is available in this environment, so the AI service is a
**fake async client** built on `asyncio.sleep`. The code has exactly the same
shape as a real `httpx.AsyncClient` integration — swapping the fake for a real
client is a one-function change and never touches the endpoints.

---

## 1. The upgraded endpoint: `POST /chat`

The original endpoint (`POST /chat-sync`) is a plain `def` that calls a blocking
AI SDK and `time.sleep`s, so a worker thread is occupied for the whole call. The
upgraded version is `async def` **because it actually `await`s an async
operation** (`ai_service.generate_chat_response`, which itself `await`s an async
call). An `async def` endpoint that never awaits would *hurt* throughput by
blocking the event loop, so the `async` keyword is used only where there is a
real `await` inside.

```python
# app/main.py
CHAT_TIMEOUT = 3.0  # seconds the endpoint will wait for the AI

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    # Test seam: ask the service to be deliberately slow to exercise the
    # timeout path deterministically. Cleared in `finally`.
    if req.force_slow:
        ai_service.configure(latency_override=10.0)

    start = time.perf_counter()
    try:
        # The key line: await + asyncio.wait_for = timeout-protected async call.
        # If the coroutine does not finish in CHAT_TIMEOUT seconds, wait_for
        # cancels it and raises asyncio.TimeoutError.
        reply = await asyncio.wait_for(
            ai_service.generate_chat_response(req.prompt),
            timeout=CHAT_TIMEOUT,
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return ChatResponse(reply=reply, elapsed_ms=elapsed_ms)
    except asyncio.TimeoutError:
        # 504: AI was too slow -- tell the client to retry, do not hang.
        logger.warning("/chat timed out after %.1fs (prompt=%r)", CHAT_TIMEOUT, req.prompt)
        raise HTTPException(
            status_code=504,
            detail="The AI service took too long to respond. Please retry in a moment.",
        )
    except ai_service.AIServiceError as exc:
        # 503: transient AI-provider failure.
        raise HTTPException(
            status_code=503,
            detail=f"The AI service is temporarily unavailable: {exc}.",
        )
    except HTTPException:
        raise  # let FastAPI's own exceptions through untouched
    except Exception:  # noqa: BLE001 - last-resort guard
        # 500: anything unexpected. Log the traceback, return a generic message
        # so internals never leak to the client.
        logger.exception("/chat unexpected error")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while contacting the AI service.",
        )
    finally:
        if req.force_slow:
            ai_service.configure(latency_override=None)
```

The async AI service it awaits:

```python
# app/ai_service.py
async def generate_chat_response(prompt: str) -> str:
    # A real client would do: async with httpx.AsyncClient(...) as c:
    #                          resp = await c.post(url, json={"prompt": prompt})
    #                          return resp.json()["reply"]
    await asyncio.sleep(_latency("chat"))   # simulates network/AI latency
    snippet = prompt if len(prompt) <= 60 else prompt[:57] + "..."
    return f"AI reply to '{snippet}': simulated async response ..."
```

### Confirmation that the endpoint returns a result, not a coroutine

A common async bug is forgetting `await` and returning the coroutine object
itself. The endpoint `await`s the service, and the test
`test_chat_returns_a_string_not_a_coroutine_object` asserts the response body is
a plain `str` whose text does not start with `<coroutine`. The live check
confirms it:

```text
POST /chat {"prompt":"Explain async/await simply."}
-> 200  {"reply": "AI reply to 'Explain async/await simply.': ...", "elapsed_ms": 1001}
```

---

## 2. The async flow

```
Client  ──POST /chat──▶  FastAPI event loop
                              │
                              │  async def chat(req):
                              │     ┌──────────────────────────────────────┐
                              │     │ await asyncio.wait_for(              │
                              │     │     ai_service.generate_chat_response│  ◀── async coroutine
                              │     │     , timeout=3.0)                   │
                              │     └──────────────────────────────────────┘
                              │            │
                              │   event loop yields control while the
                              │   (simulated) I/O is in flight ── can serve
                              │   OTHER requests in parallel
                              │            │
                              │     ┌──────┴──────┐
                              │     │ finished?   │── no after 3.0s ─▶ asyncio.TimeoutError
                              │     └──────┬──────┘                            │
                              │            │ yes                              │  -> 504 friendly
                              │            ▼                                   │     message
                              │     return ChatResponse(reply, elapsed_ms)     │
                              │            │                                   │
Client  ◀──200 JSON──────────┤────────────┘                                   │
                              └───────────────────────────────────────────────┘
```

**Why this is safe and concurrent:** every `await` is a point where the event
loop can switch to another pending request. While request A is waiting on its
AI call, the loop serves requests B, C, D — all on one thread. The
`asyncio.wait_for` wrapper guarantees request A can never occupy the loop
forever: after `CHAT_TIMEOUT` seconds the inner coroutine is **cancelled** and a
`TimeoutError` is raised, which the `except` turns into a clean `504`.

---

## 3. One timeout test

```python
# tests/test_async.py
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
    assert "coroutine" not in detail
    # The override is cleared in `finally`, so a follow-up normal call works:
    followup = client.post("/chat", json={"prompt": "after timeout"})
    assert followup.status_code == 200
```

A companion test pins the timeout to the configured value rather than the full
slow duration:

```python
def test_chat_timeout_value_matches_config():
    start = time.perf_counter()
    resp = client.post("/chat", json={"prompt": "slow", "force_slow": True})
    elapsed = time.perf_counter() - start
    assert resp.status_code == 504
    # Should bail around CHAT_TIMEOUT (3.0s), far below the 10s override.
    assert elapsed < CHAT_TIMEOUT + 1.5
```

**Actual run output (real, captured from this environment):**

```text
POST /chat {"prompt":"slow","force_slow":true}
-> 504  {"detail": "The AI service took too long to respond. Please retry in a moment."}
wall-clock: 3.01s   (CHAT_TIMEOUT = 3.0s)

pytest -q
............                                                             [100%]
12 passed in 24.83s
```

The endpoint gave up at **3.01 s** (the configured 3 s timeout plus rounding),
returned a friendly `504` with a plain-English message (no stack trace, no
coroutine object), and — because the override is cleared in `finally` — the very
next normal request succeeds with `200`.

---

## 4. Sequential vs. concurrent — `asyncio.gather`

A new endpoint `POST /study-pack` generates **three independent outputs**
(summary, quiz, flashcards). Because none of them depends on another, they are
run **concurrently** with `asyncio.gather` and the whole bundle is wrapped in
`asyncio.wait_for` so a slow task cannot hang the endpoint:

```python
# app/main.py
@app.post("/study-pack", response_model=StudyPack)
async def study_pack(req: StudyPackRequest) -> StudyPack:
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
        raise HTTPException(504, "Study-pack generation timed out ...")
    ...
    return StudyPack(summary, quiz, flashcards, elapsed_ms, mode="concurrent")
```

### The difference between the two versions

| | **Sequential** (`/study-pack-sequential`) | **Concurrent** (`/study-pack`) |
| --- | --- | --- |
| How the three calls are made | awaited **one after another** | handed to `asyncio.gather` **at once** |
| Total wall-clock time | ≈ sum of the three latencies = `summary + quiz + flashcards` | ≈ **max** of the three latencies |
| Event-loop utilisation | one coroutine running at a time, then the next | three coroutines in flight together; the loop switches between them on each `await` |
| When it is the right choice | when call *B* needs the result of call *A* | when the calls are **independent** (this case) |

**Measured on this machine (same input text, real run):**

```text
POST /study-pack-sequential  -> 200  mode=sequential   elapsed_ms = 3704   (≈ 1.2 + 1.5 + 1.0)
POST /study-pack             -> 200  mode=concurrent   elapsed_ms = 1501   (≈ max(1.2, 1.5, 1.0))
concurrent saved 2203 ms — 59% faster than sequential, with identical outputs.
```

Both versions return exactly the same `summary`, 3 quiz questions and 5
flashcards; only the elapsed time and the `mode` field differ. The concurrent
version finished in roughly the **slowest** single call (1.5 s) instead of the
**sum** (3.7 s).

---

## 5. When async helps (and when it does not)

**Async helps when the work is I/O-bound and you are waiting, not computing.**
For an AI backend the dominant cost is network round-trips to the model
provider, database reads, or calls to other microservices. While one request is
`await`ing such a call, the single-threaded event loop can service hundreds of
other requests for free. The numbers above prove it: three independent AI calls
took 1.5 s concurrently vs. 3.7 s sequentially, and a slow AI call can no longer
hold a worker hostage because `asyncio.wait_for` cancels it after the timeout.

**Async does not help (and can hurt) when:**

- **The work is CPU-bound** (image processing, large JSON parsing, hashing big
  files). `async`/`await` does not create extra threads, so a heavy computation
  inside an `async def` **blocks the whole event loop** and starves every other
  request. Push that work to a thread/process pool (`run_in_executor`,
  `ProcessPoolExecutor`) instead.
- **The endpoint never `await`s anything.** An `async def` endpoint that does
  only synchronous work blocks the event loop and is *worse* than a plain `def`
  endpoint (which FastAPI would run in a threadpool). This is why `/chat-sync` is
  a normal `def` and only `/chat` (which really `await`s) is `async def`.
- **The "concurrent" calls are actually dependent.** If call B needs call A's
  output, `asyncio.gather` buys you nothing — you must `await` A, then `await` B
  sequentially. `gather` only helps when the tasks are independent, as the three
  study-pack generators are here.

In short: reach for `async`/`await` for **I/O-bound, high-concurrency,
wait-heavy** work (exactly an AI gateway), use `asyncio.gather` for
**independent** waits, and always cap every external `await` with
`asyncio.wait_for` so a slow or dead service can never take your endpoint down
with it.

---

## 6. Optional: background-task demonstration

`POST /study-pack-background` accepts the request, returns a `job_id`
immediately, and runs the same `asyncio.gather` generation **after** the
response is sent via FastAPI `BackgroundTasks`. The client polls
`GET /status/{job_id}` until `status` is `done` (with the full `StudyPack`) or
`failed` (with an error string). This is the fire-and-forget pattern for work
that takes longer than a client wants to wait on a single HTTP connection.

```text
POST /study-pack-background -> 200 {"job_id":"job_118c3d7f42b2","status":"pending","poll":"/status/job_..."}
GET  /status/job_118c3d7f42b2 -> {"status":"done","result":{...summary, quiz, flashcards...}}
```

---

## 7. Test summary

`pytest -q` → **12 passed**. The suite covers:

- `test_chat_returns_a_string_not_a_coroutine_object` — endpoint returns a final
  result, not a coroutine.
- `test_chat_async_endpoint_is_actually_async` — wall-clock confirms a real await.
- `test_chat_timeout_returns_504_with_friendly_message` — the timeout test.
- `test_chat_timeout_value_matches_config` — gives up near `CHAT_TIMEOUT`.
- `test_chat_rejects_empty_prompt` — input validation.
- `test_chat_sync_is_blocking` — the 'before' endpoint for comparison.
- `test_study_pack_returns_all_three_outputs` — gather produces summary + quiz + cards.
- `test_concurrent_is_faster_than_sequential` — `gather` beats sequential.
- `test_concurrent_and_sequential_produce_same_shape` — same outputs, different mode.
- `test_background_job_completes` / `test_status_unknown_job_returns_404` — background demo.
- `test_ai_service_chat_is_a_real_string_when_awaited` — service-level await check.
