"""Async AI service.

This module is the single place that knows how to talk to "the AI". Every
function here is ``async def`` and every function ``await``s an async operation
(an :func:`asyncio.sleep` stand-in for a real async HTTP call).

No API key is available in this environment, so instead of calling a real
provider we simulate network/AI latency with :func:`asyncio.sleep`. The shape of
the code is exactly what a real async client (e.g. ``httpx.AsyncClient``) would
have: an ``await`` on an async call that yields control back to the event loop
while it waits. Swapping the fake for a real client is a one-function change and
does not touch the endpoints -- see ``generate_chat_response`` for the commented
real-client template.
"""
from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

logger = logging.getLogger("async-ai-backend.ai_service")

# --- Latency configuration ---------------------------------------------------
# Default simulated latencies (seconds) per operation. These stand in for the
# round-trip time of a real AI API call.
_DEFAULT_LATENCY = {
    "chat": 1.0,
    "summary": 1.2,
    "quiz": 1.5,
    "flashcards": 1.0,
}

# Test seam: when set, every operation sleeps this long instead of its default.
# ``configure(latency_override=...)`` lets a test force a slow response without
# poking the request schema or environment.
_latency_override: Optional[float] = None


def configure(latency_override: Optional[float] = None) -> None:
    """Set or clear a global latency override (seconds). Used by tests."""
    global _latency_override
    _latency_override = latency_override


def _latency(key: str) -> float:
    if _latency_override is not None:
        return _latency_override
    return _DEFAULT_LATENCY[key]


# --- Domain errors -----------------------------------------------------------
class AITimeoutError(Exception):
    """Raised when an AI call exceeds its timeout (kept for clarity; the
    endpoints rely on ``asyncio.TimeoutError`` from ``asyncio.wait_for``)."""


class AIServiceError(Exception):
    """Raised when the AI service returns a temporary/transient failure."""


# --- Async operations --------------------------------------------------------
async def generate_chat_response(prompt: str) -> str:
    """Return a simulated async AI reply to *prompt*.

    A real implementation would look like::

        async with httpx.AsyncClient(timeout=...) as client:
            resp = await client.post(
                "https://api.example-ai.com/v1/chat",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={"prompt": prompt},
            )
            resp.raise_for_status()
            return resp.json()["reply"]

    The ``await`` is what matters: while the HTTP request is in flight the event
    loop is free to run other requests, instead of blocking one worker thread.
    """
    await asyncio.sleep(_latency("chat"))
    snippet = prompt if len(prompt) <= 60 else prompt[:57] + "..."
    return (
        f"AI reply to '{snippet}': This is a simulated async response. "
        "In production this would come from an async HTTP client (httpx.AsyncClient)."
    )


async def generate_summary(text: str, max_sentences: int = 2) -> str:
    """Return a naive extractive summary of *text*."""
    await asyncio.sleep(_latency("summary"))
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    picked = sentences[:max_sentences]
    body = ". ".join(picked)
    return "Summary: " + body + ("." if body and not body.endswith(".") else "")


async def generate_quiz(text: str, num_questions: int = 3) -> List[dict]:
    """Return *num_questions* comprehension questions derived from *text*."""
    await asyncio.sleep(_latency("quiz"))
    # Pick distinctive words from the text to build "which word appears" items.
    long_words = [w for w in text.split() if len(w) > 4][:num_questions]
    questions: List[dict] = []
    for i, word in enumerate(long_words, start=1):
        questions.append(
            {
                "question": f"Q{i}: Which of these words appears in the source text?",
                "options": [word, "banana", "compiler", "ocean"],
                "answer": word,
            }
        )
    while len(questions) < num_questions:
        questions.append(
            {
                "question": f"Q{len(questions) + 1}: The source text discusses a topic. (True/False)",
                "options": ["True", "False"],
                "answer": "True",
            }
        )
    return questions[:num_questions]


async def generate_flashcards(text: str, num_cards: int = 5) -> List[dict]:
    """Return *num_cards* flashcards derived from *text*."""
    await asyncio.sleep(_latency("flashcards"))
    sentences = [s.strip() for s in text.split(". ") if s.strip()][:num_cards]
    cards: List[dict] = []
    for i, sentence in enumerate(sentences, start=1):
        first_word = sentence.split()[0] if sentence.split() else "Topic"
        cards.append(
            {
                "front": f"Card {i}: What does the text say about '{first_word}'?",
                "back": sentence,
            }
        )
    while len(cards) < num_cards:
        cards.append(
            {
                "front": f"Card {len(cards) + 1}: Key idea from the text?",
                "back": "Review the source text for the main point.",
            }
        )
    return cards[:num_cards]
