"""Pydantic request/response models for the async AI backend."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request body for POST /chat and POST /chat-sync.

    ``force_slow`` is a small debug/test seam: when True the AI service is told
    to sleep long enough to always trip the endpoint timeout. In production it
    would be removed or gated behind an admin flag.
    """

    prompt: str = Field(..., min_length=1, description="The user's message to the AI.")
    force_slow: bool = Field(
        default=False,
        description="Test seam: forces the AI call to exceed the timeout.",
    )


class ChatResponse(BaseModel):
    """Successful response from POST /chat."""

    reply: str
    elapsed_ms: int


class ChatSyncResponse(BaseModel):
    """Response from the kept-for-comparison blocking endpoint POST /chat-sync."""

    reply: str
    elapsed_ms: int
    note: str


class StudyPackRequest(BaseModel):
    """Request body for the study-pack endpoints."""

    text: str = Field(..., min_length=1, description="The source text to study.")


class QuizQuestion(BaseModel):
    question: str
    options: List[str]
    answer: str


class Flashcard(BaseModel):
    front: str
    back: str


class StudyPack(BaseModel):
    """A generated study pack: summary + quiz + flashcards."""

    summary: str
    quiz: List[QuizQuestion]
    flashcards: List[Flashcard]
    elapsed_ms: int
    mode: str = Field(..., description='"concurrent" or "sequential"')


class BackgroundJobAccepted(BaseModel):
    job_id: str
    status: str
    poll: str


class JobStatus(BaseModel):
    job_id: str
    status: str
    result: Optional[StudyPack] = None
    error: Optional[str] = None


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
