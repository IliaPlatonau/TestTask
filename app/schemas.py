from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class FileUploadResponse(BaseModel):
    file_id: str
    filename: str
    status: Literal["indexed"] = "indexed"
    chunks: int


class QuestionCreateRequest(BaseModel):
    file_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=3, max_length=2000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        question = value.strip()
        if len(question) < 3:
            raise ValueError("Question is too short.")
        return question


class QuestionAcceptedResponse(BaseModel):
    question_id: str
    status: Literal["processing"] = "processing"


class Citation(BaseModel):
    chunk_id: int
    source: str
    quote: str


class QuestionProcessingResponse(BaseModel):
    question_id: str
    status: Literal["processing"] = "processing"


class QuestionDoneResponse(BaseModel):
    question_id: str
    status: Literal["done"] = "done"
    answer: str
    citations: list[Citation]


class QuestionErrorResponse(BaseModel):
    question_id: str
    status: Literal["error"] = "error"
    error: str


QuestionStatusResponse = (
    QuestionProcessingResponse | QuestionDoneResponse | QuestionErrorResponse
)

