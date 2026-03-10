from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Any
from uuid import uuid4

from langchain_community.retrievers import BM25Retriever


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class FileRecord:
    file_id: str
    filename: str
    chunks: int
    bm25_retriever: BM25Retriever
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class QuestionRecord:
    question_id: str
    file_id: str
    question: str
    status: str
    answer: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


class InMemoryStore:
    def __init__(self) -> None:
        self._files: dict[str, FileRecord] = {}
        self._questions: dict[str, QuestionRecord] = {}
        self._lock = RLock()

    def add_file(
        self,
        file_id: str,
        filename: str,
        chunks: int,
        bm25_retriever: BM25Retriever,
    ) -> FileRecord:
        record = FileRecord(
            file_id=file_id,
            filename=filename,
            chunks=chunks,
            bm25_retriever=bm25_retriever,
        )
        with self._lock:
            self._files[file_id] = record
        return record

    def get_file(self, file_id: str) -> FileRecord | None:
        with self._lock:
            return self._files.get(file_id)

    def file_exists(self, file_id: str) -> bool:
        with self._lock:
            return file_id in self._files

    def create_question(self, file_id: str, question: str) -> QuestionRecord:
        question_id = uuid4().hex
        record = QuestionRecord(
            question_id=question_id,
            file_id=file_id,
            question=question,
            status="processing",
        )
        with self._lock:
            self._questions[question_id] = record
        return record

    def get_question(self, question_id: str) -> QuestionRecord | None:
        with self._lock:
            return self._questions.get(question_id)

    def set_question_done(
        self,
        question_id: str,
        answer: str,
        citations: list[dict[str, Any]],
    ) -> None:
        with self._lock:
            record = self._questions[question_id]
            record.status = "done"
            record.answer = answer
            record.citations = citations
            record.error = None
            record.updated_at = utc_now_iso()

    def set_question_error(self, question_id: str, error: str) -> None:
        with self._lock:
            record = self._questions[question_id]
            record.status = "error"
            record.error = error
            record.updated_at = utc_now_iso()

