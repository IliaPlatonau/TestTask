from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse

from app.config import get_settings
from app.rag import NOT_FOUND_ANSWER, RAGService
from app.schemas import (
    FileUploadResponse,
    QuestionAcceptedResponse,
    QuestionCreateRequest,
    QuestionDoneResponse,
    QuestionErrorResponse,
    QuestionProcessingResponse,
    QuestionStatusResponse,
)
from app.storage import InMemoryStore


@dataclass
class QuestionTask:
    question_id: str
    file_id: str
    question: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    store = InMemoryStore()
    rag = RAGService(settings)
    queue: asyncio.Queue[QuestionTask] = asyncio.Queue()

    app.state.settings = settings
    app.state.store = store
    app.state.rag = rag
    app.state.queue = queue

    async def worker() -> None:
        while True:
            task = await queue.get()
            try:
                file_record = store.get_file(task.file_id)
                if file_record is None:
                    store.set_question_error(
                        question_id=task.question_id,
                        error="File was not found for this question.",
                    )
                    continue

                answer, citations = await asyncio.to_thread(
                    rag.answer_question,
                    task.file_id,
                    task.question,
                    file_record.bm25_retriever,
                )
                store.set_question_done(
                    question_id=task.question_id,
                    answer=answer,
                    citations=citations,
                )
            except Exception as exc:
                store.set_question_error(task.question_id, f"Processing failed: {exc}")
            finally:
                queue.task_done()

    worker_task = asyncio.create_task(worker())

    try:
        yield
    finally:
        worker_task.cancel()
        with suppress(asyncio.CancelledError):
            await worker_task


app = FastAPI(
    title="RAG QA Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/ui")


@app.get("/ui", response_class=HTMLResponse)
async def ui_page() -> HTMLResponse:
    html_path = Path(__file__).with_name("ui.html")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/files", response_model=FileUploadResponse, status_code=201)
async def upload_file(file: UploadFile = File(...)) -> FileUploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    if not file.filename.lower().endswith(".docx"):
        raise HTTPException(status_code=400, detail="Only .docx files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    file_id = uuid4().hex
    try:
        chunks = await asyncio.to_thread(
            app.state.rag.index_document,
            file_id,
            file.filename,
            content,
        )
        bm25 = await asyncio.to_thread(app.state.rag.build_bm25_retriever, chunks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

    app.state.store.add_file(
        file_id=file_id,
        filename=file.filename,
        chunks=len(chunks),
        bm25_retriever=bm25,
    )

    return FileUploadResponse(
        file_id=file_id,
        filename=file.filename,
        status="indexed",
        chunks=len(chunks),
    )


@app.post("/questions", response_model=QuestionAcceptedResponse, status_code=202)
async def create_question(payload: QuestionCreateRequest) -> QuestionAcceptedResponse:
    if not app.state.store.file_exists(payload.file_id):
        raise HTTPException(status_code=404, detail="File ID not found.")

    record = app.state.store.create_question(
        file_id=payload.file_id,
        question=payload.question,
    )
    await app.state.queue.put(
        QuestionTask(
            question_id=record.question_id,
            file_id=record.file_id,
            question=record.question,
        )
    )

    return QuestionAcceptedResponse(question_id=record.question_id, status="processing")


@app.get("/questions/{question_id}", response_model=QuestionStatusResponse)
async def get_question(question_id: str) -> QuestionStatusResponse:
    record = app.state.store.get_question(question_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Question ID not found.")

    if record.status == "processing":
        return QuestionProcessingResponse(
            question_id=record.question_id,
            status="processing",
        )
    if record.status == "done":
        return QuestionDoneResponse(
            question_id=record.question_id,
            status="done",
            answer=record.answer or NOT_FOUND_ANSWER,
            citations=record.citations,
        )
    return QuestionErrorResponse(
        question_id=record.question_id,
        status="error",
        error=record.error or "Unknown processing error.",
    )
