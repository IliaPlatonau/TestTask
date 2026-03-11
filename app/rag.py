from __future__ import annotations

import io
import json
import re
from threading import Lock
from typing import Any

from docx import Document as DocxDocument
from langchain.retrievers import EnsembleRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.config import Settings


NOT_FOUND_ANSWER = "В документе нет информации по этому вопросу"
SYSTEM_PROMPT = """You answer questions about a legal document using only provided context.
Match party roles by their definitions in the document even if role labels differ between the question and the text.
Prefer the shortest factual answer span that directly answers the question.
If the context does not contain the answer, use this exact text: В документе нет информации по этому вопросу
Return only the final factual answer in Russian.
No analysis, no reasoning steps, no preface, no comments.
Do not mention chunk ids, document positions, or retrieval process.
Output strictly valid JSON with one field only: {{"answer":"..."}}"""


class RAGService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._vector_lock = Lock()

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", "\\n\\n", "\\n", ". ", " "],
        )
        self._embeddings = OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )
        self._llm = ChatOllama(
            model=settings.chat_model,
            base_url=settings.ollama_base_url,
            temperature=0.0,
            format="json",
            reasoning=settings.chat_reasoning,
            num_ctx=settings.chat_num_ctx,
            num_predict=settings.chat_num_predict,
            num_thread=settings.chat_num_thread,
            keep_alive=settings.chat_keep_alive,
        )
        self._vector_store = Chroma(
            collection_name=settings.chroma_collection,
            persist_directory=str(settings.chroma_dir),
            embedding_function=self._embeddings,
        )
        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "Question:\n{question}\n\nContext:\n{context}"),
            ]
        )

    def index_document(
        self,
        file_id: str,
        filename: str,
        content: bytes,
    ) -> list[Document]:
        text = self._extract_text_from_docx(content)
        if len(text) < 30:
            raise ValueError("Could not extract enough text from the document.")

        base_doc = Document(
            page_content=text,
            metadata={"file_id": file_id, "source": filename},
        )
        chunks = self._splitter.split_documents([base_doc])
        if not chunks:
            raise ValueError("Could not split the document into chunks.")

        for idx, chunk in enumerate(chunks):
            chunk.metadata["file_id"] = file_id
            chunk.metadata["source"] = filename
            chunk.metadata["chunk_id"] = idx

        ids = [f"{file_id}:{doc.metadata['chunk_id']}" for doc in chunks]
        with self._vector_lock:
            self._vector_store.add_documents(chunks, ids=ids)
        return chunks

    def build_bm25_retriever(self, chunks: list[Document]) -> BM25Retriever:
        retriever = BM25Retriever.from_documents(chunks)
        retriever.k = self._settings.bm25_k
        return retriever

    def answer_question(
        self,
        file_id: str,
        question: str,
        bm25_retriever: BM25Retriever,
    ) -> tuple[str, list[dict[str, Any]]]:
        docs = self._retrieve_context(file_id=file_id, question=question, bm25=bm25_retriever)
        if not docs:
            return NOT_FOUND_ANSWER, []

        context = self._format_context(docs)
        messages = self._prompt.format_messages(question=question, context=context)
        response = self._llm.invoke(messages)

        raw_answer = response.content if isinstance(response.content, str) else str(response.content)
        answer = self._extract_answer(raw_answer)
        if not answer:
            answer = NOT_FOUND_ANSWER

        citations = [self._build_citation(doc) for doc in docs[:3]]
        return answer, citations

    def _retrieve_context(
        self,
        file_id: str,
        question: str,
        bm25: BM25Retriever,
    ) -> list[Document]:
        if self._settings.use_vector_retrieval:
            vector_retriever = self._vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": self._settings.vector_k, "filter": {"file_id": file_id}},
            )
            ensemble = EnsembleRetriever(retrievers=[bm25, vector_retriever], weights=[0.45, 0.55])
            docs = ensemble.invoke(question)
        else:
            docs = bm25.invoke(question)

        unique_docs: list[Document] = []
        seen: set[str] = set()
        for doc in docs:
            if self._is_noisy_chunk(doc.page_content):
                continue
            key = f"{doc.metadata.get('file_id')}:{doc.metadata.get('chunk_id')}"
            if key in seen:
                continue
            seen.add(key)
            unique_docs.append(doc)
            if len(unique_docs) >= self._settings.context_k:
                break
        return unique_docs

    def _extract_text_from_docx(self, content: bytes) -> str:
        try:
            doc = DocxDocument(io.BytesIO(content))
        except Exception as exc:
            raise ValueError("File is not a valid .docx document.") from exc

        sections: list[str] = []
        seen_sections: set[str] = set()

        def append_section(value: str) -> None:
            normalized = re.sub(r"\s+", " ", value).strip()
            if not normalized or normalized in seen_sections:
                return
            seen_sections.add(normalized)
            sections.append(normalized)

        def collect_paragraphs(paragraphs: list[Any]) -> None:
            for paragraph in paragraphs:
                append_section(paragraph.text)

        def collect_tables(tables: list[Any]) -> None:
            for table in tables:
                for row in table.rows:
                    cells = [re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells]
                    non_empty_cells = [cell for cell in cells if cell]
                    if non_empty_cells:
                        append_section(" | ".join(non_empty_cells))

        collect_paragraphs(doc.paragraphs)
        if self._settings.include_tables:
            collect_tables(doc.tables)

        # Legal documents often keep dates in headers/footers.
        for section in doc.sections:
            collect_paragraphs(section.header.paragraphs)
            collect_paragraphs(section.footer.paragraphs)
            if self._settings.include_tables:
                collect_tables(section.header.tables)
                collect_tables(section.footer.tables)

        merged = "\n".join(sections).strip()
        merged = merged.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", " ")
        merged = merged.replace("\r\n", "\n").replace("\r", "\n")
        merged = re.sub(r"[ \t]+", " ", merged)
        merged = re.sub(r"\n{2,}", "\n", merged)
        cleaned_lines: list[str] = []
        seen_lines: set[str] = set()
        for raw_line in merged.split("\n"):
            line = self._sanitize_line(raw_line)
            if not line or line in seen_lines:
                continue
            seen_lines.add(line)
            cleaned_lines.append(line)
        return "\n".join(cleaned_lines)

    def _format_context(self, docs: list[Document]) -> str:
        return "\n\n".join(doc.page_content.strip() for doc in docs if doc.page_content.strip())

    def _build_citation(self, doc: Document) -> dict[str, Any]:
        raw_chunk_id = doc.metadata.get("chunk_id", -1)
        chunk_id = int(raw_chunk_id) if str(raw_chunk_id).isdigit() else -1

        quote = re.sub(r"\s+", " ", doc.page_content).strip()
        if len(quote) > 320:
            quote = f"{quote[:317]}..."

        return {
            "chunk_id": chunk_id,
            "source": str(doc.metadata.get("source", "uploaded.docx")),
            "quote": quote,
        }

    def _sanitize_line(self, raw_line: str) -> str:
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            return ""

        line = line.replace("№", "№ номер ")
        line = line.replace("**", "")
        line = re.sub(r"^#+\s*", "", line)

        if line.startswith("---"):
            return ""
        if line.count("|") >= 4:
            return ""
        if re.fullmatch(r"[-:| ]+", line):
            return ""

        tokens = re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", line.lower())
        if len(tokens) >= 12 and len(set(tokens)) <= 2:
            return ""

        has_date = bool(
            re.search(r"\b\d{2}\.\d{2}\.\d{4}\b", line)
            or re.search(r"от\s+[«\"]?\d{1,2}[»\"]?\s+[А-Яа-яЁё]+\s+20\d{2}", line)
        )
        if has_date and "дата" not in line.lower():
            line = f"дата {line}"

        return line

    def _is_noisy_chunk(self, text: str) -> bool:
        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized:
            return True

        if normalized.count("|") >= 20:
            return True

        tokens = re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", normalized.lower())
        if len(tokens) >= 30:
            unique_ratio = len(set(tokens)) / max(len(tokens), 1)
            if unique_ratio < 0.12:
                return True

        return False

    def _extract_answer(self, raw: str) -> str:
        candidate = self._strip_code_fence(raw).strip()
        payload = self._try_parse_json(candidate)
        if payload is None:
            match = re.search(r"\{[\s\S]*\}", candidate)
            if match:
                payload = self._try_parse_json(match.group(0))
        if not isinstance(payload, dict):
            return ""
        answer = payload.get("answer")
        if not isinstance(answer, str):
            return ""
        return re.sub(r"\s+", " ", answer).strip()

    def _try_parse_json(self, value: str) -> dict[str, Any] | None:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _strip_code_fence(self, value: str) -> str:
        stripped = value.strip()
        if not stripped.startswith("```"):
            return stripped
        lines = stripped.splitlines()
        if len(lines) < 3:
            return stripped
        if lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
        return stripped
