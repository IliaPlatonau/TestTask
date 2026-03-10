# RAG API (FastAPI + Ollama)

Сервис отвечает на вопросы по загруженному `.docx` документу.

## Возможности

- `POST /files` - загрузка и индексация документа.
- `POST /questions` - постановка вопроса, возврат `question_id`.
- `GET /questions/{question_id}` - статус обработки и финальный ответ.
- `GET /ui` - встроенный интерфейс для ручной проверки.

## Стек

- FastAPI
- LangChain
- Ollama (`qwen3:4b` + `nomic-embed-text`)
- Chroma
- BM25 + векторный retrieval через `EnsembleRetriever`

## Запуск

```bash
docker compose up --build
```

После старта:

- API: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`
- UI: `http://localhost:8000/ui`

## Пример API

1. Загрузка файла:

```bash
curl -X POST "http://localhost:8000/files" -F "file=@ADC_8 (1).docx"
```

2. Создание вопроса:

```bash
curl -X POST "http://localhost:8000/questions" ^
  -H "Content-Type: application/json" ^
  -d "{\"file_id\":\"<file_id>\",\"question\":\"Укажи предмет договора\"}"
```

3. Получение результата:

```bash
curl "http://localhost:8000/questions/<question_id>"
```
