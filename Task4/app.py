import logging
import os
import secrets
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Protocol

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

ENV_FILE = Path(__file__).resolve().with_name(".env")
load_dotenv(dotenv_path=ENV_FILE)

logger = logging.getLogger("task4.api")
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
MAX_MESSAGE_LENGTH = 2000


@dataclass(frozen=True)
class Settings:
    api_key: str
    openai_api_key: str
    model: str


def get_settings() -> Settings:
    return Settings(
        api_key=os.getenv("TASK4_API_KEY", ""),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    content: str
    created_at: datetime


class SessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: Annotated[str, Field(min_length=1, max_length=100)] = "New session"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: Annotated[str, Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)]


class SessionResponse(BaseModel):
    id: str
    title: str
    created_at: datetime


class ChatResponse(BaseModel):
    session_id: str
    message: Message


class MessagesResponse(BaseModel):
    session_id: str
    messages: list[Message]


class SessionRecord(BaseModel):
    id: str
    title: str
    created_at: datetime
    messages: list[Message] = Field(default_factory=list)


class InMemoryStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionRecord] = {}

    async def create_session(self, title: str) -> SessionRecord:
        session = SessionRecord(
            id=str(uuid.uuid4()),
            title=title,
            created_at=datetime.now(timezone.utc),
        )
        self._sessions[session.id] = session
        return session

    async def get_session(self, session_id: str) -> SessionRecord | None:
        return self._sessions.get(session_id)

    async def add_messages(
        self, session_id: str, messages: Sequence[Message]
    ) -> SessionRecord:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        session.messages.extend(messages)
        return session


class LLMClient(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> str: ...


class OpenAILLMClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def complete(self, messages: list[dict[str, str]]) -> str:
        if not self._settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        async with AsyncOpenAI(api_key=self._settings.openai_api_key) as client:
            response = await client.chat.completions.create(
                model=self._settings.model,
                messages=messages,
                max_tokens=1000,
            )
        answer = response.choices[0].message.content
        if answer is None:
            raise RuntimeError("LLM returned an empty response")
        return answer


_default_store = InMemoryStore()


def get_store() -> InMemoryStore:
    return _default_store


def get_llm_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> LLMClient:
    return OpenAILLMClient(settings)


async def require_api_key(
    x_api_key: Annotated[str | None, Header()] = None,
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API authentication is not configured",
        )
    if x_api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )


app = FastAPI(title="Task 4 - Secured Chat API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    logger.debug("HTTP %d for %s", exc.status_code, request.url.path)
    code = {
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        413: "payload_too_large",
        500: "internal_error",
        502: "llm_failure",
    }.get(exc.status_code, "http_error")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": code,
                "message": str(exc.detail),
            }
        },
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    logger.debug("Request validation failed for %s", request.url.path)
    errors = exc.errors()
    too_long = any(error["type"] == "string_too_long" for error in errors)
    if too_long:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={
                "error": {
                    "code": "payload_too_large",
                    "message": f"Message must be at most {MAX_MESSAGE_LENGTH} characters.",
                }
            },
        )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": {
                "code": "validation_error",
                "message": "Request validation failed",
                "details": errors,
            }
        },
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/sessions",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
async def create_session(
    payload: SessionCreateRequest,
    store: Annotated[InMemoryStore, Depends(get_store)],
) -> SessionRecord:
    return await store.create_session(payload.title)


@app.post(
    "/sessions/{session_id}/chat",
    response_model=ChatResponse,
    dependencies=[Depends(require_api_key)],
)
async def chat(
    session_id: str,
    payload: ChatRequest,
    store: Annotated[InMemoryStore, Depends(get_store)],
    llm: Annotated[LLMClient, Depends(get_llm_client)],
) -> ChatResponse:
    session = await store.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )
    if len(payload.message) > MAX_MESSAGE_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Message must be at most {MAX_MESSAGE_LENGTH} characters.",
        )

    request_messages = [
        {"role": message.role, "content": message.content}
        for message in session.messages
    ]
    request_messages.append({"role": "user", "content": payload.message})
    try:
        answer = await llm.complete(request_messages)
    except Exception as exc:
        logger.exception("LLM request failed for session %s", session_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM request failed",
        ) from exc

    now = datetime.now(timezone.utc)
    user_message = Message(role="user", content=payload.message, created_at=now)
    assistant_message = Message(role="assistant", content=answer, created_at=now)
    await store.add_messages(session_id, [user_message, assistant_message])
    return ChatResponse(session_id=session_id, message=assistant_message)


@app.get(
    "/sessions/{session_id}/messages",
    response_model=MessagesResponse,
    dependencies=[Depends(require_api_key)],
)
async def get_messages(
    session_id: str,
    store: Annotated[InMemoryStore, Depends(get_store)],
) -> MessagesResponse:
    session = await store.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )
    return MessagesResponse(session_id=session_id, messages=session.messages)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
