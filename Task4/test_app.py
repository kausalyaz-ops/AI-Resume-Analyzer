from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

import app


class MockLLM:
    def __init__(self, answer: str = "Mock answer", failure: Exception | None = None):
        self.answer = answer
        self.failure = failure
        self.calls: list[list[dict[str, str]]] = []

    async def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        if self.failure:
            raise self.failure
        return self.answer


@pytest.fixture
def client() -> Generator[tuple[TestClient, app.InMemoryStore, MockLLM], None, None]:
    store = app.InMemoryStore()
    llm = MockLLM()
    settings = app.Settings(
        api_key="test-secret",
        openai_api_key="not-used-by-mock",
        model="test-model",
    )
    app.app.dependency_overrides[app.get_settings] = lambda: settings
    app.app.dependency_overrides[app.get_store] = lambda: store
    app.app.dependency_overrides[app.get_llm_client] = lambda: llm
    with TestClient(app.app) as test_client:
        yield test_client, store, llm
    app.app.dependency_overrides.clear()


def auth_headers() -> dict[str, str]:
    return {"x-api-key": "test-secret"}


def create_session(client: TestClient) -> str:
    response = client.post("/sessions", json={}, headers=auth_headers())
    assert response.status_code == 201
    return response.json()["id"]


def test_health_is_public(client):
    response = client[0].get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_missing_api_key_returns_401(client):
    response = client[0].post("/sessions", json={})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_invalid_api_key_returns_403(client):
    response = client[0].post(
        "/sessions", json={}, headers={"x-api-key": "wrong-secret"}
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden"


def test_create_session(client):
    response = client[0].post(
        "/sessions",
        json={"title": "Support conversation"},
        headers=auth_headers(),
    )
    assert response.status_code == 201
    assert response.json()["title"] == "Support conversation"
    assert response.json()["id"]


def test_empty_message_returns_422(client):
    session_id = create_session(client[0])
    response = client[0].post(
        f"/sessions/{session_id}/chat",
        json={"message": ""},
        headers=auth_headers(),
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_message_over_2000_characters_returns_413(client):
    session_id = create_session(client[0])
    response = client[0].post(
        f"/sessions/{session_id}/chat",
        json={"message": "x" * 2001},
        headers=auth_headers(),
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_missing_session_returns_404(client):
    response = client[0].get(
        "/sessions/not-a-session/messages",
        headers=auth_headers(),
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_chat_with_missing_session_returns_404(client):
    response = client[0].post(
        "/sessions/missing/chat",
        json={"message": "Hello"},
        headers=auth_headers(),
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_chat_uses_llm_and_messages_are_stored(client):
    test_client, _, llm = client
    session_id = create_session(test_client)
    response = test_client.post(
        f"/sessions/{session_id}/chat",
        json={"message": "Where is my order?"},
        headers=auth_headers(),
    )
    assert response.status_code == 200
    assert response.json()["message"]["content"] == "Mock answer"
    assert llm.calls[0][-1] == {
        "role": "user",
        "content": "Where is my order?",
    }

    messages = test_client.get(
        f"/sessions/{session_id}/messages",
        headers=auth_headers(),
    )
    assert messages.status_code == 200
    assert [message["role"] for message in messages.json()["messages"]] == [
        "user",
        "assistant",
    ]


def test_llm_failure_returns_502_and_does_not_store_partial_turn(client):
    test_client, store, llm = client
    session_id = create_session(test_client)
    llm.failure = RuntimeError("provider unavailable")
    response = test_client.post(
        f"/sessions/{session_id}/chat",
        json={"message": "This request should fail"},
        headers=auth_headers(),
    )
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_failure"
    session = test_client.get(
        f"/sessions/{session_id}/messages",
        headers=auth_headers(),
    )
    assert session.json()["messages"] == []
    assert store._sessions[session_id].messages == []


def test_cors_allows_configured_origin_only(client):
    test_client = client[0]
    allowed = test_client.options(
        "/sessions",
        headers={
            "Origin": app.ALLOWED_ORIGINS[0],
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-api-key,content-type",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == app.ALLOWED_ORIGINS[0]

    denied = test_client.options(
        "/sessions",
        headers={
            "Origin": "https://not-allowed.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in denied.headers


def test_invalid_json_body_has_consistent_validation_error(client):
    response = client[0].post(
        "/sessions",
        content="{",
        headers={**auth_headers(), "content-type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_authentication_not_configured_returns_500(client):
    test_client = client[0]
    app.app.dependency_overrides[app.get_settings] = lambda: app.Settings("", "", "test")
    response = test_client.post("/sessions", json={}, headers=auth_headers())
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"


def test_http_exception_fallback_uses_consistent_json(client):
    response = client[0].put("/sessions", headers=auth_headers())
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "http_error"


def test_settings_are_read_from_environment(monkeypatch):
    monkeypatch.setenv("TASK4_API_KEY", "environment-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_MODEL", "example-model")
    settings = app.get_settings()
    assert settings == app.Settings(
        api_key="environment-secret",
        openai_api_key="provider-secret",
        model="example-model",
    )


def test_openai_llm_client_calls_official_sdk():
    class FakeCompletions:
        async def create(self, **kwargs):
            assert kwargs["model"] == "test-model"
            assert kwargs["messages"] == [{"role": "user", "content": "hello"}]
            assert kwargs["max_tokens"] == 1000
            return type(
                "Response",
                (),
                {
                    "choices": [
                        type(
                            "Choice",
                            (),
                            {
                                "message": type(
                                    "Message", (), {"content": "mocked answer"}
                                )()
                            },
                        )()
                    ]
                },
            )()

    class FakeOpenAI:
        def __init__(self, api_key):
            assert api_key == "provider-secret"
            self.chat = type(
                "Chat", (), {"completions": FakeCompletions()}
            )()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            if len(args) != 3:
                raise AssertionError("async context manager expects exception details")
            return False

    async def run():
        with patch.object(app, "AsyncOpenAI", FakeOpenAI):
            llm = app.OpenAILLMClient(
                app.Settings("api-secret", "provider-secret", "test-model")
            )
            return await llm.complete([{"role": "user", "content": "hello"}])

    import asyncio

    assert asyncio.run(run()) == "mocked answer"


def test_openai_llm_client_rejects_missing_provider_key():
    import asyncio

    async def run():
        llm = app.OpenAILLMClient(app.Settings("api-secret", "", "test-model"))
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not configured"):
            await llm.complete([])

    asyncio.run(run())
