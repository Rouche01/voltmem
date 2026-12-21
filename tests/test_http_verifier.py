"""Tests for the opt-in HTTP chat-completions link verifier."""

from __future__ import annotations

import json
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voltmem import create_memory  # noqa: E402
from voltmem.verify import (  # noqa: E402
    CrossEncoderVerifier,
    HttpLLMLinkVerifier,
    LLMLinkVerifier,
    _http_chat_url,
    resolve_link_verifier,
)


class _HttpChatHandler(BaseHTTPRequestHandler):
    calls = 0
    fail_first = 0
    reject_json_mode = False
    last_authorization = None
    last_path = None
    last_body = None
    seen_json_mode: list[bool] = []
    verdict = "UPDATE"

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode())
        type(self).calls += 1
        type(self).last_authorization = self.headers.get("Authorization")
        type(self).last_path = self.path
        type(self).last_body = body
        type(self).seen_json_mode.append("response_format" in body)
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        if type(self).calls <= type(self).fail_first:
            self.send_error(429)
            return
        if type(self).reject_json_mode and "response_format" in body:
            self.send_error(400)
            return
        content = json.dumps({
            "same_subject": True,
            "same_attribute": True,
            "decision": type(self).verdict,
        })
        if body.get("messages") == [{
            "role": "user",
            "content": 'Reply with JSON only: {"ok": true}',
        }]:
            content = '{"ok": true}'
        payload = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": content}}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _http_server(*, fail_first: int = 0, reject_json_mode: bool = False,
                 verdict: str = "UPDATE"):
    _HttpChatHandler.calls = 0
    _HttpChatHandler.fail_first = fail_first
    _HttpChatHandler.reject_json_mode = reject_json_mode
    _HttpChatHandler.last_authorization = None
    _HttpChatHandler.last_path = None
    _HttpChatHandler.last_body = None
    _HttpChatHandler.seen_json_mode = []
    _HttpChatHandler.verdict = verdict
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HttpChatHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_http_chat_url_join():
    assert _http_chat_url("http://127.0.0.1:4000") == (
        "http://127.0.0.1:4000/v1/chat/completions"
    )
    assert _http_chat_url("http://127.0.0.1:4000/") == (
        "http://127.0.0.1:4000/v1/chat/completions"
    )
    assert _http_chat_url("http://127.0.0.1:4000/v1") == (
        "http://127.0.0.1:4000/v1/chat/completions"
    )
    assert _http_chat_url("http://127.0.0.1:4000/v1/chat/completions") == (
        "http://127.0.0.1:4000/v1/chat/completions"
    )


def test_http_verifier_requires_base_url_and_model():
    try:
        HttpLLMLinkVerifier(model="chat-model", base_url="")
    except ValueError as exc:
        assert "base_url" in str(exc)
    else:
        raise AssertionError("http verifier should require base_url")
    try:
        HttpLLMLinkVerifier(model="", base_url="http://127.0.0.1:9")
    except ValueError as exc:
        assert "model" in str(exc)
    else:
        raise AssertionError("http verifier should require model")


def test_http_verifier_fails_loud_when_unreachable():
    try:
        HttpLLMLinkVerifier(
            model="chat-model",
            base_url="http://127.0.0.1:9",
        )
    except RuntimeError as exc:
        assert "http" in str(exc)
        return
    raise AssertionError("unreachable http verifier should fail at startup probe")


def test_http_verifier_posts_chat_completions_and_parses_update():
    with _http_server() as base:
        judge = HttpLLMLinkVerifier(
            model="chat-model",
            base_url=base,
            api_key="secret",
        )
        assert judge.backend == "http"
        assert judge.url.endswith("/v1/chat/completions")
        assert _HttpChatHandler.calls == 1
        assert _HttpChatHandler.last_path == "/v1/chat/completions"
        assert _HttpChatHandler.last_authorization == "Bearer secret"
        assert judge.verify("I live in Paris", "I live in Berlin", "location")
        assert _HttpChatHandler.calls == 2
        body = _HttpChatHandler.last_body
        assert body["model"] == "chat-model"
        assert body["temperature"] == 0
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["role"] == "user"
        assert "I live in Berlin" in body["messages"][1]["content"]
        assert "I live in Paris" in body["messages"][1]["content"]
        assert body["response_format"] == {"type": "json_object"}
        assert judge.verify("I live in Paris", "I live in Berlin", "location")
        assert _HttpChatHandler.calls == 2


def test_http_verifier_keep_both_and_empty_key():
    with _http_server(verdict="KEEP_BOTH") as base:
        judge = HttpLLMLinkVerifier(model="chat-model", base_url=base)
        assert _HttpChatHandler.last_authorization is None
        assert not judge.verify(
            "User is proficient in Japanese",
            "User is proficient in Python",
            "skill",
        )


def test_http_verifier_retries_without_json_mode_on_400():
    with _http_server(reject_json_mode=True) as base:
        judge = HttpLLMLinkVerifier(model="chat-model", base_url=base)
        assert _HttpChatHandler.seen_json_mode[:2] == [True, False]
        assert judge.verify("I moved to Paris", "I live in Berlin", "location")
        assert _HttpChatHandler.seen_json_mode[-1] is False


def test_http_verifier_retries_429_then_succeeds():
    with _http_server(fail_first=1) as base:
        judge = HttpLLMLinkVerifier(model="chat-model", base_url=base)
        assert _HttpChatHandler.calls == 2
        assert judge.calls == 0


def test_http_verify_failure_keeps_both_after_start():
    with _http_server() as base:
        judge = HttpLLMLinkVerifier(model="chat-model", base_url=base)
    assert not judge.verify("I live in Paris", "I live in Berlin", "location")
    assert judge.failures == 1


def test_auto_verifier_stays_native_ollama():
    judge = resolve_link_verifier("auto", has_embedder=True)
    assert isinstance(judge, LLMLinkVerifier)
    assert not isinstance(judge, HttpLLMLinkVerifier)
    assert not isinstance(judge, CrossEncoderVerifier)
    assert judge.url.endswith("/api/generate")
    missing = resolve_link_verifier(
        "auto",
        has_embedder=True,
        ollama_url="http://127.0.0.1:9",
    )
    assert isinstance(missing, LLMLinkVerifier)
    assert not isinstance(missing, HttpLLMLinkVerifier)
    assert missing.url == "http://127.0.0.1:9/api/generate"
    assert resolve_link_verifier("auto", has_embedder=False) is None


def test_http_verifier_is_opt_in_on_create_memory():
    with _http_server() as base:
        judge = HttpLLMLinkVerifier(model="chat-model", base_url=base)
        with create_memory(
            ":memory:",
            embeddings=True,
            embed_backend="hashing",
            link_verifier=judge,
        ) as mem:
            assert mem.layer._link_verifier is judge
            auto = create_memory(
                ":memory:", embeddings=True, embed_backend="hashing"
            )
            try:
                attached = auto.layer._link_verifier
                assert isinstance(attached, LLMLinkVerifier)
                assert not isinstance(attached, HttpLLMLinkVerifier)
            finally:
                auto.close()


if __name__ == "__main__":
    tests = [
        test_http_chat_url_join,
        test_http_verifier_requires_base_url_and_model,
        test_http_verifier_fails_loud_when_unreachable,
        test_http_verifier_posts_chat_completions_and_parses_update,
        test_http_verifier_keep_both_and_empty_key,
        test_http_verifier_retries_without_json_mode_on_400,
        test_http_verifier_retries_429_then_succeeds,
        test_http_verify_failure_keeps_both_after_start,
        test_auto_verifier_stays_native_ollama,
        test_http_verifier_is_opt_in_on_create_memory,
    ]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")
