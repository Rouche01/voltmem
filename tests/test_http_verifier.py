"""Tests for the opt-in HTTP chat-completions link verifier."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voltmem import create_memory  # noqa: E402
from voltmem.maintenance import (  # noqa: E402
    MaintenanceContext,
    reconcile_twins,
    reconcile_twins_default,
)
from voltmem.memory import MemoryLayer  # noqa: E402
from voltmem.verify import (  # noqa: E402
    CrossEncoderVerifier,
    HttpLLMLinkVerifier,
    LLMLinkVerifier,
    _http_chat_url,
    resolve_link_verifier,
)


@contextmanager
def _env(**values: str | None):
    previous = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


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


def test_create_memory_http_verify_env_attaches_http_verifier():
    with _http_server() as base:
        with _env(
            VOLTMEM_VERIFY_BACKEND="http",
            VOLTMEM_VERIFY_BASE_URL=base,
            VOLTMEM_VERIFY_MODEL="chat-model",
            VOLTMEM_VERIFY_API_KEY="secret",
            VOLTMEM_EMBED_BACKEND="hashing",
        ):
            with create_memory(":memory:", embeddings=True) as mem:
                judge = mem.layer._link_verifier
                assert isinstance(judge, HttpLLMLinkVerifier)
                assert judge.model == "chat-model"
                assert judge.base_url == base
                assert judge.api_key == "secret"
                assert mem.layer.verify_on_write is False


def test_create_memory_explicit_http_verify_beats_env():
    with _http_server() as env_base, _http_server() as arg_base:
        with _env(
            VOLTMEM_VERIFY_BACKEND="http",
            VOLTMEM_VERIFY_BASE_URL=env_base,
            VOLTMEM_VERIFY_MODEL="env-model",
        ):
            with create_memory(
                ":memory:",
                embeddings=True,
                embed_backend="hashing",
                verify_backend="http",
                verify_base_url=arg_base,
                verify_model="arg-model",
            ) as mem:
                judge = mem.layer._link_verifier
                assert isinstance(judge, HttpLLMLinkVerifier)
                assert judge.model == "arg-model"
                assert judge.base_url == arg_base


def test_verify_http_is_not_selected_by_embed_env_or_missing_ollama():
    with _env(
        VOLTMEM_VERIFY_BACKEND=None,
        VOLTMEM_VERIFY_BASE_URL="http://127.0.0.1:9",
        VOLTMEM_VERIFY_MODEL="chat-model",
        VOLTMEM_EMBED_BASE_URL="http://127.0.0.1:9",
        VOLTMEM_EMBED_MODEL="text-embedding-3-small",
    ):
        with create_memory(
            ":memory:",
            embeddings=True,
            embed_backend="hashing",
            ollama_url="http://127.0.0.1:9",
        ) as mem:
            judge = mem.layer._link_verifier
            assert isinstance(judge, LLMLinkVerifier)
            assert not isinstance(judge, HttpLLMLinkVerifier)


def test_unknown_verify_backend_raises():
    try:
        create_memory(
            ":memory:",
            embeddings=True,
            embed_backend="hashing",
            verify_backend="openai",
        )
    except ValueError as exc:
        assert "http" in str(exc)
        return
    raise AssertionError("vendor verify backend names should raise")


def test_http_verify_requires_model_and_base_url():
    try:
        create_memory(
            ":memory:",
            embeddings=True,
            embed_backend="hashing",
            verify_backend="http",
            verify_model="chat-model",
        )
    except ValueError as exc:
        assert "base_url" in str(exc)
    else:
        raise AssertionError("http verify should require base_url")
    try:
        create_memory(
            ":memory:",
            embeddings=True,
            embed_backend="hashing",
            verify_backend="http",
            verify_base_url="http://127.0.0.1:9",
        )
    except ValueError as exc:
        assert "model" in str(exc)
        return
    raise AssertionError("http verify should require model")


def test_sidecar_pool_honors_http_verify_env():
    from sidecar.memory_pool import MemoryPool

    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "verify.db")
        with _http_server() as base:
            with _env(
                VOLTMEM_EMBED_BACKEND="hashing",
                VOLTMEM_VERIFY_BACKEND="http",
                VOLTMEM_VERIFY_BASE_URL=base,
                VOLTMEM_VERIFY_MODEL="chat-model",
                VOLTMEM_VERIFY_API_KEY=None,
            ):
                pool = MemoryPool(db, embeddings=True)
                try:
                    judge = pool._root.layer._link_verifier
                    assert isinstance(judge, HttpLLMLinkVerifier)
                    assert judge.url == f"{base}/v1/chat/completions"
                    assert pool._root.layer.verify_on_write is False
                finally:
                    pool.close()


def test_sidecar_http_verify_fail_loud_at_startup():
    from sidecar.memory_pool import MemoryPool

    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "verify-down.db")
        with _env(
            VOLTMEM_EMBED_BACKEND="hashing",
            VOLTMEM_VERIFY_BACKEND="http",
            VOLTMEM_VERIFY_BASE_URL="http://127.0.0.1:9",
            VOLTMEM_VERIFY_MODEL="chat-model",
        ):
            try:
                MemoryPool(db, embeddings=True)
            except RuntimeError as exc:
                assert "http" in str(exc)
                return
            raise AssertionError("unreachable http verifier should fail sidecar startup")


def _always_related(_a, _b):
    return 1.0


def _sidecar_client():
    from fastapi.testclient import TestClient
    from sidecar.app import create_app

    return TestClient(create_app())


def test_sidecar_http_verify_env_add():
    """VOLTMEM_VERIFY_BACKEND=http wires the FastAPI sidecar to /v1/chat/completions."""
    with _http_server() as base:
        with _env(
            VOLTMEM_EMBEDDINGS="0",
            VOLTMEM_MAINTENANCE="0",
            VOLTMEM_DB_PATH=":memory:",
            VOLTMEM_PROFILE="default",
            VOLTMEM_VERIFY_BACKEND="http",
            VOLTMEM_VERIFY_BASE_URL=base,
            VOLTMEM_VERIFY_MODEL="chat-model",
            VOLTMEM_VERIFY_API_KEY="sidecar-token",
            VOLTMEM_API_KEY=None,
        ):
            with _sidecar_client() as client:
                health = client.get("/health")
                assert health.status_code == 200, health.text
                add = client.post(
                    "/v1/tenants/alice/memories",
                    json={"data": "I prefer darker colors and minimal fits"},
                )
                assert add.status_code == 200, add.text
                judge = client.app.state.pool._root.layer._link_verifier
                assert isinstance(judge, HttpLLMLinkVerifier)
                assert judge.model == "chat-model"
                assert judge.base_url == base
                assert judge.api_key == "sidecar-token"
                assert client.app.state.pool._root.layer.verify_on_write is False
                assert _HttpChatHandler.last_path == "/v1/chat/completions"
                assert _HttpChatHandler.last_authorization == "Bearer sidecar-token"
                ui = client.get("/ui")
                assert ui.status_code == 200
                assert "sidecar-token" not in ui.text
                assert "VOLTMEM_VERIFY_API_KEY" not in ui.text


def test_sidecar_app_http_verify_fail_loud_at_startup():
    with _env(
        VOLTMEM_EMBEDDINGS="0",
        VOLTMEM_MAINTENANCE="0",
        VOLTMEM_DB_PATH=":memory:",
        VOLTMEM_PROFILE="default",
        VOLTMEM_VERIFY_BACKEND="http",
        VOLTMEM_VERIFY_BASE_URL="http://127.0.0.1:9",
        VOLTMEM_VERIFY_MODEL="chat-model",
        VOLTMEM_API_KEY=None,
    ):
        try:
            with _sidecar_client():
                pass
        except RuntimeError as exc:
            assert "http" in str(exc)
            return
        raise AssertionError(
            "sidecar should fail at startup when the http verifier is unreachable"
        )


def test_reconcile_twins_http_update_merges_career_change():
    import time

    with _http_server(verdict="UPDATE") as base:
        judge = HttpLLMLinkVerifier(model="chat-model", base_url=base)
        mem = MemoryLayer(":memory:")
        t0 = time.time()
        mem.write(
            "User works as a data analyst",
            domain="professional_context",
            at_time=t0,
        )
        mem.write(
            "User changed careers and now works as a nurse",
            domain="professional_context",
            at_time=t0 + 10,
        )
        out = reconcile_twins(
            MaintenanceContext(mem),
            verifier=judge,
            similarity_fn=_always_related,
        )
        retired = [a for a in out if "old_id" in a]
        assert len(retired) == 1, out
        jobs = mem._active(domain="professional_context")
        assert len(jobs) == 1
        assert "nurse" in jobs[0].content


def test_reconcile_twins_http_failure_keeps_both():
    import time

    with _http_server() as base:
        judge = HttpLLMLinkVerifier(model="chat-model", base_url=base)
    mem = MemoryLayer(":memory:")
    t0 = time.time()
    mem.write(
        "User works as a data analyst",
        domain="professional_context",
        at_time=t0,
    )
    mem.write(
        "User changed careers and now works as a nurse",
        domain="professional_context",
        at_time=t0 + 10,
    )
    out = reconcile_twins(
        MaintenanceContext(mem),
        verifier=judge,
        similarity_fn=_always_related,
    )
    assert out == []
    assert len(mem._active()) == 2
    assert judge.failures >= 1


def test_slim_http_verify_attaches_without_embedder():
    with _http_server() as base:
        with create_memory(
            ":memory:",
            embeddings=False,
            verify_backend="http",
            verify_base_url=base,
            verify_model="chat-model",
        ) as mem:
            assert isinstance(mem.layer._link_verifier, HttpLLMLinkVerifier)
            assert mem.layer.verify_on_write is False


def test_reconcile_twins_default_honors_ollama_url():
    import voltmem.maintenance as maint

    seen = {}
    original = maint.reconcile_twins

    def _capture(ctx, verifier=None, **kwargs):
        seen["judge_url"] = getattr(verifier, "url", None)
        return []

    with _env(VOLTMEM_OLLAMA_URL="http://ollama.example:11434"):
        with MemoryLayer(":memory:") as layer:
            assert layer._link_verifier is None
            ctx = MaintenanceContext(layer)
            maint.reconcile_twins = _capture
            try:
                reconcile_twins_default(ctx)
            finally:
                maint.reconcile_twins = original
    assert seen["judge_url"] == "http://ollama.example:11434/api/generate"


def test_images_do_not_pack_a_chat_model():
    docker = (ROOT / "Dockerfile").read_text()
    assert "qwen" not in docker.lower()
    assert "chat/completions" not in docker
    assert "VOLTMEM_VERIFY_BACKEND" not in docker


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
        test_create_memory_http_verify_env_attaches_http_verifier,
        test_create_memory_explicit_http_verify_beats_env,
        test_verify_http_is_not_selected_by_embed_env_or_missing_ollama,
        test_unknown_verify_backend_raises,
        test_http_verify_requires_model_and_base_url,
        test_sidecar_pool_honors_http_verify_env,
        test_sidecar_http_verify_fail_loud_at_startup,
        test_sidecar_http_verify_env_add,
        test_sidecar_app_http_verify_fail_loud_at_startup,
        test_reconcile_twins_http_update_merges_career_change,
        test_reconcile_twins_http_failure_keeps_both,
        test_slim_http_verify_attaches_without_embedder,
        test_reconcile_twins_default_honors_ollama_url,
        test_images_do_not_pack_a_chat_model,
    ]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")
