"""Tests for embedding backend selection and create_memory env wiring."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voltmem import create_memory  # noqa: E402
from voltmem.embeddings import EmbeddingSimilarity  # noqa: E402
from voltmem.verify import (  # noqa: E402
    CrossEncoderVerifier,
    HttpLLMLinkVerifier,
    LLMLinkVerifier,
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


def test_hashing_backend_is_explicit():
    sim = EmbeddingSimilarity(backend="hashing")
    assert sim.backend == "hashing"
    vec = sim.embed("voltmem hashing probe")
    assert len(vec) == 256


def test_unknown_backend_raises():
    try:
        EmbeddingSimilarity(backend="not-a-backend")
    except RuntimeError as exc:
        assert "not-a-backend" in str(exc)
        return
    raise AssertionError("unknown backend should raise RuntimeError")


def _stub_embed(dim: int = 3):
    def embed(text: str) -> list[float]:
        return [0.1] * dim
    return embed


def test_auto_detect_prefers_fastembed_with_mocks():
    seen: list[str] = []
    original = EmbeddingSimilarity._make_backend

    def wrapped(self, backend):
        seen.append(backend)
        if backend == "fastembed":
            self.model = "mock-fastembed"
            return _stub_embed()
        raise AssertionError(f"auto-detect should stop at fastembed, tried {backend}")

    with patch.object(EmbeddingSimilarity, "_make_backend", wrapped):
        sim = EmbeddingSimilarity()
    assert sim.backend == "fastembed"
    assert seen == ["fastembed"]
    # Keep the real helper reachable so a typo in the stub path is obvious.
    assert callable(original)


def test_auto_detect_falls_through_in_order_with_mocks():
    seen: list[str] = []
    original = EmbeddingSimilarity._make_backend

    def wrapped(self, backend):
        seen.append(backend)
        if backend != "hashing":
            raise RuntimeError(f"{backend} mocked unavailable")
        return original(self, backend)

    with patch.object(EmbeddingSimilarity, "_make_backend", wrapped):
        sim = EmbeddingSimilarity()
    assert sim.backend == "hashing"
    assert seen == [
        "fastembed",
        "sentence-transformers",
        "ollama",
        "hashing",
    ]


def test_auto_detect_uses_sentence_transformers_before_ollama():
    seen: list[str] = []

    def wrapped(self, backend):
        seen.append(backend)
        if backend == "fastembed":
            raise RuntimeError("fastembed mocked unavailable")
        if backend == "sentence-transformers":
            self.model = "mock-st"
            return _stub_embed()
        raise AssertionError(f"should not try {backend} after ST succeeds")

    with patch.object(EmbeddingSimilarity, "_make_backend", wrapped):
        sim = EmbeddingSimilarity()
    assert sim.backend == "sentence-transformers"
    assert seen == ["fastembed", "sentence-transformers"]


def test_explicit_backend_does_not_fall_through():
    def wrapped(self, backend):
        raise RuntimeError(f"{backend} mocked unavailable")

    with patch.object(EmbeddingSimilarity, "_make_backend", wrapped):
        try:
            EmbeddingSimilarity(backend="fastembed")
        except RuntimeError as exc:
            assert "fastembed" in str(exc)
            return
    raise AssertionError("explicit backend failure should not fall through")


def test_auto_prefers_fastembed_when_installed():
    try:
        import fastembed  # noqa: F401
    except ImportError:
        return
    sim = EmbeddingSimilarity()
    assert sim.backend == "fastembed"
    assert sim.model == "sentence-transformers/all-MiniLM-L6-v2"
    assert len(sim.embed("voltmem fastembed probe")) == 384


def test_create_memory_explicit_hashing_beats_env():
    with _env(
        VOLTMEM_EMBED_BACKEND="fastembed",
        VOLTMEM_EMBED_MODEL="should-not-win",
    ):
        with create_memory(
            ":memory:",
            embeddings=True,
            embed_backend="hashing",
            embed_model="hashing-custom",
        ) as mem:
            sim = mem.layer._similarity_fn
            assert sim.backend == "hashing"
            assert sim.model == "hashing-custom"


def test_create_memory_reads_embed_env():
    with _env(VOLTMEM_EMBED_BACKEND="hashing", VOLTMEM_EMBED_MODEL=None):
        with create_memory(":memory:", embeddings=True) as mem:
            sim = mem.layer._similarity_fn
            assert sim.backend == "hashing"


def test_create_memory_reads_http_embed_env():
    with _http_server() as base:
        with _env(
            VOLTMEM_EMBED_BACKEND="http",
            VOLTMEM_EMBED_MODEL="text-embedding-3-small",
            VOLTMEM_EMBED_BASE_URL=base,
            VOLTMEM_EMBED_API_KEY="env-token",
        ):
            with create_memory(":memory:", embeddings=True) as mem:
                sim = mem.layer._similarity_fn
                assert sim.backend == "http"
                assert sim.model == "text-embedding-3-small"
                assert sim.embed_base_url == base
                assert sim.embed_api_key == "env-token"
                assert _HttpEmbedHandler.last_authorization == "Bearer env-token"


def test_create_memory_explicit_http_beats_env():
    with _http_server() as base:
        with _env(
            VOLTMEM_EMBED_BACKEND="http",
            VOLTMEM_EMBED_MODEL="env-model",
            VOLTMEM_EMBED_BASE_URL="http://127.0.0.1:9",
            VOLTMEM_EMBED_API_KEY="env-token",
        ):
            with create_memory(
                ":memory:",
                embeddings=True,
                embed_backend="http",
                embed_model="explicit-model",
                embed_base_url=base,
                embed_api_key="explicit-token",
            ) as mem:
                sim = mem.layer._similarity_fn
                assert sim.model == "explicit-model"
                assert sim.embed_base_url == base
                assert sim.embed_api_key == "explicit-token"
                assert _HttpEmbedHandler.last_authorization == "Bearer explicit-token"


def test_create_memory_auto_env_keeps_detect_order():
    try:
        import fastembed  # noqa: F401
    except ImportError:
        return
    with _env(VOLTMEM_EMBED_BACKEND="auto", VOLTMEM_EMBED_MODEL=None):
        with create_memory(":memory:", embeddings=True) as mem:
            sim = mem.layer._similarity_fn
            assert sim.backend == "fastembed"


def test_default_extras_keep_torch_optional():
    import tomllib

    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    embeddings = " ".join(extras["embeddings"])
    torch_extra = " ".join(extras["embeddings-torch"])
    all_extra = " ".join(extras["all"])
    assert "fastembed" in embeddings
    assert "sentence-transformers" not in embeddings
    assert "torch" not in embeddings
    assert "sentence-transformers" in torch_extra
    assert "fastembed" in all_extra
    assert "sentence-transformers" not in all_extra
    assert "torch" not in all_extra
    docker = (ROOT / "Dockerfile").read_text()
    assert "TextEmbedding" in docker
    assert "all-MiniLM-L6-v2" in docker
    assert "TextCrossEncoder" not in docker
    assert "ms-marco" in docker
    assert "xenova" in docker
    assert "Xenova" not in docker
    assert "torch must not be installed" in docker


def test_sidecar_startup_does_not_load_cross_encoder():
    import subprocess
    import sys

    probe = r"""
import sys
from sidecar.memory_pool import MemoryPool
import tempfile
pool = MemoryPool(tempfile.mktemp(suffix=".db"), embeddings=True)
try:
    assert "fastembed.rerank.cross_encoder" not in sys.modules
    from voltmem.verify import CrossEncoderVerifier, HttpLLMLinkVerifier, LLMLinkVerifier
    assert isinstance(pool._root.layer._link_verifier, LLMLinkVerifier)
    assert not isinstance(pool._root.layer._link_verifier, CrossEncoderVerifier)
    assert not isinstance(pool._root.layer._link_verifier, HttpLLMLinkVerifier)
    assert "fastembed.rerank.cross_encoder" not in sys.modules
finally:
    pool.close()
"""
    subprocess.check_call([sys.executable, "-c", probe], cwd=str(ROOT))


def test_auto_verifier_stays_on_ollama_llm():
    with create_memory(
        ":memory:", embeddings=True, embed_backend="hashing"
    ) as mem:
        judge = mem.layer._link_verifier
        assert isinstance(judge, LLMLinkVerifier)
        assert not isinstance(judge, CrossEncoderVerifier)
        assert not isinstance(judge, HttpLLMLinkVerifier)
        assert judge.model == "qwen2.5-coder:14b"
        assert judge.url.endswith("/api/generate")
        assert mem.layer.verify_on_write is False
    with create_memory(
        ":memory:",
        embeddings=True,
        embed_backend="hashing",
        ollama_url="http://127.0.0.1:9",
    ) as mem:
        judge = mem.layer._link_verifier
        assert isinstance(judge, LLMLinkVerifier)
        assert not isinstance(judge, HttpLLMLinkVerifier)
        assert judge.url == "http://127.0.0.1:9/api/generate"
    with create_memory(
        ":memory:",
        embeddings=True,
        embed_backend="hashing",
        ollama_url="http://ollama.example:11434",
        llm_model="custom-verify-model",
    ) as mem:
        judge = mem.layer._link_verifier
        assert isinstance(judge, LLMLinkVerifier)
        assert judge.model == "custom-verify-model"
        assert judge.url == "http://ollama.example:11434/api/generate"
    sidecar_src = (
        (ROOT / "sidecar" / "memory_pool.py").read_text()
        + (ROOT / "sidecar" / "app.py").read_text()
    )
    assert "CrossEncoderVerifier" not in sidecar_src


def test_docs_keep_minilm_families_apart():
    readme = (ROOT / "README.md").read_text()
    sidecar = (ROOT / "sidecar" / "README.md").read_text()
    deploy = (ROOT / "docs" / "SIDECAR.md").read_text()
    for text in (readme, sidecar, deploy):
        assert "sentence-transformers/all-MiniLM-L6-v2" in text
        assert "Xenova/ms-marco-MiniLM-L-6-v2" in text
        assert "CrossEncoder" in text or "cross-encoder" in text
    assert "cross-encoder/ms-marco-MiniLM-L-6-v2" in readme
    assert "opt-in" in readme.lower()
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert 'pip install -e ".[embeddings,sidecar]"' in ci
    assert "torch must not be installed by embeddings+sidecar" in ci


def test_cross_encoder_asks_for_embeddings_extra():
    src = (ROOT / "voltmem" / "verify.py").read_text()
    assert "pip install voltmem[embeddings]" in src
    assert "pip install voltmem[embeddings-torch]" in src


def test_cross_encoder_prefers_fastembed_when_installed():
    try:
        import fastembed  # noqa: F401
    except ImportError:
        return
    ce = CrossEncoderVerifier()
    assert ce.backend == "fastembed"
    assert ce.model_name == "Xenova/ms-marco-MiniLM-L-6-v2"
    score = ce.score(
        "User explicitly said they changed careers and now work as a nurse",
        "User works as a data analyst",
    )
    assert abs(score - (-6.343)) < 0.05


def test_cross_encoder_sentence_transformers_compat_backend():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return
    ce = CrossEncoderVerifier(backend="sentence-transformers")
    assert ce.backend == "sentence-transformers"
    assert ce.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    score = ce.score(
        "User explicitly said they changed careers and now work as a nurse",
        "User works as a data analyst",
    )
    assert abs(score - (-6.343)) < 0.05


def _http_input_text(raw) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], str):
        return raw[0]
    raise ValueError("input must be a string or a one-item string array")


class _HttpEmbedHandler(BaseHTTPRequestHandler):
    calls = 0
    fail_first = 0
    reject_string = False
    last_authorization = None
    last_extra = None
    last_input = None
    last_path = None
    seen_inputs: list = []

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode())
        type(self).calls += 1
        type(self).last_authorization = self.headers.get("Authorization")
        type(self).last_extra = self.headers.get("X-Voltmem-Embed")
        type(self).last_input = body.get("input")
        type(self).last_path = self.path
        type(self).seen_inputs.append(body.get("input"))
        if self.path != "/v1/embeddings":
            self.send_error(404)
            return
        if type(self).calls <= type(self).fail_first:
            self.send_error(429)
            return
        raw = body.get("input")
        if type(self).reject_string and isinstance(raw, str):
            self.send_error(400)
            return
        try:
            text = _http_input_text(raw)
        except ValueError:
            self.send_error(400)
            return
        vec = [float(len(text)), 1.0, 0.5]
        payload = json.dumps({
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": vec}],
            "model": body["model"],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _http_server(*, fail_first: int = 0, reject_string: bool = False):
    _HttpEmbedHandler.calls = 0
    _HttpEmbedHandler.fail_first = fail_first
    _HttpEmbedHandler.reject_string = reject_string
    _HttpEmbedHandler.last_authorization = None
    _HttpEmbedHandler.last_extra = None
    _HttpEmbedHandler.last_input = None
    _HttpEmbedHandler.last_path = None
    _HttpEmbedHandler.seen_inputs = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HttpEmbedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_http_backend_posts_v1_embeddings():
    with _http_server() as base:
        sim = EmbeddingSimilarity(
            backend="http",
            model="text-embedding-3-small",
            embed_base_url=base,
        )
        assert sim.backend == "http"
        vec = sim.embed("abcd")
        assert vec == [4.0, 1.0, 0.5]
        assert sim.embed("abcd") == vec
        assert _HttpEmbedHandler.calls == 2  # init probe + first embed; cache hits second
        assert _HttpEmbedHandler.last_input == "abcd"
        assert _HttpEmbedHandler.seen_inputs == [
            "voltmem backend probe",
            "abcd",
        ]


def test_http_backend_retries_array_input_on_shape_error():
    with _http_server(reject_string=True) as base:
        sim = EmbeddingSimilarity(
            backend="http",
            model="text-embedding-3-small",
            embed_base_url=base,
        )
        assert sim.backend == "http"
        assert sim.embed("abcd") == [4.0, 1.0, 0.5]
        assert _HttpEmbedHandler.seen_inputs == [
            "voltmem backend probe",
            ["voltmem backend probe"],
            ["abcd"],
        ]
        assert _HttpEmbedHandler.last_input == ["abcd"]


def test_http_backend_retries_429():
    with _http_server(fail_first=1) as base:
        sim = EmbeddingSimilarity(
            backend="http",
            model="text-embedding-3-small",
            embed_base_url=base,
        )
        assert sim.backend == "http"
        assert _HttpEmbedHandler.calls >= 2


def test_http_backend_fails_loud_when_server_unreachable():
    try:
        EmbeddingSimilarity(
            backend="http",
            model="text-embedding-3-small",
            embed_base_url="http://127.0.0.1:9",
        )
    except RuntimeError as exc:
        assert "http" in str(exc)
        return
    raise AssertionError("unreachable http backend should fail at startup probe")


def test_http_backend_requires_base_url_and_model():
    try:
        EmbeddingSimilarity(backend="http", model="text-embedding-3-small")
    except RuntimeError as exc:
        assert "embed_base_url" in str(exc)
    else:
        raise AssertionError("http backend should require embed_base_url")
    try:
        EmbeddingSimilarity(backend="http", embed_base_url="http://127.0.0.1:9")
    except RuntimeError as exc:
        assert "model" in str(exc)
        return
    raise AssertionError("http backend should require model")


def test_http_backend_omits_auth_when_key_empty():
    with _http_server() as base:
        EmbeddingSimilarity(
            backend="http",
            model="text-embedding-3-small",
            embed_base_url=base,
            embed_api_key="  ",
        )
        assert _HttpEmbedHandler.last_authorization is None


def test_http_backend_sends_bearer_and_extra_headers():
    with _http_server() as base:
        EmbeddingSimilarity(
            backend="http",
            model="text-embedding-3-small",
            embed_base_url=base,
            embed_api_key="secret-token",
            embed_headers={"X-Voltmem-Embed": "tei"},
        )
        assert _HttpEmbedHandler.last_authorization == "Bearer secret-token"
        assert _HttpEmbedHandler.last_extra == "tei"


def test_auto_detect_does_not_try_http():
    seen: list[str] = []
    original = EmbeddingSimilarity._make_backend

    def wrapped(self, backend):
        seen.append(backend)
        if backend != "hashing":
            raise RuntimeError(f"{backend} mocked unavailable")
        return original(self, backend)

    with patch.object(EmbeddingSimilarity, "_make_backend", wrapped):
        EmbeddingSimilarity()
    assert "http" not in seen
    assert "openai" not in seen


class _OllamaEmbedHandler(BaseHTTPRequestHandler):
    last_path = None
    last_body = None

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode())
        type(self).last_path = self.path
        type(self).last_body = body
        if self.path != "/api/embeddings":
            self.send_error(404)
            return
        payload = json.dumps({"embedding": [0.2, 0.4, 0.6]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _ollama_server():
    _OllamaEmbedHandler.last_path = None
    _OllamaEmbedHandler.last_body = None
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OllamaEmbedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_native_ollama_backend_posts_api_embeddings():
    with _ollama_server() as url:
        sim = EmbeddingSimilarity(
            backend="ollama",
            model="nomic-embed-text",
            ollama_url=url,
        )
        assert sim.backend == "ollama"
        assert sim.embed("abcd") == [0.2, 0.4, 0.6]
        assert _OllamaEmbedHandler.last_path == "/api/embeddings"
        assert _OllamaEmbedHandler.last_body["prompt"] == "abcd"
        assert "input" not in _OllamaEmbedHandler.last_body


def test_sidecar_pool_honors_embed_env():
    from sidecar.memory_pool import MemoryPool

    with tempfile.TemporaryDirectory() as tmp:
        db = str(Path(tmp) / "embed.db")
        with _env(
            VOLTMEM_EMBED_BACKEND="hashing",
            VOLTMEM_EMBED_MODEL=None,
            VOLTMEM_OLLAMA_URL="http://ollama.example:11434",
        ):
            pool = MemoryPool(db, embeddings=True)
            try:
                sim = pool._root.layer._similarity_fn
                assert sim.backend == "hashing"
                assert sim.ollama_url == "http://ollama.example:11434"
                judge = pool._root.layer._link_verifier
                assert isinstance(judge, LLMLinkVerifier)
                assert not isinstance(judge, CrossEncoderVerifier)
                assert not isinstance(judge, HttpLLMLinkVerifier)
                assert judge.model == "qwen2.5-coder:14b"
                assert judge.url == "http://ollama.example:11434/api/generate"
                assert pool._root.layer.verify_on_write is False
            finally:
                pool.close()

        with _http_server() as base:
            db = str(Path(tmp) / "http.db")
            with _env(
                VOLTMEM_EMBED_BACKEND="http",
                VOLTMEM_EMBED_MODEL="text-embedding-3-small",
                VOLTMEM_EMBED_BASE_URL=base,
                VOLTMEM_EMBED_API_KEY=None,
            ):
                pool = MemoryPool(db, embeddings=True)
                try:
                    sim = pool._root.layer._similarity_fn
                    assert sim.backend == "http"
                    assert sim.embed_base_url == base
                    assert sim.embed_api_key is None
                finally:
                    pool.close()


def _sidecar_client():
    from fastapi.testclient import TestClient
    from sidecar.app import create_app

    return TestClient(create_app())


def test_sidecar_http_embeddings_env_add_and_search():
    """VOLTMEM_EMBEDDINGS=1 + backend=http wires the FastAPI sidecar to /v1/embeddings."""
    with _http_server() as base:
        with _env(
            VOLTMEM_EMBEDDINGS="1",
            VOLTMEM_MAINTENANCE="0",
            VOLTMEM_DB_PATH=":memory:",
            VOLTMEM_PROFILE="default",
            VOLTMEM_EMBED_BACKEND="http",
            VOLTMEM_EMBED_MODEL="text-embedding-3-small",
            VOLTMEM_EMBED_BASE_URL=base,
            VOLTMEM_EMBED_API_KEY="sidecar-token",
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
                mid = add.json()["id"]
                search = client.get(
                    "/v1/tenants/alice/memories/search",
                    params={"q": "prefer darker colors", "limit": 3},
                )
                assert search.status_code == 200, search.text
                hits = search.json()
                assert any(hit["id"] == mid for hit in hits)
                sim = client.app.state.pool._root.layer._similarity_fn
                assert sim.backend == "http"
                assert sim.model == "text-embedding-3-small"
                assert sim.embed_base_url == base
                assert sim.embed_api_key == "sidecar-token"
                assert _HttpEmbedHandler.last_path == "/v1/embeddings"
                assert _HttpEmbedHandler.last_authorization == "Bearer sidecar-token"
                assert _HttpEmbedHandler.calls >= 2


def test_sidecar_http_embeddings_fail_loud_at_startup():
    with _env(
        VOLTMEM_EMBEDDINGS="1",
        VOLTMEM_MAINTENANCE="0",
        VOLTMEM_DB_PATH=":memory:",
        VOLTMEM_PROFILE="default",
        VOLTMEM_EMBED_BACKEND="http",
        VOLTMEM_EMBED_MODEL="text-embedding-3-small",
        VOLTMEM_EMBED_BASE_URL="http://127.0.0.1:9",
        VOLTMEM_EMBED_API_KEY=None,
        VOLTMEM_API_KEY=None,
    ):
        try:
            with _sidecar_client():
                pass
        except RuntimeError as exc:
            assert "http" in str(exc)
            return
        raise AssertionError("sidecar should fail at startup when http embeddings are unreachable")


if __name__ == "__main__":
    tests = [
        test_hashing_backend_is_explicit,
        test_unknown_backend_raises,
        test_auto_detect_prefers_fastembed_with_mocks,
        test_auto_detect_falls_through_in_order_with_mocks,
        test_auto_detect_uses_sentence_transformers_before_ollama,
        test_explicit_backend_does_not_fall_through,
        test_auto_prefers_fastembed_when_installed,
        test_create_memory_explicit_hashing_beats_env,
        test_create_memory_reads_embed_env,
        test_create_memory_reads_http_embed_env,
        test_create_memory_explicit_http_beats_env,
        test_create_memory_auto_env_keeps_detect_order,
        test_default_extras_keep_torch_optional,
        test_sidecar_startup_does_not_load_cross_encoder,
        test_auto_verifier_stays_on_ollama_llm,
        test_docs_keep_minilm_families_apart,
        test_cross_encoder_asks_for_embeddings_extra,
        test_cross_encoder_prefers_fastembed_when_installed,
        test_cross_encoder_sentence_transformers_compat_backend,
        test_http_backend_posts_v1_embeddings,
        test_http_backend_retries_array_input_on_shape_error,
        test_http_backend_retries_429,
        test_http_backend_fails_loud_when_server_unreachable,
        test_http_backend_requires_base_url_and_model,
        test_http_backend_omits_auth_when_key_empty,
        test_http_backend_sends_bearer_and_extra_headers,
        test_auto_detect_does_not_try_http,
        test_native_ollama_backend_posts_api_embeddings,
        test_sidecar_pool_honors_embed_env,
        test_sidecar_http_embeddings_env_add_and_search,
        test_sidecar_http_embeddings_fail_loud_at_startup,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed}/{passed + failed} tests passed")
    if failed:
        sys.exit(1)
