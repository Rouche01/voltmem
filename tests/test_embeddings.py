"""Tests for embedding backend selection and create_memory env wiring."""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from voltmem import create_memory  # noqa: E402
from voltmem.embeddings import EmbeddingSimilarity  # noqa: E402
from voltmem.verify import CrossEncoderVerifier, LLMLinkVerifier  # noqa: E402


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


def test_auto_verifier_stays_on_ollama_llm():
    with create_memory(
        ":memory:", embeddings=True, embed_backend="hashing"
    ) as mem:
        assert isinstance(mem.layer._link_verifier, LLMLinkVerifier)
        assert not isinstance(mem.layer._link_verifier, CrossEncoderVerifier)


def test_cross_encoder_asks_for_embeddings_torch_extra():
    src = (ROOT / "voltmem" / "verify.py").read_text()
    assert "pip install voltmem[embeddings-torch]" in src
    assert "pip install voltmem[embeddings]" not in src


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
            finally:
                pool.close()


if __name__ == "__main__":
    tests = [
        test_hashing_backend_is_explicit,
        test_unknown_backend_raises,
        test_auto_prefers_fastembed_when_installed,
        test_create_memory_explicit_hashing_beats_env,
        test_create_memory_reads_embed_env,
        test_create_memory_auto_env_keeps_detect_order,
        test_default_extras_keep_torch_optional,
        test_auto_verifier_stays_on_ollama_llm,
        test_cross_encoder_asks_for_embeddings_torch_extra,
        test_sidecar_pool_honors_embed_env,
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
