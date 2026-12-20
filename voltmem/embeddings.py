"""
Pluggable embedding-based similarity for VoltMem retrieval.
==========================================================

VoltMem's contribution is the volatility/freshness weighting applied *on top of*
a semantic-similarity signal. The core library ships with a dependency-free
keyword scorer; this module provides a drop-in embedding scorer for real semantic
retrieval:

    from voltmem import MemoryLayer
    from voltmem.embeddings import EmbeddingSimilarity

    sim = EmbeddingSimilarity()            # auto-detects the best available backend
    mem = MemoryLayer(":memory:", similarity_fn=sim)

Backend auto-detection (first that works wins), overridable via backend=...:

  1. "fastembed"              — local ONNX MiniLM
                               (sentence-transformers/all-MiniLM-L6-v2 by default)
  2. "sentence-transformers"  — local compat path (all-MiniLM-L6-v2 by default)
  3. "ollama"                 — local daemon at http://localhost:11434
                               (nomic-embed-text by default)
  4. "hashing"               — deterministic, dependency-free fallback so the
                               library and benchmarks ALWAYS run offline. Lower
                               quality (bag-of-hashed-tokens), but reproducible.

"http" is an explicit remote embeddings backend (`POST {base}/v1/embeddings`).
It is opt-in and is not part of auto-detect. Compatible servers include TEI,
LiteLLM, and other hosts that speak that request shape. Each call sends
`input` as a string; if the server rejects that shape with 400 or 422, the
same text is retried once as a one-item array.

The returned callable maps a (query, content) pair to a similarity in [0, 1]
(cosine similarity rescaled from [-1, 1]). Embeddings are cached per text.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from typing import Callable, Optional


def _http_embeddings_url(base: str) -> str:
    base = base.rstrip("/")
    if base.endswith("/v1/embeddings"):
        return base
    if base.endswith("/v1"):
        return f"{base}/embeddings"
    return f"{base}/v1/embeddings"


def _post_json(url: str, payload: dict, headers: dict[str, str] | None = None) -> dict:
    body = json.dumps(payload).encode()
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    last_err: Exception | None = None
    for attempt in range(5):
        req = urllib.request.Request(url, data=body, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503) and attempt < 4:
                time.sleep(2 ** attempt)
                continue
            raise
    raise last_err  # type: ignore[misc]


def _http_embedding_vector(data: dict) -> list[float]:
    rows = data.get("data") or []
    row = None
    for item in rows:
        if isinstance(item, dict) and item.get("index") == 0:
            row = item
            break
    if row is None and rows and isinstance(rows[0], dict):
        row = rows[0]
    if row is None or "embedding" not in row:
        raise ValueError("http embeddings response missing data[0].embedding")
    return [float(x) for x in row["embedding"]]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbeddingSimilarity:
    """Callable (query, content) -> similarity in [0, 1] backed by embeddings."""

    def __init__(
        self,
        backend: Optional[str] = None,
        model: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        embed_base_url: Optional[str] = None,
        embed_api_key: Optional[str] = None,
        embed_headers: Optional[dict[str, str]] = None,
        dim: int = 256,
        verbose: bool = False,
    ):
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.embed_base_url = embed_base_url.rstrip("/") if embed_base_url else None
        key = (embed_api_key or "").strip()
        self.embed_api_key = key or None
        self.embed_headers = dict(embed_headers) if embed_headers else {}
        self.dim = dim
        self.verbose = verbose
        self._cache: dict[str, list[float]] = {}
        self._embed_fn: Callable[[str], list[float]]

        # Try backends in order; a backend counts as usable only if it can
        # actually produce an embedding (a running Ollama daemon with no embed
        # model pulled, for example, must NOT win — it 404s on first use).
        candidates = [backend] if backend else [
            "fastembed", "sentence-transformers", "ollama", "hashing"]
        errors = []
        user_model = model
        for cand in candidates:
            try:
                self.model = user_model   # reset per attempt; don't leak labels
                fn = self._make_backend(cand)
                _ = fn("voltmem backend probe")   # trial embed; raises if broken
                self.backend = cand
                self._embed_fn = fn
                if self.verbose:
                    print(f"[EmbeddingSimilarity] using backend={cand} "
                          f"model={self.model}")
                return
            except Exception as e:                 # noqa: BLE001
                errors.append(f"{cand}: {type(e).__name__}: {e}")
                if self.verbose:
                    print(f"[EmbeddingSimilarity] backend {cand} unavailable "
                          f"({type(e).__name__})")
        # hashing never fails, so we only get here if an explicit backend was bad
        raise RuntimeError("No usable embedding backend. Tried:\n  " +
                           "\n  ".join(errors))

    def _make_backend(self, backend: str) -> Callable[[str], list[float]]:
        if backend == "fastembed":
            from fastembed import TextEmbedding
            model_name = self.model or "sentence-transformers/all-MiniLM-L6-v2"
            embedder = TextEmbedding(model_name=model_name)
            self.model = model_name

            def embed(text: str) -> list[float]:
                vec = next(embedder.embed([text]))
                return [float(x) for x in vec]

            return embed

        if backend == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            model_name = self.model or "all-MiniLM-L6-v2"
            st = SentenceTransformer(model_name)
            self.model = model_name

            def embed(text: str) -> list[float]:
                return [float(x) for x in st.encode(text, normalize_embeddings=False)]

            return embed

        if backend == "ollama":
            model_name = self.model or "nomic-embed-text"
            self.model = model_name
            url = f"{self.ollama_url}/api/embeddings"

            def embed(text: str) -> list[float]:
                data = _post_json(url, {"model": model_name, "prompt": text})
                return [float(x) for x in data["embedding"]]

            return embed

        if backend == "http":
            if not self.embed_base_url:
                raise ValueError("http backend requires embed_base_url")
            if not self.model:
                raise ValueError("http backend requires model")
            model_name = self.model
            url = _http_embeddings_url(self.embed_base_url)
            headers = dict(self.embed_headers)
            if self.embed_api_key:
                headers["Authorization"] = f"Bearer {self.embed_api_key}"

            prefer_array = False

            def embed(text: str) -> list[float]:
                nonlocal prefer_array
                hdrs = headers or None

                def post(as_array: bool) -> dict:
                    payload_input: str | list[str] = [text] if as_array else text
                    return _post_json(
                        url,
                        {"model": model_name, "input": payload_input},
                        headers=hdrs,
                    )

                if prefer_array:
                    return _http_embedding_vector(post(True))
                try:
                    return _http_embedding_vector(post(False))
                except urllib.error.HTTPError as exc:
                    if exc.code not in (400, 422):
                        raise
                    vec = _http_embedding_vector(post(True))
                    prefer_array = True
                    return vec

            return embed

        if backend != "hashing":
            raise ValueError(f"Unknown embedding backend {backend!r}")

        # ── hashing fallback ──────────────────────────────────────────────────
        self.model = self.model or f"hashing-{self.dim}"

        def embed(text: str) -> list[float]:
            vec = [0.0] * self.dim
            tokens = text.lower().split()
            for tok in tokens:
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 8) & 1 else -1.0
                vec[idx] += sign
            return vec

        return embed

    # ── public API ────────────────────────────────────────────────────────────
    def embed(self, text: str) -> list[float]:
        if text not in self._cache:
            self._cache[text] = self._embed_fn(text)
        return self._cache[text]

    def __call__(self, query: str, content: str) -> float:
        if not query or not content:
            return 0.0
        cos = _cosine(self.embed(query), self.embed(content))
        # Return clamped raw cosine. We deliberately do NOT rescale [-1,1]->[0,1]:
        # that compresses the dynamic range and collapses the gap between
        # "related" and "unrelated" (which breaks similarity thresholds used by
        # remember()). Clamping negatives to 0 is fine for retrieval and matching.
        return max(0.0, min(1.0, cos))
