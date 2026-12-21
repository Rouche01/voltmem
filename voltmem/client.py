"""
Product-facing API — Mem0-shaped surface over MemoryLayer.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Optional, Union
import time

from .classifiers import (
    Classifier,
    ClassifierInput,
    resolve_classifier,
)
from .domains import DomainRegistry
from .embeddings import EmbeddingSimilarity
from .extract import (
    FactExtractor,
    HeuristicFactExtractor,
    LLMFactExtractor,
)
from .memory import MemoryLayer, RetrieveResult, WriteResult
from .verify import HttpLLMLinkVerifier

Message = dict[str, str]
AddInput = Union[str, Message, list[Message]]
FactExtractorInput = str | FactExtractor


def resolve_fact_extractor(
    fact_extractor: FactExtractorInput | None,
    *,
    llm_extract: bool = False,
    classifier: Classifier | None = None,
    ollama_url: str = "http://localhost:11434",
    llm_model: str = "qwen2.5-coder:14b",
) -> FactExtractor:
    if fact_extractor is not None and not isinstance(fact_extractor, str):
        return fact_extractor

    name = fact_extractor
    if name is None and llm_extract:
        name = "llm"
    if name is None or name == "heuristic":
        return HeuristicFactExtractor(classifier)  # type: ignore[arg-type]
    if name in ("llm", "ollama"):
        return LLMFactExtractor(model=llm_model, ollama_url=ollama_url)
    raise ValueError(
        f"unknown fact_extractor {name!r}; use 'heuristic', 'llm', or a FactExtractor instance"
    )


def _resolve_embed_backend(embed_backend: str | None) -> str | None:
    raw = embed_backend
    if raw is None:
        raw = os.environ.get("VOLTMEM_EMBED_BACKEND")
    if raw is None:
        return None
    name = raw.strip().lower()
    if not name or name == "auto":
        return None
    return name


def _resolve_embed_model(embed_model: str | None) -> str | None:
    raw = embed_model
    if raw is None:
        raw = os.environ.get("VOLTMEM_EMBED_MODEL")
    if raw is None:
        return None
    name = raw.strip()
    return name or None


def _resolve_embed_base_url(embed_base_url: str | None) -> str | None:
    raw = embed_base_url
    if raw is None:
        raw = os.environ.get("VOLTMEM_EMBED_BASE_URL")
    if raw is None:
        return None
    name = raw.strip()
    return name or None


def _resolve_embed_api_key(embed_api_key: str | None) -> str | None:
    raw = embed_api_key
    if raw is None:
        raw = os.environ.get("VOLTMEM_EMBED_API_KEY")
    if raw is None:
        return None
    name = raw.strip()
    return name or None


def _resolve_verify_backend(verify_backend: str | None) -> str | None:
    raw = verify_backend
    if raw is None:
        raw = os.environ.get("VOLTMEM_VERIFY_BACKEND")
    if raw is None:
        return None
    name = raw.strip().lower()
    if not name or name in ("auto", "ollama"):
        return None
    if name == "http":
        return "http"
    raise ValueError(
        f"unknown verify backend {name!r}; use 'auto', 'ollama', or 'http'"
    )


def _resolve_verify_model(verify_model: str | None) -> str | None:
    raw = verify_model
    if raw is None:
        raw = os.environ.get("VOLTMEM_VERIFY_MODEL")
    if raw is None:
        return None
    name = raw.strip()
    return name or None


def _resolve_verify_base_url(verify_base_url: str | None) -> str | None:
    raw = verify_base_url
    if raw is None:
        raw = os.environ.get("VOLTMEM_VERIFY_BASE_URL")
    if raw is None:
        return None
    name = raw.strip()
    return name or None


def _resolve_verify_api_key(verify_api_key: str | None) -> str | None:
    raw = verify_api_key
    if raw is None:
        raw = os.environ.get("VOLTMEM_VERIFY_API_KEY")
    if raw is None:
        return None
    name = raw.strip()
    return name or None


def create_memory(
    db_path: str | Path = "voltmem.db",
    user_id: str = "default",
    *,
    embeddings: bool = True,
    verbose: bool = False,
    classifier: ClassifierInput | None = "heuristic",
    fact_extractor: FactExtractorInput | None = "heuristic",
    domains: DomainRegistry | None = None,
    llm_extract: bool = False,
    llm_domain: bool = False,
    vector_index: str = "auto",
    auto_discover: bool = False,
    ollama_url: str = "http://localhost:11434",
    llm_model: str = "qwen2.5-coder:14b",
    embed_backend: str | None = None,
    embed_model: str | None = None,
    embed_base_url: str | None = None,
    embed_api_key: str | None = None,
    embed_headers: dict[str, str] | None = None,
    verify_backend: str | None = None,
    verify_model: str | None = None,
    verify_base_url: str | None = None,
    verify_api_key: str | None = None,
    **kwargs: Any,
) -> "Memory":
    """Create a production-ready memory instance with sensible defaults.

    Auto-detects an embedding backend when ``embeddings=True``
    (fastembed → sentence-transformers → Ollama → offline hashing fallback).
    ``embed_backend="auto"`` or unset keeps that order.
    ``VOLTMEM_EMBED_BACKEND``, ``VOLTMEM_EMBED_MODEL``,
    ``VOLTMEM_EMBED_BASE_URL``, and ``VOLTMEM_EMBED_API_KEY`` apply when the
    matching arguments are omitted. ``embed_backend="http"`` uses
    ``POST {base}/v1/embeddings`` and is opt-in; auto-detect does not select it.
    ``VOLTMEM_VERIFY_BACKEND=http`` attaches ``HttpLLMLinkVerifier`` and is
    also opt-in. Unset / ``auto`` / ``ollama`` keep the native Ollama verifier.
    Embed env vars do not select the generate host.

    Parameters
    ----------
    classifier : str, Classifier, or dict
        ``"heuristic"`` (default), ``"llm"``, a :class:`~voltmem.classifiers.Classifier`
        instance, or a dict with ``classify`` / ``mismatch`` callables.
    fact_extractor : str or FactExtractor
        ``"heuristic"`` (default) or ``"llm"`` for message-list fact splitting.
    domains : DomainRegistry, optional
        Custom domain volatility priors (restored when the memory is closed).
    vector_index : str
        ``auto`` (sqlite index when embedder present), ``sqlite``, ``brute``,
        or ``off`` for full-scan retrieval.
    auto_discover : bool
        When True, blend empirical per-domain volatility (from tracked
        confirm/mismatch/audit rates) into scoring. Write-path telemetry via
        ``domain_stats()`` is always recorded regardless of this flag.
    escalation_mode : str
        Forwarded to ``MemoryLayer``. ``"composite"`` (default),
        ``"homeostatic"`` (``"current"`` is an alias), or ``"allostatic"``.
    link_verifier : LinkVerifier, callable, ``"auto"``, or None
        Forwarded to ``MemoryLayer``. ``"auto"`` (the layer default) attaches
        a verifier for sleeptime ``reconcile_twins`` whenever
        ``embeddings=True``. Live ``add()`` / ``remember()`` stay millisecond
        unless ``verify_on_write=True``. Pass ``None`` to keep the threshold
        ladder and skip sleeptime verification. An explicit verifier object
        wins over ``verify_backend`` and the matching env vars.
    verify_on_write : bool
        Forwarded to ``MemoryLayer``. Default off: grey frames insert on
        write and wait for sleeptime. Set ``True`` to ask the verifier on
        ``remember()`` / ``add()``.
    llm_extract : bool
        Deprecated — use ``fact_extractor="llm"``.
    llm_domain : bool
        Deprecated — use ``classifier="llm"``.
    """
    similarity_fn = kwargs.pop("similarity_fn", None)
    if embeddings and similarity_fn is None:
        similarity_fn = EmbeddingSimilarity(
            backend=_resolve_embed_backend(embed_backend),
            model=_resolve_embed_model(embed_model),
            ollama_url=ollama_url,
            embed_base_url=_resolve_embed_base_url(embed_base_url),
            embed_api_key=_resolve_embed_api_key(embed_api_key),
            embed_headers=embed_headers,
            verbose=verbose,
        )

    embed_fn = getattr(similarity_fn, "embed", None)
    relate_threshold = float(kwargs.pop("relate_threshold", 0.55))

    # ``extractor=`` remains supported for backward compatibility.
    legacy_extractor = kwargs.pop("extractor", None)
    if legacy_extractor is not None and classifier == "heuristic":
        resolved_classifier = legacy_extractor
    else:
        resolved_classifier = resolve_classifier(
            classifier,
            llm_domain=llm_domain,
            relate_threshold=relate_threshold,
            ollama_url=ollama_url,
            llm_model=llm_model,
        )

    resolved_fact_extractor = resolve_fact_extractor(
        fact_extractor,
        llm_extract=llm_extract,
        classifier=resolved_classifier,
        ollama_url=ollama_url,
        llm_model=llm_model,
    )

    domain_restore: Callable[[], None] | None = None
    if domains is not None:
        domain_restore = domains.install()

    layer_kwargs = dict(kwargs)
    layer_kwargs["extractor"] = resolved_classifier
    layer_kwargs.setdefault("vector_index", vector_index)
    layer_kwargs.setdefault("embed_fn", embed_fn)
    layer_kwargs.setdefault("relate_threshold", relate_threshold)
    layer_kwargs.setdefault("auto_discover", auto_discover)
    layer_kwargs.setdefault("ollama_url", ollama_url)
    layer_kwargs.setdefault("llm_model", llm_model)

    requested_verifier = layer_kwargs.get("link_verifier", "auto")
    if requested_verifier == "auto":
        backend = _resolve_verify_backend(verify_backend)
        if backend == "http":
            layer_kwargs["link_verifier"] = HttpLLMLinkVerifier(
                model=_resolve_verify_model(verify_model) or "",
                base_url=_resolve_verify_base_url(verify_base_url) or "",
                api_key=_resolve_verify_api_key(verify_api_key),
            )
            # Env/backend HTTP is still sleeptime by default. Passing the
            # object must not flip live writes onto the verifier.
            layer_kwargs.setdefault("verify_on_write", False)

    return Memory(
        user_id=user_id,
        db_path=db_path,
        similarity_fn=similarity_fn,
        fact_extractor=resolved_fact_extractor,
        domain_restore=domain_restore,
        **layer_kwargs,
    )


class Memory:
    """Current-truth memory for LLM agents.

    Familiar ``add`` / ``search`` surface; VoltMem volatility engine underneath.
    Volatile facts update; stable facts resist corruption; stale volatile memories
    rank lower at retrieval.
    """

    def __init__(
        self,
        user_id: str = "default",
        db_path: str | Path = ":memory:",
        *,
        layer: Optional[MemoryLayer] = None,
        similarity_fn: Optional[Callable[[str, str], float]] = None,
        fact_extractor: FactExtractor | None = None,
        domain_restore: Callable[[], None] | None = None,
        **kwargs: Any,
    ):
        self.user_id = user_id
        self._fact_extractor = fact_extractor or HeuristicFactExtractor()
        self._domain_restore = domain_restore
        if layer is not None:
            self._layer = (
                layer if layer.namespace == user_id else layer.for_user(user_id)
            )
            self._owns_layer = False
        else:
            self._layer = MemoryLayer(
                db_path,
                similarity_fn=similarity_fn,
                namespace=user_id,
                **kwargs,
            )
            self._owns_layer = True

    @property
    def layer(self) -> MemoryLayer:
        """Low-level ``MemoryLayer`` for advanced control."""
        return self._layer

    def add(
        self,
        data: AddInput,
        *,
        source: str = "explicit_statement",
        extract: bool | None = None,
        domain: str | None = None,
        event_id: str | None = None,
        modality: str | None = None,
        expires_at: float | None = None,
        ttl_seconds: float | None = None,
    ) -> Union[dict[str, Any], list[dict[str, Any]]]:
        """Store a fact or conversation turn(s).

        Accepts a plain string, one message dict ``{"role": ..., "content": ...}``,
        or a list of message dicts. For message lists, ``extract=True`` (default)
        pulls atomic user facts before storing.

        ``domain``, when set, is the fact kind and skips classification.
        Optional lifecycle fields (``event_id``, ``modality``, ``expires_at``,
        ``ttl_seconds``) apply to plain-string writes.
        """
        expires = expires_at
        if expires is None and ttl_seconds is not None:
            expires = time.time() + ttl_seconds
        forced = domain.strip() if isinstance(domain, str) else None
        if not forced:
            forced = None

        if isinstance(data, str):
            return self._format_write(
                self._layer.remember(
                    data,
                    source=source,
                    domain=forced,
                    event_id=event_id,
                    modality=modality,
                    expires_at=expires,
                )
            )
        if isinstance(data, dict):
            written = self._add_message(data, source=source, domain=forced)
            if written is None:
                return []
            return written
        if isinstance(data, list):
            if not data:
                return []
            do_extract = extract if extract is not None else True
            if do_extract:
                return self._add_extracted_facts(
                    data, source=source, domain=forced)
            out = []
            for msg in data:
                if not isinstance(msg, dict):
                    raise TypeError("each message must be a dict with role/content")
                result = self._add_message(msg, source=source, domain=forced)
                if result is not None:
                    out.append(result)
            return out
        raise TypeError("add() expects str, message dict, or list of message dicts")

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Retrieve current-truth memories ranked by relevance and freshness."""
        result = self._layer.retrieve(
            query, top_k=limit, min_score=min_score)
        return self._format_retrieve(result)

    def get_all(self) -> list[dict[str, Any]]:
        """Return all active memories for this user."""
        return [
            self._format_item(item)
            for item in self._layer._active()
        ]

    def graph(self, *, include_inactive: bool = True) -> dict[str, Any]:
        """Nodes plus supersedes and facet edges for this user.

        Superseded rows are included when ``include_inactive`` is true (the
        default). ``get_all`` and ``search`` stay limited to current truth.

        Facet edges are a star: for each ``event_id`` shared by two or more
        included nodes, the earliest row (then lowest id) is the hub, and
        every other facet is an edge hub → member with ``kind`` ``"facet"``.
        Each superseded row emits one ``kind`` ``"supersedes"`` edge to
        ``superseded_by`` when that target is also in the node set.
        """
        items = self._layer.list_history()
        if not include_inactive:
            items = [item for item in items if item.is_active]
        return _graph_from_items(items)

    def get(self, memory_id: str) -> Optional[dict[str, Any]]:
        """Return one memory by id, or None."""
        info = self._layer.inspect(memory_id)
        if info.get("error"):
            return None
        return info

    def delete(self, memory_id: str) -> bool:
        """Remove a memory by id. Returns True if deleted."""
        item = self._layer._store.get(memory_id)
        if not item or item.namespace != self.user_id:
            return False
        return self._layer.remove(memory_id)

    def clear(self, domain: str | None = None) -> None:
        """Remove memories for this user.

        Pass ``domain`` to clear one kind; omit to clear the whole tenant.
        """
        self._layer.clear(domain=domain)

    def summary(self) -> dict[str, Any]:
        return self._layer.summary()

    def domain_stats(self) -> dict[str, dict]:
        """Per-domain prior-calibration telemetry (audit / mismatch / confirm rates)."""
        return self._layer.domain_stats()

    def add_event(
        self,
        event_id: str,
        facets: list[dict],
        *,
        source: str = "explicit_statement",
    ) -> list[dict[str, Any]]:
        """Store a multi-facet observation as N linked memory items.

        Each facet is a dict with ``content``, ``domain``, and optional
        ``modality`` / ``ttl_seconds`` / ``expires_at`` keys.

        Example::

            mem.add_event("tick-001", facets=[
                {"content": "battery 37%", "domain": "power_state", "modality": "sensor"},
                {"content": "go to dock", "domain": "current_task", "modality": "text"},
            ])
        """
        results = self._layer.add_event(
            event_id=event_id,
            facets=facets,
            source=source,
        )
        return [self._format_write(r) for r in results]

    def get_event(self, event_id: str) -> list[dict[str, Any]]:
        """Retrieve all facets (active and superseded) for an event."""
        items = self._layer.retrieve_by_event(event_id)
        return [self._format_item(item) for item in items]

    def close(self) -> None:
        if self._owns_layer:
            self._layer.close()
        if self._domain_restore is not None:
            self._domain_restore()
            self._domain_restore = None

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ── helpers ───────────────────────────────────────────────────────────────

    def _add_extracted_facts(
        self,
        messages: list[Message],
        *,
        source: str,
        domain: str | None = None,
    ) -> list[dict[str, Any]]:
        facts = self._fact_extractor.extract(messages)
        out: list[dict[str, Any]] = []
        for fact in facts:
            src = fact.source or source
            chosen = domain or fact.domain or None
            if chosen:
                result = self._layer.remember(
                    fact.content, domain=chosen, source=src)
            else:
                result = self._layer.remember(fact.content, source=src)
            out.append(self._format_write(result))
        return out

    def _add_message(
        self, msg: Message, *, source: str, domain: str | None = None,
    ) -> Optional[dict[str, Any]]:
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        if not content:
            return None
        src = source if role == "user" else "assistant_response"
        return self._format_write(
            self._layer.remember(content, source=src, domain=domain)
        )

    @staticmethod
    def _format_write(result: WriteResult) -> dict[str, Any]:
        item = result.item
        return {
            "id": item.id,
            "memory": item.content,
            "action": result.action,
            "domain": item.domain,
            "detail": result.detail,
        }

    @staticmethod
    def _format_item(item: Any) -> dict[str, Any]:
        return {
            "id": item.id,
            "memory": item.content,
            "domain": item.domain,
            "source": item.source,
            "created_at": item.created_at,
            "last_confirmed_at": item.last_confirmed_at,
        }

    @staticmethod
    def _format_graph_node(item: Any) -> dict[str, Any]:
        return {
            "id": item.id,
            "memory": item.content,
            "domain": item.domain,
            "source": item.source,
            "active": item.is_active,
            "superseded_by": item.superseded_by,
            "event_id": item.event_id,
            "created_at": item.created_at,
            "last_confirmed_at": item.last_confirmed_at,
        }

    def _format_retrieve(self, result: RetrieveResult) -> list[dict[str, Any]]:
        out = []
        for item, score in zip(result.items, result.scores):
            row = self._format_item(item)
            row["score"] = round(score, 4)
            out.append(row)
        return out


def _graph_from_items(items: list[Any]) -> dict[str, Any]:
    """Build the graph payload. Facet groups use a star on the earliest node."""
    ordered = sorted(items, key=lambda item: (item.created_at, item.id))
    present = {item.id for item in ordered}
    nodes = [Memory._format_graph_node(item) for item in ordered]
    edges: list[dict[str, Any]] = []
    for item in ordered:
        target = item.superseded_by
        if target and target in present:
            edges.append({
                "source": item.id,
                "target": target,
                "kind": "supersedes",
            })
    by_event: dict[str, list[Any]] = {}
    for item in ordered:
        if not item.event_id:
            continue
        by_event.setdefault(item.event_id, []).append(item)
    for group in by_event.values():
        if len(group) < 2:
            continue
        hub = group[0]
        for member in group[1:]:
            edges.append({
                "source": hub.id,
                "target": member.id,
                "kind": "facet",
            })
    return {"nodes": nodes, "edges": edges}
