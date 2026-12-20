---
name: Generic HTTP embeddings backend
overview: "Phase 2 after ONNX default embeddings. Add an OpenAI-compatible HTTP embeddings backend so self-hosters can point VoltMem at TEI, LiteLLM, gateways, or cloud APIs—not only Ollama’s /api/embeddings. Keep Ollama as a convenience preset. Do not block the ONNX in-image default on this work."
todos:
  - id: after-onnx
    content: "Start only after onnx_default_embeddings plan has landed (or is intentionally deferred). Do not combine Torch removal and HTTP backend in one PR."
    status: completed
  - id: openai-compat-backend
    content: "EmbeddingSimilarity backend http: POST {base}/v1/embeddings with { model, input }; parse data[0].embedding; retries on 429/5xx like ollama path."
    status: completed
  - id: auth-config
    content: "Support base_url, api_key (Authorization Bearer), optional extra headers; empty key for local unauthenticated TEI."
    status: completed
  - id: auto-order-env
    content: "Plumb VOLTMEM_EMBED_BACKEND=http|ollama|fastembed|… VOLTMEM_EMBED_BASE_URL VOLTMEM_EMBED_API_KEY VOLTMEM_EMBED_MODEL into sidecar + create_memory. Document ollama vs http."
    status: completed
  - id: keep-ollama
    content: "Retain native ollama backend (or thin wrapper). Document that some Ollama builds expose OpenAI-compatible routes—either URL works if configured correctly."
    status: completed
  - id: dim-warnings
    content: "Document dim mismatch risk when swapping remote models; probe embed once at startup; fail loud if configured backend cannot embed."
    status: completed
  - id: docs-examples
    content: "SIDECAR.md — examples for local TEI, LiteLLM, OpenAI-compatible proxy; security note (do not expose API key on /ui)."
    status: completed
  - id: tests
    content: "Mock HTTP embeddings server tests; sidecar env integration with VOLTMEM_EMBEDDINGS=1 and backend=http."
    status: completed
isProject: true
---

# Generic HTTP embeddings backend

Phase **2** plan. Open with the `voltmem` workspace active.

**Prerequisite / sibling:** [`.cursor/plans/onnx_default_embeddings.plan.md`](./onnx_default_embeddings.plan.md) — in-image ONNX/fastembed default; do this **after** (or explicitly defer ONNX, but do not conflate PRs).

**Parked sibling:** [`.cursor/plans/onnx_cross_encoder.plan.md`](./onnx_cross_encoder.plan.md) — optional FastEmbed cross-encoder + linking retest. Do not mix into this HTTP plan.

## Problem

The Ollama embeddings path is already “call HTTP,” but hard-coded to Ollama’s API:

```http
POST {ollama_url}/api/embeddings
{ "model": "…", "prompt": "…" }
```

Self-hosters can:

- Point at **their** Ollama and change the **Ollama embed model name**

They cannot (without new code) point the same backend at:

- Hugging Face **TEI**
- LiteLLM / OpenAI-compatible proxies
- Cloud embedding APIs that speak `/v1/embeddings`

Those almost all use the **OpenAI embeddings** shape:

```http
POST {base}/v1/embeddings
{ "model": "…", "input": "…" }   # or input: ["…"]
```

## Goal

One **generic HTTP embeddings backend** named `http` so “bring your own self-hosted embed service” is first-class. Keep **Ollama** as a convenience preset for people who already run it. The wire format is `/v1/embeddings`; the public name stays provider-neutral.

Default in-image story remains **ONNX/fastembed** (phase 1) or current Torch until phase 1 lands — **HTTP is opt-in**, never required.

## Non-goals

| Out | Why |
|---|---|
| Replacing ONNX default with remote-only | Offline / single-container DX |
| Removing Ollama backend | Still the common local daemon |
| Full multi-provider SDK zoo | One OpenAI-compatible client covers most hosts |
| Batching / async redesign of MemoryLayer | Keep sync probe + cache as today unless needed |
| Packing TEI or Ollama into the VoltMem image | Sibling services only |

## Design

### Config surface (sidecar env)

| Variable | Role |
|---|---|
| `VOLTMEM_EMBED_BACKEND` | `auto` \| `fastembed` \| `ollama` \| `http` \| `hashing` \| … |
| `VOLTMEM_EMBED_BASE_URL` | e.g. `http://tei:80` or `https://api.openai.com` |
| `VOLTMEM_EMBED_API_KEY` | Optional Bearer token |
| `VOLTMEM_EMBED_MODEL` | Model id the server expects |
| Existing Ollama knobs | `ollama_url` / model for native backend |

### Library

Extend `EmbeddingSimilarity` in [`voltmem/embeddings.py`](../../voltmem/embeddings.py):

- New `_make_backend("http")` using stdlib `urllib` (keep core free of required deps) or optional `httpx` only in sidecar if preferred — prefer **stdlib** in core to match Ollama path.
- Probe with a trial embed at init (same as today).
- Cache per text unchanged.

### Dim / migration

Swapping remote models with different dimensions breaks `SqliteVectorIndex`. Startup should embed a probe string and, if an index exists with a known dim, **fail or warn** clearly. Docs: re-embed or new DB when changing model family.

### Security

- Sidecar `/ui` stays unauthenticated for the page; never put embed API keys in the browser.
- Document loopback / Tailscale-only bind for open TEI endpoints.

## Sequencing

```text
Phase 1  ONNX/fastembed in :latest   ← onnx_default_embeddings.plan.md
Phase 2  OpenAI-compatible HTTP      ← this plan
```

Ollama remains available in both phases.

## Success criteria

- [x] `VOLTMEM_EMBED_BACKEND=http` + base URL + model successfully embeds via `/v1/embeddings`
- [x] Works against a mock server and at least one documented self-hosted example (TEI or LiteLLM)
- [x] Native `ollama` backend still passes probe tests
- [x] Misconfigured remote fails at startup probe, not on first user search
- [x] Docs cover Ollama vs OpenAI-compatible clearly
- [x] No Torch reintroduced; no requirement to run a remote embedder for `:latest`

## Decisions to lock in implementation

- Backend name: locked as `http` (provider-neutral). Wire format remains `/v1/embeddings`.
- Ollama OpenAI-compat port: documented as optional `http`; native daemon stays `ollama`.  
- Batch `input: string[]` support now vs later: send a string first; on 400/422 retry the same text as a one-item array. MemoryLayer batching stays later.
