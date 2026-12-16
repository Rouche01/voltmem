---
name: ONNX / fastembed default embeddings
overview: "Replace PyTorch + sentence-transformers as the default in-image embedder with an ONNX/fastembed-style MiniLM path so :latest stays batteries-included and homeserver-friendly. Keep :slim as hashing. Keep Ollama as an opt-in backend (unchanged API). Generic OpenAI-style HTTP embeddings is a separate follow-up plan."
todos:
  - id: choose-stack
    content: "Pick concrete stack (e.g. fastembed + ONNX Runtime) and pin default model (prefer same family/dim as all-MiniLM-L6-v2 / 384-d unless migration story is explicit)."
    status: pending
  - id: backend-fastembed
    content: "Add EmbeddingSimilarity backend (e.g. fastembed) in voltmem/embeddings.py; auto-detect order: fastembed → sentence-transformers (compat) → ollama → hashing. Verbose probe stays."
    status: pending
  - id: extras-dockerfile
    content: "pyproject embeddings extra → ONNX/fastembed (no Torch). Dockerfile EMBEDDINGS=1 installs that extra; drop CPU Torch install. EMBEDDINGS=0 unchanged (:slim hashing). Multi-arch amd64+arm64 smoke."
    status: pending
  - id: sidecar-env
    content: "Optional VOLTMEM_EMBED_BACKEND=auto|fastembed|sentence-transformers|ollama|hashing and VOLTMEM_EMBED_MODEL; wire create_memory / sidecar app. Default auto prefers fastembed when installed."
    status: pending
  - id: dim-compat
    content: "Document vector dim compatibility; if default model/dim changes, require re-embed or version note. Do not silently mix dims in SqliteVectorIndex."
    status: pending
  - id: keep-torch-out-of-default
    content: "Cross-encoder / heavy ST paths stay optional extras — do not reintroduce Torch into :latest for verifier. Verifier stays Ollama/sleeptime as today."
    status: pending
  - id: docs-tags
    content: "SIDECAR.md + sidecar/README.md + AGENTS.md — :latest = ONNX MiniLM in-image; :slim = hashing; Ollama = opt-in local daemon. No consumer app names."
    status: pending
  - id: tests-ci
    content: "Unit tests for backend selection with mocks; CI image/build path without Torch; optional amd64/arm64 embed probe in publish workflow."
    status: pending
isProject: true
---

# ONNX / fastembed default embeddings

Canonical plan for lighter default embeddings in the VoltMem sidecar. Open with the `voltmem` workspace active.

**Follow-up:** generic HTTP embeddings — [`.cursor/plans/generic_http_embeddings.plan.md`](./generic_http_embeddings.plan.md) (phase 2; do not merge into this PR).

**Related (done):** [`.cursor/plans/sidecar_image_variants.plan.md`](./sidecar_image_variants.plan.md) — `:latest` vs `:slim` packaging.

## Problem

`:latest` installs **sentence-transformers + CPU PyTorch**. MiniLM itself is small; **Torch is the RAM/image cost** (~1 GiB class on a 7 GiB homeserver). Operators who want paraphrase search should not need a full ML training framework in the sidecar, and should not be forced to run Ollama.

## Goal

| Mode | Embedder | Audience |
|---|---|---|
| `:latest` (default) | **ONNX / fastembed MiniLM** in-image | Most users — one `docker pull`, real semantic search |
| `:slim` | hashing | Minimal RAM; queries share tokens with stored text |
| Opt-in | **Ollama** (`/api/embeddings`) | Self-hosters who already run Ollama; swap embed model name there |

Same product job as today: text → vectors → VoltMem ranking. **Swap the inference runtime**, not the idea of MiniLM-style embeddings.

## Non-goals (this plan)

| Out | Why |
|---|---|
| Generic OpenAI-style HTTP embeddings | Separate plan (phase 2) |
| Requiring Ollama for `:latest` | Batteries-included default stays in-image |
| Packing Ollama into the VoltMem image | Sibling/host daemon only |
| Shipping vLLM / chat LLM serving | Wrong tool for embeddings |
| Changing hashing scorer behavior for `:slim` | Already correct |
| Silently changing vector dimensionality | Breaks existing SQLite indexes |

## Design notes

### Runtime vs model

- **MiniLM** = the embed model (recipe).
- **PyTorch** = full ML framework (overkill for a pinned sidecar model).
- **ONNX Runtime / fastembed** = compact inference for a shipped ONNX embedder.

ONNX runs models exported as ONNX (supported ops) — not “any arbitrary checkpoint” without conversion. fastembed is a curated catalog; expose `VOLTMEM_EMBED_MODEL` within what the stack supports. Self-hosters can prefer another listed/ONNX embed model; **dim must match** stored vectors or they re-embed.

### Backend order (library)

Today: `sentence-transformers` → `ollama` → `hashing`.

Target `auto`:

1. `fastembed` (or chosen ONNX stack) when installed  
2. `sentence-transformers` if still installed (compat / extras)  
3. `ollama` when daemon + model respond to probe  
4. `hashing` always  

Ollama path stays **Ollama-shaped** (`POST …/api/embeddings`, `{ model, prompt }`). Users can point `ollama_url` at their daemon and change embed **model name**; not arbitrary HTTP APIs until phase 2.

### Sidecar / Docker

- `EMBEDDINGS=1` → install ONNX/fastembed extra; **no** `pip install torch` from CPU index.  
- `EMBEDDINGS=0` → unchanged slim.  
- Tags: `:latest` / `:VERSION` = ONNX full; `:slim` / `:VERSION-slim` = hashing.  
- Verify **linux/amd64** and **linux/arm64**.

### Cross-encoder / verifier

Do not pull Torch back into `:latest` for `CrossEncoderVerifier`. Keep sleeptime / Ollama verifier story as today.

## Implementation sketch

1. Research pin: package versions, default model id, embedding dim, license/cache behavior on first start.  
2. `voltmem/embeddings.py` — new backend + probe; env/ctor for backend + model.  
3. `create_memory` / sidecar — plumb env (`VOLTMEM_EMBED_BACKEND`, `VOLTMEM_EMBED_MODEL`, existing `ollama_url` if exposed).  
4. `pyproject.toml` — `embeddings` extra without Torch; optional `embeddings-torch` for legacy.  
5. `Dockerfile` — remove Torch layer for `EMBEDDINGS=1`.  
6. Docs + AGENTS.md image table.  
7. Tests + publish smoke.

## Success criteria

- [ ] `:latest` image has **no** PyTorch dependency and still embeds with a MiniLM-class ONNX/fastembed model  
- [ ] Steady RAM for embed path clearly below current Torch `:latest` on a small host (document measured ballpark)  
- [ ] `:slim` still builds without embed deps and uses hashing  
- [ ] Ollama backend still works when daemon + embed model are up  
- [ ] Existing DBs with same dim keep working; dim change is documented / gated  
- [ ] Docs describe three tiers without naming consumer apps  
- [ ] Phase 2 HTTP plan remains separate

## Decisions to lock in implementation

- Exact package (fastembed vs raw onnxruntime + exported MiniLM).  
- Default model id and dim (match current MiniLM-L6-v2 if possible).  
- Whether `sentence-transformers` remains an optional extra or is dropped from CI default.
