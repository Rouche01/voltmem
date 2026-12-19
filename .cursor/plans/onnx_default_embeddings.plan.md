---
name: ONNX / fastembed default embeddings
overview: "Replace PyTorch + sentence-transformers as the default in-image embedder with an ONNX/fastembed-style MiniLM path so :latest stays batteries-included and homeserver-friendly. Keep :slim as hashing. Keep Ollama as an opt-in backend (unchanged API). Generic OpenAI-style HTTP embeddings is a separate follow-up plan."
todos:
  - id: choose-stack
    content: "Locked: fastembed>=0.9.1,<0.11 + ONNX Runtime CPU; default model sentence-transformers/all-MiniLM-L6-v2 (384-d). Do not use FastEmbed's BGE default. Keep sentence-transformers as optional embeddings-torch extra."
    status: completed
  - id: backend-fastembed
    content: "Add EmbeddingSimilarity backend (e.g. fastembed) in voltmem/embeddings.py; auto-detect order: fastembed → sentence-transformers (compat) → ollama → hashing. Verbose probe stays."
    status: completed
  - id: extras-dockerfile
    content: "pyproject embeddings extra → ONNX/fastembed (no Torch). Dockerfile EMBEDDINGS=1 installs that extra; drop CPU Torch install. EMBEDDINGS=0 unchanged (:slim hashing). Multi-arch amd64+arm64 smoke."
    status: completed
  - id: sidecar-env
    content: "Optional VOLTMEM_EMBED_BACKEND=auto|fastembed|sentence-transformers|ollama|hashing and VOLTMEM_EMBED_MODEL; wire create_memory / sidecar app. Default auto prefers fastembed when installed."
    status: completed
  - id: dim-compat
    content: "Document vector dim compatibility; if default model/dim changes, require re-embed or version note. Do not silently mix dims in SqliteVectorIndex."
    status: completed
  - id: keep-torch-out-of-default
    content: "Cross-encoder / heavy ST paths stay optional extras — do not reintroduce Torch into :latest for verifier. Verifier stays Ollama/sleeptime as today."
    status: completed
  - id: docs-tags
    content: "SIDECAR.md + sidecar/README.md + AGENTS.md — :latest = ONNX MiniLM in-image; :slim = hashing; Ollama = opt-in local daemon. No consumer app names."
    status: completed
  - id: tests-ci
    content: "Unit tests for backend selection with mocks; CI image/build path without Torch; optional amd64/arm64 embed probe in publish workflow."
    status: completed
isProject: true
---

# ONNX / fastembed default embeddings

Canonical plan for lighter default embeddings in the VoltMem sidecar. Open with the `voltmem` workspace active.

**Follow-up:** generic HTTP embeddings — [`.cursor/plans/generic_http_embeddings.plan.md`](./generic_http_embeddings.plan.md) (phase 2; do not merge into this PR).

**Parked:** ONNX cross-encoder — [`.cursor/plans/onnx_cross_encoder.plan.md`](./onnx_cross_encoder.plan.md) (optional verifier runtime; do not merge into this PR).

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

## Locked stack

Recorded 2026-12-19 on branch `onnx-default-embeddings`.

| Decision | Lock |
|---|---|
| Stack | **`fastembed` + ONNX Runtime CPU**. CPU package is `fastembed`; do not install `fastembed-gpu`. |
| Package pin | **`fastembed>=0.9.1,<0.11`**. 0.9.1 keeps library `requires-python >=3.10`; 0.10.0 requires Python `>=3.11`. |
| Default model | **`sentence-transformers/all-MiniLM-L6-v2`**, **384-d**, Apache-2.0, ~0.09 GB ONNX (`Qdrant/all-MiniLM-L6-v2-onnx`). |
| Must pass model name | FastEmbed’s own default is `BAAI/bge-small-en-v1.5`. VoltMem must set MiniLM explicitly. BGE is also 384-d but a different vector space. |
| Extra layout | `embeddings` → FastEmbed (no Torch). Keep `sentence-transformers` as optional **`embeddings-torch`** for experiments and the compat backend. |
| Cache | First load downloads model files. Sidecar sets a persistent **`FASTEMBED_CACHE_PATH`** (bake or persist MiniLM; do not rely on the temp-dir default). |
| Python / platforms | CI 3.11/3.12 and Docker 3.12 are in range. ONNX Runtime wheels exist for linux amd64/arm64 and macOS arm64. |

Existing DBs stay on MiniLM-L6-v2 / 384-d. A later model swap still requires a re-embed even when dim is unchanged.

Local MiniLM probe (2026-12-19): sentence-transformers vs FastEmbed same-text cosine was **1.000000** on five sample strings; pairwise scores matched. Existing 384-d MiniLM indexes can keep working across the runtime swap.

## Design notes

### Runtime vs model

- **MiniLM** = the embed model (recipe).
- **PyTorch** = full ML framework (overkill for a pinned sidecar model).
- **ONNX Runtime / fastembed** = compact inference for a shipped ONNX embedder.

ONNX runs models exported as ONNX (supported ops) — not “any arbitrary checkpoint” without conversion. fastembed is a curated catalog; expose `VOLTMEM_EMBED_MODEL` within what the stack supports. Self-hosters can prefer another listed/ONNX embed model; **dim must match** stored vectors or they re-embed.

### Backend order (library)

Today: `sentence-transformers` → `ollama` → `hashing`.

Target `auto`:

1. `fastembed` when installed  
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

1. ~~Research pin~~ — locked above. MiniLM cosine probe passed.  
2. ~~`voltmem/embeddings.py`~~ — FastEmbed backend + auto-detect order landed. Env/ctor wiring is the sidecar-env item.  
3. ~~`create_memory` / sidecar~~ — `VOLTMEM_EMBED_BACKEND` / `VOLTMEM_EMBED_MODEL` wired; sidecar also reads `VOLTMEM_OLLAMA_URL`.  
4. ~~`pyproject.toml`~~ — `embeddings` is FastEmbed; `embeddings-torch` keeps sentence-transformers.  
5. ~~`Dockerfile`~~ — `EMBEDDINGS=1` installs FastEmbed, bakes MiniLM into `/opt/fastembed_cache`, and asserts Torch is absent.
6. ~~Docs + AGENTS.md image table.~~
7. ~~Tests + publish smoke.~~

## Success criteria

- [x] `:latest` image has **no** PyTorch dependency and still embeds with a MiniLM-class ONNX/fastembed model  
- [x] Steady RAM for embed path clearly below current Torch `:latest` on a small host (document measured ballpark)  
- [x] `:slim` still builds without embed deps and uses hashing  
- [x] Ollama backend still works when daemon + embed model are up  
- [x] Existing DBs with same dim keep working; dim change is documented / gated  
- [x] Docs describe three tiers without naming consumer apps  
- [x] Phase 2 HTTP plan remains separate

## Decisions locked

- Package: **fastembed** (not raw onnxruntime + a hand-exported MiniLM).  
- Default model: **`sentence-transformers/all-MiniLM-L6-v2`**, 384-d.  
- `sentence-transformers` remains optional extra **`embeddings-torch`**; CI default uses FastEmbed.

## Measured ballpark (2026-12-19, this Mac, linux/arm64 Docker)

Ollama: local daemon with `nomic-embed-text`. Library, `create_memory`, sidecar pool, and a container using `VOLTMEM_OLLAMA_URL=http://host.docker.internal:11434` all returned 768-d vectors.

Host process RSS after load + one embed:

| Backend | RSS |
|---|---|
| hashing | 26 MB |
| FastEmbed MiniLM | 249 MB |
| sentence-transformers MiniLM | 515 MB |

Sidecar container RSS after `/health` + one embed:

| Image | RSS | Image size |
|---|---|---|
| ONNX `:latest` equivalent (`voltmem-sidecar:ci`) | 198 MiB | 734 MB |
| slim | 37 MiB | 287 MB |
| Torch baseline rebuilt from `main` | 375 MiB | 2.00 GB |

ONNX sidecar RAM is about half the Torch baseline on this host. This is a local ballpark, not a 7 GiB homeserver certification.
