---
name: Generic HTTP link verifier
overview: "Parked follow-up after the ONNX cross-encoder plan. Document the current no-Ollama contract, then add an opt-in HTTP generate backend so auto-linking can use a reachable chat host besides native Ollama. Keep Ollama as the default verifier. Keep the cross-encoder opt-in. A substitute model is untrusted until it is scored on the held-out 56."
todos:
  - id: after-ce
    content: "Start only after onnx_cross_encoder remaining items land (keep-torch-out, docs-tests). Do not mix this with the cross-encoder packaging work."
    status: completed
  - id: docs-current-contract
    content: "Document today's contract first: :latest embeds, searches, and writes without Ollama; twins stay; Python can inject a verifier; sidecar auto-linking is Ollama-only; VOLTMEM_OLLAMA_URL must be reachable from the container."
    status: completed
  - id: lock-http-shape
    content: "Lock backend name http, env names, chat-completions wire shape, auth, and failure=keep-both. Do not name the backend after a vendor. Do not reuse VOLTMEM_EMBED_* for generate."
    status: completed
  - id: http-verifier
    content: "Add an opt-in HTTP LLM verifier that posts VERIFY_SYSTEM + VERIFY_PROMPT and parses the existing JSON verdict. Keep native Ollama on /api/generate. Stdlib urllib in core."
    status: completed
  - id: keep-ollama-default
    content: "Auto link_verifier stays native Ollama LLMLinkVerifier. HTTP is never selected by auto. Cross-encoder stays opt-in. Failure still keep-both."
    status: completed
  - id: sidecar-env
    content: "Plumb explicit verify backend/model/base URL/API key into create_memory and sidecar MemoryPool. Forward VOLTMEM_OLLAMA_URL into reconcile_twins_default fallback. Do not pack a chat model into either image."
    status: completed
  - id: model-eval-gate
    content: "Score any recommended substitute on the frozen held-out 56 with experiments/llm_verify_eval.py. Do not retune the prompt on held-out. Record must-link, false merges, and total."
    status: completed
  - id: docs-examples
    content: "SIDECAR.md + sidecar/README.md + README if the public API table changes. Examples for a local /v1/chat/completions host, a LiteLLM-style proxy, and Ollama's compatible chat route as http. Keep API keys off /ui."
    status: completed
  - id: tests
    content: "Mock HTTP chat server tests; sidecar env integration; native Ollama verifier still used by auto; HTTP failure keeps both; CI stays dependency-free and Torch-free."
    status: completed
isProject: true
---

# Generic HTTP link verifier

Parked follow-up. Open with the `voltmem` workspace active.

**Prerequisite landed:** [`.cursor/plans/onnx_cross_encoder.plan.md`](./onnx_cross_encoder.plan.md) (`keep-torch-out`, `docs-tests`) is on `main` as `0.8.0`. This work is on branch `generic-http-link-verifier`.

**Siblings:** [`.cursor/plans/generic_http_embeddings.plan.md`](./generic_http_embeddings.plan.md) already shipped opt-in HTTP embeddings. This plan is the generate/verifier counterpart. Do not reuse the embeddings env vars or mix the two hosts.

**Parked follow-up:** [`.cursor/plans/link_identity_trap.plan.md`](./link_identity_trap.plan.md). Live 14B and Claude Sonnet 5.5 both merge the held-out Dana/Miguel trap. Do not mix that linking decision into the remaining HTTP docs or tests.

## Problem

Default embeddings no longer need Ollama. Auto-linking still does.

`resolve_link_verifier("auto")` attaches `LLMLinkVerifier`, which posts to native Ollama:

```http
POST {ollama_url}/api/generate
{ "model": "qwen2.5-coder:14b", "prompt": "…", "system": "…", "format": "json" }
```

`:latest` does not pack Ollama. A container with no reachable daemon still starts, embeds with FastEmbed, searches, and writes. Live `remember()` / `add()` stay heuristic. Grey frames insert as twins. Sleeptime `reconcile_twins` asks the verifier; an unreachable model returns keep-both, so twins accumulate and nothing is cosine-merged.

Python callers can already pass a custom `link_verifier`. Sidecar callers cannot. There is no env var for another generate host. HTTP embeddings only change the embedder.

`experiments/llm_verify_eval.py` can already call a hosted chat API for Battery H. That path is experiment-only and vendor-named. The library and sidecar do not expose it.

Docs currently cover Ollama embeddings, sleeptime 14B, and `VOLTMEM_OLLAMA_URL`. They do not yet spell out the no-Ollama container case as an operator contract.

## Goal

| Mode | Pair checker | Audience |
|---|---|---|
| Default | Native Ollama `qwen2.5-coder:14b` at sleeptime | Shipped product |
| Opt-in HTTP | `/v1/chat/completions` host | Container or proxy without a native Ollama daemon |
| Opt-in local | Fitted `CrossEncoderVerifier` | Cheap ONNX checker; still not the default |
| Failure | Keep both | Duplicate is recoverable; false merge is not |

Same product job as today: embeddings recall, a second stage decides same-fact. Add a documented way to point that second stage at a reachable chat host. Do not change the default.

## Non-goals

| Out | Why |
|---|---|
| Making HTTP generate the auto default | `:latest` must keep working with no remote LLM |
| Making the MiniLM cross-encoder the default | Linking retest still inverted ranking; LLM had 0 false merges |
| Auto fallthrough from missing Ollama to HTTP or CE | Same rule as embeddings `http`: explicit only |
| Reusing `VOLTMEM_EMBED_BASE_URL` / `VOLTMEM_EMBED_MODEL` | Embed host and generate host are different services |
| Vendor-named backend (`openai`, etc.) | Same lesson as HTTP embeddings: public name stays `http` |
| HTTP LLM extract, classify, or consolidate summarizer | Separate Ollama `/api/generate` surfaces; this plan is auto-linking only |
| Packing Ollama, a chat model, or the CE into either image | Sibling services only |
| Tuning `VERIFY_PROMPT` on held-out pairs | Held-out 56 stays frozen |
| Changing keep-both on verifier failure | False merge is worse than a missed link |

## Current facts

Rechecked 2026-12-21 on branch `generic-http-link-verifier` from `main` at `427dbf5` (`0.8.0`).

| Fact | Note |
|---|---|
| Auto verifier | `LLMLinkVerifier`, model `qwen2.5-coder:14b`, native `/api/generate` |
| Live writes | Heuristic. `verify_on_write` default false. Sleeptime `reconcile_twins` |
| Sidecar URL | `create_memory()` forwards `ollama_url` / `llm_model` to the layer verifier. Opt-in `VOLTMEM_VERIFY_*` attaches `HttpLLMLinkVerifier`. |
| Slim fallback | `reconcile_twins_default` uses `ctx.layer._link_verifier or LLMLinkVerifier(...)`, and that fallback honors `VOLTMEM_OLLAMA_URL`. |
| Python escape hatch | `create_memory(..., link_verifier=...)` already accepts a verifier or callable |
| Experiment HTTP path | `VERIFY_BACKEND=openai` posts to OpenAI. `VERIFY_BACKEND=http` posts the shipped chat-completions body and caches as `{model}-http`. |
| Held-out bar | August native cache: 49/56, 0 false merges. Live 2026-12-21 native and HTTP 14B: 52/56, 1 false merge. Claude Sonnet 5.5: 54/56, 1 false merge. `gpt-4o-mini`: 52/56, 2 false merges. |
| Unsafe substitutes | `qwen2.5:3b` rubber-stamped merges; `qwen2.5:14b` refused updates. Live 14B and Claude both merged the Dana/Miguel trap. No HTTP model is a recommended drop-in. The remaining trap is parked in `link_identity_trap.plan.md`. |
| CE retest | FastEmbed and ST both 17/28 must-link, 3/28 false merges, ranking inverted |

## Design

### Config surface (sidecar env)

Locked 2026-12-21 on branch `generic-http-link-verifier`. Parallel to embeddings, separate host:

| Variable | Role |
|---|---|
| `VOLTMEM_VERIFY_BACKEND` | Unset, empty, `auto`, or `ollama` keep today's native Ollama path. `http` is explicit only. Never inferred from missing Ollama. Any other name is an error. |
| `VOLTMEM_VERIFY_BASE_URL` | Chat host for `http`. Required when backend is `http`. Example: `http://127.0.0.1:4000` |
| `VOLTMEM_VERIFY_MODEL` | Model id the generate host expects. Required when backend is `http`. No silent cloud default. |
| `VOLTMEM_VERIFY_API_KEY` | Optional Bearer token. Empty or unset sends no `Authorization` header. |
| `VOLTMEM_OLLAMA_URL` | Native Ollama daemon for default verifier `/api/generate` and optional native embeddings. HTTP generate does not read this. |
| `VOLTMEM_VERIFY_ON_WRITE` | Unchanged. Still only chooses live vs sleeptime ask. |

Do not overload `VOLTMEM_EMBED_*`. A process may embed with FastEmbed or TEI and verify with a different host. Extra HTTP headers are out of this lock; embeddings keep `embed_headers` as a Python-only extra.

### Library

Keep the `LinkVerifier` protocol: `verify(new, stored, domain) -> bool`.

- Native path stays `LLMLinkVerifier` on `/api/generate`.
- HTTP path is a separate verifier. Public backend name `http`. It posts chat completions; it does not reuse `LLMLinkVerifier`.
- URL join matches embeddings: strip a trailing slash; if the base already ends with `/v1/chat/completions`, use it; if it ends with `/v1`, append `/chat/completions`; otherwise append `/v1/chat/completions`.
- Request body: `{ "model", "temperature": 0, "messages": [ {"role":"system","content": VERIFY_SYSTEM}, {"role":"user","content": VERIFY_PROMPT} ] }`.
- JSON mode: first request also sends `"response_format": {"type": "json_object"}`. On HTTP 400 or 422, retry once without that field and remember the working shape for later calls. Always parse with `parse_verdict`.
- Response text is `choices[0].message.content`. Missing or empty content is a failed call.
- Auth: `Authorization: Bearer {key}` only when `VOLTMEM_VERIFY_API_KEY` / `verify_api_key` is non-empty.
- Parse with the existing `parse_verdict`. Unreadable or failed calls stay keep-both after startup.
- Stdlib `urllib` in core, same as embeddings `http`. No new required dependency.
- Transport retries on 429/500/502/503 with the same 5-attempt backoff as embeddings `_post_json`. Timeout 60s.
- `create_memory()` grows `verify_backend`, `verify_model`, `verify_base_url`, and `verify_api_key`. Omitted args read the matching env vars. Auto still means native Ollama when an embedder is present.
- An explicit `link_verifier=` object or callable still wins over env. `link_verifier=None` / `False` still forces the ladder.

Ollama's OpenAI-compatible `/v1/chat/completions` port, when present, is configured as `http`. Native daemon stays `ollama`. Do not mix the two routes on one backend name.

### Model gate

Model choice matters more than prompt wording. Docs may list example host/model pairs. They must not imply that any chat model is a drop-in.

Before recommending a substitute:

1. Run `experiments/llm_verify_eval.py` on that model with the shipped prompt.
2. Score the frozen held-out 56. Do not sweep held-out.
3. Record must-link, false merges, and total next to the Ollama 14B baseline.
4. A model that rubber-stamps `UPDATE` is unsafe even if the total looks high.

The CE promotion bar is unrelated. This plan does not reopen cross-encoder defaulting.

Recorded 2026-12-21 on branch `generic-http-link-verifier`. Shipped `VERIFY_PROMPT` (v2). Held-out 56 not swept. Prompt not retuned.

| Model / route | held-out | must-link | false merges |
|---|---|---|---|
| August cache, native Ollama `qwen2.5-coder:14b` | 49/56 | 21/28 | 0 |
| Live native Ollama `qwen2.5-coder:14b` | 52/56 | 25/28 | 1 |
| Live HTTP `qwen2.5-coder:14b` `/v1/chat/completions` | 52/56 | 25/28 | 1 |
| `gpt-4o-mini` OpenAI chat | 52/56 | 26/28 | 2 |
| Claude Sonnet 5.5, OpenRouter HTTP | 54/56 | 27/28 | 1 |

Live native `/api/generate` matched live HTTP `/v1/chat/completions` on all 80 pairs. The August cache is dated. Live 14B and Claude both returned `UPDATE` for `User reports to Dana` / `User no longer reports to Miguel`. A higher total with a false merge is still the worse trade. That remaining trap is parked in [`link_identity_trap.plan.md`](./link_identity_trap.plan.md).

**Recommendation:** none. Docs may list example hosts and the scored HTTP numbers. They must not call HTTP `qwen2.5-coder:14b`, Claude, or `gpt-4o-mini` a drop-in for native Ollama. Default auto stays native `/api/generate`.

### Security

- Keep `VOLTMEM_VERIFY_API_KEY` on the sidecar process. Do not put it in `/ui`, client code, or a browser.
- Bind open local chat ports to loopback or a private network.
- `:latest` and `:slim` stay free of a packed chat model.

### Docs first

`docs-current-contract` lands before the HTTP backend. Users need the current behavior even if they never configure a second LLM:

- `:latest` does not need Ollama to start, embed, search, or write.
- Twin cleanup needs a reachable verifier.
- Without one, failed calls keep both rows.
- Python can inject a verifier. Sidecar auto-linking is Ollama until this plan ships `http`.
- Inside Docker, `VOLTMEM_OLLAMA_URL` must be a URL the container can reach.

## Sequencing

```text
ONNX cross-encoder packaging     ← onnx_cross_encoder.plan.md (landed, 0.8.0)
Document current no-Ollama case  ← this plan, first implementation item
Opt-in HTTP generate verifier    ← this plan
```

Do not combine leftover CE image/docs work and HTTP generate in one PR. All items on this plan are complete. The Dana/Miguel trap stays parked in `link_identity_trap.plan.md`.

## Success criteria

- [x] Current no-Ollama contract is documented in sidecar docs
- [x] Default auto verifier remains native Ollama `LLMLinkVerifier`
- [x] Explicit `http` verifier talks `/v1/chat/completions` and parses the shipped JSON verdict
- [x] Native `ollama` verifier path still works
- [x] HTTP is never selected by auto, including when Ollama is missing
- [x] Misconfigured HTTP verifier fails keep-both, not false-merge
- [x] Sidecar env can point generate at a mock or documented proxy without using embed env vars
- [x] A recommended substitute, if any, has a recorded held-out 56 score. No HTTP model is recommended; scored routes are recorded above. The remaining Dana/Miguel trap is parked separately.
- [x] Cross-encoder stays opt-in; `:latest` still does not load it
- [x] No Torch reintroduced; no chat model packed into either image

## Locked HTTP shape

Recorded 2026-12-21 on branch `generic-http-link-verifier`. Sibling pattern: HTTP embeddings.

| Decision | Lock |
|---|---|
| Backend name | `http`. Not `openai` or any vendor. |
| Wire format | `POST {base}/v1/chat/completions` |
| Default | Native Ollama `LLMLinkVerifier` on `/api/generate`. Unset / `auto` / `ollama` stay on that path. |
| Env names | `VOLTMEM_VERIFY_BACKEND`, `VOLTMEM_VERIFY_BASE_URL`, `VOLTMEM_VERIFY_MODEL`, `VOLTMEM_VERIFY_API_KEY` |
| Required `http` config | Base URL and model. Missing either fails at startup. |
| Auth | Optional Bearer. Empty key means no auth header. |
| JSON mode | Native Ollama keeps `format=json`. HTTP sends `response_format: {type: json_object}`, then retries once without it on 400/422. |
| Startup | Explicit `http` probes once at verifier init / sidecar start. Unreachable host or missing config fails loud, matching embeddings `http`. Default Ollama path still starts with no daemon. |
| Runtime failure | After a successful start, a later HTTP verify miss, timeout, or bad JSON keeps both. False merge stays worse than a duplicate. |
| Auto | HTTP is never selected by auto, including when Ollama is missing. |
| Slim fallback | `reconcile_twins_default` must honor `VOLTMEM_OLLAMA_URL` even on keyword-only layers. Implement with sidecar env plumbing. |
| Out of this lock | Extra headers, HTTP extract/classify/summarize, packing a chat model, changing `VERIFY_PROMPT`. |
