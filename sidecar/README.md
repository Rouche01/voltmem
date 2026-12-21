# VoltMem HTTP sidecar

HTTP surface over [`create_memory`](../voltmem/client.py) for TypeScript / Cloudflare
Workers and other non-Python clients. The engine stays Python; callers use REST
or [`@voltmem/client`](../clients/typescript).

**Deploy guide (start here):** [docs/SIDECAR.md](../docs/SIDECAR.md)

Default domain profile: **default** (library `DOMAIN_VOLATILITY` priors +
heuristic classifier). App vocabulary belongs in `VOLTMEM_DOMAINS_FILE`.

## Concepts

| Concept | Role | Example |
|---|---|---|
| **Tenant** | Isolation boundary (person or app bucket). Stored as SQLite `namespace`. | `app-local`, `alice` |
| **Domain** | Fact kind plus a volatility prior, inside one tenant. | `stated_preference` |
| **Memory item** | One stored fact. | approve/abort outcome text |
| **Profile** | Built-in registry and classifier (`VOLTMEM_PROFILE`). Extra kinds come from `VOLTMEM_DOMAINS_FILE`. | `default` |

HTTP addresses a tenant as `/v1/tenants/{tenant_id}`. `/v1/users/{tenant_id}/…` is the same handlers, marked deprecated. The profile classifier assigns `domain` on write. Full glossary: [docs/SIDECAR.md](../docs/SIDECAR.md#concepts).

## Quick start

### Docker (anyone)

```bash
# Build from this repo's Dockerfile.
# Default is the full image (FastEmbed ONNX MiniLM, no PyTorch, VOLTMEM_EMBEDDINGS=1).
git clone https://github.com/Rouche01/voltmem.git && cd voltmem
docker build -t voltmem-sidecar .

# Slim image: hashing scorer.
# Enough when queries share tokens with the stored text.
docker build --build-arg EMBEDDINGS=0 -t voltmem-sidecar:slim .


docker run --rm -p 8080:8080 \
  -e VOLTMEM_API_KEY=dev-secret \
  -v voltmem-data:/data \
  voltmem-sidecar:slim

# Release tags (after GHCR publish):
# docker pull ghcr.io/rouche01/voltmem-sidecar:slim          # hashing
# docker pull ghcr.io/rouche01/voltmem-sidecar:latest        # FastEmbed ONNX MiniLM
# Pins: :0.12.0-slim and :0.12.0
# Ollama embeddings are opt-in: run a local daemon and set
# VOLTMEM_EMBED_BACKEND=ollama plus VOLTMEM_OLLAMA_URL. The image does not pack Ollama.
```

### Local Python

```bash
pip install -e ".[sidecar]"
# production-quality search:
# pip install -e ".[sidecar,embeddings]"

export VOLTMEM_DB_PATH=./voltmem_sidecar.db
export VOLTMEM_EMBEDDINGS=0          # 1 when the embeddings extra (FastEmbed) is installed
export VOLTMEM_API_KEY=dev-secret    # optional locally; required in production
export PORT=8080

python -m sidecar
# or: uvicorn sidecar.app:app --host 0.0.0.0 --port 8080
```

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `VOLTMEM_DB_PATH` | `voltmem_sidecar.db` | SQLite path (use `/data/voltmem.db` in Docker). File DBs use WAL automatically. |
| `VOLTMEM_EMBEDDINGS` | `1` (truthy) | `0`/`false` disables the embedder. Slim image default; search uses the hashing scorer. |
| `VOLTMEM_EMBED_BACKEND` | `auto` | Runtime / loader: `auto`, `fastembed`, `sentence-transformers`, `ollama`, `http`, or `hashing`. Default auto prefers FastEmbed when installed. `http` is opt-in. |
| `VOLTMEM_EMBED_MODEL` | backend default | Checkpoint the chosen backend loads. FastEmbed MiniLM id is `sentence-transformers/all-MiniLM-L6-v2` (384-d). Required when backend is `http`. |
| `VOLTMEM_EMBED_BASE_URL` | _(unset)_ | Remote embed host for `VOLTMEM_EMBED_BACKEND=http`. Requests go to `{base}/v1/embeddings`. |
| `VOLTMEM_EMBED_API_KEY` | _(empty)_ | Optional Bearer token for the `http` embed backend. Leave empty for an unauthenticated local server. |
| `VOLTMEM_OLLAMA_URL` | `http://localhost:11434` | Ollama daemon URL for native embed (`/api/embeddings`) and for the auto link verifier (`/api/generate`). Inside Docker this must be a URL the container can reach. |
| `VOLTMEM_VERIFY_BACKEND` | `ollama` | Link verifier: unset, `auto`, or `ollama` keep native Ollama. `http` is opt-in and never selected by auto. |
| `VOLTMEM_VERIFY_BASE_URL` | _(unset)_ | Chat host for `VOLTMEM_VERIFY_BACKEND=http`. Requests go to `{base}/v1/chat/completions`. Required for `http`. |
| `VOLTMEM_VERIFY_MODEL` | _(unset)_ | Model id the generate host expects. Required when verify backend is `http`. |
| `VOLTMEM_VERIFY_API_KEY` | _(empty)_ | Optional Bearer token for the `http` verifier. Leave empty for an unauthenticated local server. |
| `VOLTMEM_API_KEY` | _(empty)_ | When set, require matching `X-API-Key` on `/v1/*` |
| `VOLTMEM_PROFILE` | `default` | Built-in domain registry and classifier. One process, one profile. App kinds via `VOLTMEM_DOMAINS_FILE`. |
| `VOLTMEM_DOMAINS_FILE` | _(unset)_ | JSON file merged at startup: `domains` (`name`, `volatility`, optional `slot`) and optional `keywords`. Keyword hints run before the profile classifier. |
| `VOLTMEM_MAINTENANCE` | `1` | Background daemon for due tasks (`0` to disable) |
| `VOLTMEM_MAINTENANCE_CHECK_INTERVAL` | `60` | Seconds between daemon ticks |
| `VOLTMEM_EXPIRE_INTERVAL` | `3600` | Min seconds between `expire_cleanup` per tenant |
| `VOLTMEM_PATTERN_AUDIT_INTERVAL` | `3600` | Min seconds between `pattern_audit` |
| `VOLTMEM_RECLASSIFY_INTERVAL` | `86400` | Min seconds between `reclassify_ambiguous` |
| `VOLTMEM_CONSOLIDATE` | `1` | Include consolidate in the daemon (`0` to disable) |
| `VOLTMEM_CONSOLIDATE_INTERVAL` | `86400` | Min seconds between `consolidate` |
| `VOLTMEM_RECONCILE_TWINS` | `1` | Include twin reconciliation in the daemon (`0` to disable) |
| `VOLTMEM_RECONCILE_INTERVAL` | `86400` | Min seconds between `reconcile_twins` |
| `VOLTMEM_VERIFY_ON_WRITE` | `0` | `1` asks the 14B verifier on grey `add()` / `remember()`; default waits for sleeptime |
| `HOST` | `0.0.0.0` | Bind address (`python -m sidecar`) |
| `PORT` | `8080` | Listen port |

`VOLTMEM_EMBED_BACKEND` chooses the runtime: FastEmbed (ONNX), sentence-transformers (PyTorch), Ollama, remote HTTP, or hashing. `VOLTMEM_EMBED_MODEL` chooses the checkpoint that runtime loads. The default MiniLM model is still `all-MiniLM-L6-v2`, 384-d. FastEmbed’s catalog id for that checkpoint is `sentence-transformers/all-MiniLM-L6-v2`; the `sentence-transformers/` prefix is the publisher name and does not select the PyTorch backend.

`:latest` ships FastEmbed ONNX MiniLM. `:slim` ships hashing. Ollama is an opt-in local daemon (`VOLTMEM_EMBED_BACKEND=ollama`, `VOLTMEM_OLLAMA_URL`); the image does not pack it. Native Ollama uses `POST {url}/api/embeddings` with `{ model, prompt }`. Remote HTTP is also opt-in (`VOLTMEM_EMBED_BACKEND=http`, `VOLTMEM_EMBED_BASE_URL`, `VOLTMEM_EMBED_MODEL`, optional `VOLTMEM_EMBED_API_KEY`) and talks `POST {base}/v1/embeddings`. `input` is sent as a string; a 400 or 422 shape rejection retries once with a one-item array. Use `ollama` for a native Ollama daemon. Use `http` for TEI, LiteLLM, or another `/v1/embeddings` server.

The MiniLM in `:latest` is the embedder `sentence-transformers/all-MiniLM-L6-v2`. The optional Python pair checker is a different model, FastEmbed `Xenova/ms-marco-MiniLM-L-6-v2`. The image does not bake that cross-encoder. Auto-linking stays the Ollama LLM. There is no sidecar env to enable the cross-encoder.

### Without Ollama

`:latest` starts, embeds, searches, and writes without an Ollama daemon. FastEmbed MiniLM is already in the image. `:slim` is hashing and also starts without Ollama.

Live `POST .../memories` stays on the heuristic path. Grey frames insert as twins until sleeptime `reconcile_twins`. Default `VOLTMEM_VERIFY_ON_WRITE` is `0`.

On `:latest`, auto-linking attaches the native Ollama LLM (`qwen2.5-coder:14b`) and posts to `{VOLTMEM_OLLAMA_URL}/api/generate`. Auto never selects HTTP. Set `VOLTMEM_VERIFY_BACKEND=http`, `VOLTMEM_VERIFY_BASE_URL`, and `VOLTMEM_VERIFY_MODEL` to point twin cleanup at a chat host. HTTP embeddings change only the embedder. Python callers can also pass `create_memory(..., link_verifier=...)`.

If that daemon is unreachable, timed out, or returns unreadable JSON, the verifier keeps both rows. Twins stay. Nothing is cosine-merged.

Inside Docker, `VOLTMEM_OLLAMA_URL` defaults to `http://localhost:11434`, which is the container itself. Point it at a URL the container can reach, such as a host gateway or a sibling Ollama service. On Docker Desktop that is often `http://host.docker.internal:11434`.

On `:slim`, auto does not attach a verifier. The sidecar `reconcile_twins` task still falls back to the local 14B LLM at `VOLTMEM_OLLAMA_URL`. Without a reachable daemon, that path also keeps both. Explicit `http` still attaches the chat verifier on slim.

Some Ollama builds also expose `/v1/embeddings`. Point `VOLTMEM_EMBED_BACKEND=http` and `VOLTMEM_EMBED_BASE_URL` at that host if you want the compatible route. Keep `ollama` for the native daemon API. Do not mix the two: `ollama` will not call `/v1/embeddings`, and `http` will not call `/api/embeddings`.

### Remote HTTP verifier

Auto-linking stays native Ollama `/api/generate`. Use `VOLTMEM_VERIFY_BACKEND=http` only when you already run a separate chat host. Requests go to `{VOLTMEM_VERIFY_BASE_URL}/v1/chat/completions`. A base that already ends in `/v1` or `/v1/chat/completions` is joined as-is. Missing Ollama does not select `http`. Do not reuse `VOLTMEM_EMBED_*` for generate. Explicit `http` probes once at startup. A later miss keeps both rows.

A reachable chat model is not a drop-in. Score it on the frozen held-out 56 with the shipped prompt before trusting it for twin cleanup.

Local `/v1/chat/completions` host:

```bash
export VOLTMEM_VERIFY_BACKEND=http
export VOLTMEM_VERIFY_BASE_URL=http://127.0.0.1:8082
export VOLTMEM_VERIFY_MODEL=local-chat-model
python -m sidecar
```

LiteLLM-style proxy:

```bash
export VOLTMEM_VERIFY_BACKEND=http
export VOLTMEM_VERIFY_BASE_URL=http://127.0.0.1:4000
export VOLTMEM_VERIFY_MODEL=your-chat-model
export VOLTMEM_VERIFY_API_KEY=replace-me   # omit if the proxy is open on loopback
python -m sidecar
```

Ollama compatible chat route:

```bash
# Default native path: leave VOLTMEM_VERIFY_BACKEND unset.
# Use http only for Ollama's /v1/chat/completions port.
export VOLTMEM_VERIFY_BACKEND=http
export VOLTMEM_VERIFY_BASE_URL=http://127.0.0.1:11434
export VOLTMEM_VERIFY_MODEL=qwen2.5-coder:14b
python -m sidecar
```

Keep `ollama` for `/api/generate`. `http` will not call that route. Inside Docker, `VOLTMEM_VERIFY_BASE_URL` must be a URL the container can reach. Deploy examples: [docs/SIDECAR.md](../docs/SIDECAR.md#remote-http-verifier).

Default `auto` tries FastEmbed, then sentence-transformers, then native Ollama, then hashing. `http` is never selected by auto. Missing Ollama does **not** by itself force hashing: if FastEmbed is installed, auto stays on FastEmbed. Hashing is the last resort when no earlier backend can embed.

Existing MiniLM databases stay compatible across the FastEmbed runtime swap. A different model or dimension needs a re-embed or a new `VOLTMEM_DB_PATH`. That includes swapping a remote `http` or Ollama model whose vectors are not 384-d. Startup probes the embedder once and fails if the existing index dim does not match. The SQLite vector index also rejects mixed dimensions on write and search. An explicit backend that cannot embed fails at startup, not on the first search.

`GET /health` and `GET /ui` are always unauthenticated. `/v1/*` still requires `X-API-Key` when `VOLTMEM_API_KEY` is set. Keep `VOLTMEM_EMBED_API_KEY` and `VOLTMEM_VERIFY_API_KEY` on the sidecar process; do not send them to `/ui` or the browser.

## API

| Method | Path |
|---|---|
| GET | `/health` |
| POST | `/v1/tenants/{tenant_id}/memories` |
| GET | `/v1/tenants/{tenant_id}/memories/search?q=&limit=&min_score=` |
| GET | `/v1/tenants/{tenant_id}/memories` |
| GET | `/v1/tenants/{tenant_id}/graph?include_inactive=` |
| GET | `/v1/tenants/{tenant_id}/memories/{memory_id}` |
| GET | `/ui` |
| DELETE | `/v1/tenants/{tenant_id}/memories/{memory_id}` |
| DELETE | `/v1/tenants/{tenant_id}/memories` (clear; optional `?domain=`) |
| GET | `/v1/tenants/{tenant_id}/summary` |
| GET | `/v1/tenants/{tenant_id}/domain_stats` |
| POST | `/v1/tenants/{tenant_id}/events` |
| GET | `/v1/tenants/{tenant_id}/events/{event_id}` |
| POST | `/v1/tenants/{tenant_id}/maintenance/trigger` |
| POST | `/v1/tenants/{tenant_id}/maintenance/rollback` |
| GET | `/v1/tenants/{tenant_id}/maintenance/tasks` |

### Maintenance

**Background daemon (default on):** a sidecar thread periodically runs
`run_due` per tenant for `expire_cleanup`, `pattern_audit`,
`reclassify_ambiguous`, `consolidate`, and `reconcile_twins`. Disable the
whole daemon with `VOLTMEM_MAINTENANCE=0`. Disable only consolidate with
`VOLTMEM_CONSOLIDATE=0`, or only twin reconciliation with
`VOLTMEM_RECONCILE_TWINS=0`.

Grey writes insert as twins until `reconcile_twins` runs (native 14B, or the opt-in `http` verifier). An unreachable verifier keeps both rows. Set
`VOLTMEM_VERIFY_ON_WRITE=1` to ask on the live `add()` path instead.

**Manual trigger:** `POST .../maintenance/trigger` body: `{ "task"?: string, "dry_run"?: bool }`.

- Default **`dry_run: false`** — mutating tasks apply (maintenance maintains).
- Pass **`dry_run: true`** to preview without changing memory.
- Omit ``task`` → default set including `consolidate` and `reconcile_twins`.
- Response includes **`run_id`**. Undo with:

`POST .../maintenance/rollback` body: `{ "run_id": "..." }`

- Flag-only tasks (`reclassify_ambiguous`, `pattern_audit`) are always read-only.

### Add

```bash
curl -s -X POST "http://127.0.0.1:8080/v1/tenants/alice/memories" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $VOLTMEM_API_KEY" \
  -d '{"data":"I prefer darker colors and minimal fits"}'
```

Body: `{ "data": <string | message | messages>, "source"?: "...", "extract"?: bool, "domain"?: "..." }`.

`domain`, when set, is the fact kind and skips the profile classifier. The same phrase that would classify as `stated_preference` stays `community_outcome` if the body says so. Event facets already carry their own `domain` on `POST .../events`.

### Search

```bash
curl -s "http://127.0.0.1:8080/v1/tenants/alice/memories/search?q=style%20preferences&limit=5" \
  -H "X-API-Key: $VOLTMEM_API_KEY"
```

### Graph

Active and superseded rows for one tenant, plus the edges already stored in SQLite. List and search stay current-truth only. The `{tenant_id}` segment is that tenant id.

```bash
curl -s "http://127.0.0.1:8080/v1/tenants/app-local/graph" \
  -H "X-API-Key: $VOLTMEM_API_KEY" | jq '.nodes | length'
```

`include_inactive` defaults to true. `include_inactive=false` returns the same rows as `GET .../memories`.

Each replaced row emits one `supersedes` edge to `superseded_by`. Memories that share an `event_id` form a star: the earliest row is the hub, and each other facet is a `facet` edge from that hub.

### Memory browser

Open [http://127.0.0.1:8080/ui](http://127.0.0.1:8080/ui) while the sidecar is running (Docker or `python -m sidecar`). Paste the same `VOLTMEM_API_KEY` you started the process with, and the tenant id (`app-local`). Both stay in this tab’s `sessionStorage`. Leave the key blank when the sidecar was started without `VOLTMEM_API_KEY`.

**List** is `GET .../memories`, with text, domain (kind), and source filters, paginated in the browser (25 per page). Domain is the fact kind from the profile classifier, or the `domain` sent on add. A row opens `GET .../memories/{id}` (volatility, protection, staleness, surprise, mismatch, age). **Graph** draws the `/graph` payload in the page: color by domain, faded replaced nodes, solid replacement lines, dashed shared-event lines. Memories with no links still show, grouped by domain. **Clear tenant** (toolbar) calls `DELETE .../memories` after you type the tenant id to confirm. **Clear domain** is enabled when the domain filter is set; type the kind name to confirm `DELETE .../memories?domain=…`.

For a laptop-only sidecar, start with `HOST=127.0.0.1` so `/ui` and `/v1` are not on other interfaces.

### Domain stats (prior calibration)

```bash
curl -s "http://127.0.0.1:8080/v1/tenants/alice/domain_stats" \
  -H "X-API-Key: $VOLTMEM_API_KEY"
```

## TypeScript client

```bash
npm install @voltmem/client
# or from this repo: cd clients/typescript && npm install && npm run build
```

See [clients/typescript/README.md](../clients/typescript/README.md).

## Multi-tenant

One process / one SQLite file. `{tenant_id}` is the tenant id and selects the
`namespace` column. Tenants never see each other's memories. `/v1/users/{tenant_id}/…` still reaches the same rows.
