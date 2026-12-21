# Deploy the VoltMem HTTP sidecar

Anyone integrating VoltMem from TypeScript, Cloudflare Workers, or another
non-Python runtime needs a **reachable sidecar** process. The TypeScript
package `@voltmem/client` only speaks HTTP — it does not embed the Python
engine.

This guide covers how to get that process running and how to point a client at it.

**Related:** [sidecar/README.md](../sidecar/README.md) (API reference) ·
[clients/typescript/README.md](../clients/typescript/README.md) ·
[Dockerfile](../Dockerfile)

---

## Architecture

```text
Your app (Worker / Node / etc.)
        │  @voltmem/client  or  fetch
        ▼
VoltMem sidecar  (Docker or uvicorn)
        │
        ▼
SQLite + embeddings  (persistent volume)
```

You choose who runs the sidecar:

| Model | Who runs it | Typical use |
|---|---|---|
| Self-host | Each team deploys their own container | Product apps |
| Shared service | You host one multi-tenant URL | SaaS / demos |
| Local | Developer laptop | Integration tests |

---

## Concepts

| Concept | Role | Example |
|---|---|---|
| **Tenant** | Isolation boundary: one logical database inside the shared SQLite file. A person or an app bucket. | `alice`, `app-local` |
| **Domain** | Fact kind plus a volatility prior. A partition inside a tenant. | `stated_preference` |
| **Memory item** | One stored fact. | “I prefer darker colors and minimal fits” |
| **Profile** | Built-in registry and classifier loaded when the sidecar process starts (`VOLTMEM_PROFILE`). | `default` |

The tenant id is what you pass as Python `user_id` and as the HTTP path segment `/v1/tenants/{tenant_id}`. SQLite stores that id in the `namespace` column. Call it a **tenant** in docs and in the memory browser. `/v1/users/{tenant_id}/…` is the same handlers, marked deprecated in OpenAPI, so older clients keep working.

A domain is a column on the memory row, with its volatility prior coming from the profile. The profile classifier assigns the kind on write unless the caller sets `domain`. Python `remember(..., domain=…)` and `POST /v1/tenants/{tenant_id}/memories` with `{ "domain": "…" }` both skip classification. `POST .../events` already takes `domain` on each facet. The memory browser filter shows that stored kind.

Tenant is the database. Domain is a typed partition inside it. Both live in the same SQLite table.

### Extra domains

`VOLTMEM_PROFILE` picks the built-in registry. The default is `default` (library priors + heuristic classifier). App-specific kinds do not belong in library code — point `VOLTMEM_DOMAINS_FILE` at a JSON file and the sidecar merges it in before serving traffic:

```json
{
  "domains": [
    {"name": "community_preference", "volatility": 0.20},
    {"name": "community_outcome", "volatility": 0.55}
  ],
  "keywords": {
    "community_outcome": ["[outcome]", "aborted"],
    "community_preference": ["[preference]", "allowlist"]
  }
}
```

`domains` are registered on top of the profile (`slot` is optional). `keywords` are optional and are checked before the profile classifier; earlier keys win. A write can still set `domain` and skip classification. One process still has one registry, so two apps that need different priors run two sidecars, each with its own file.

---

## Option A — Pull a published image (recommended)

A `sidecar-v*` tag publishes two images.

| Tag | Embedder | Use |
|---|---|---|
| `:latest` / `:X.Y.Z` | FastEmbed ONNX MiniLM in-image, 384-d | Default. One pull, paraphrase search, no PyTorch. |
| `:slim` / `:X.Y.Z-slim` | hashing | Minimal RAM. Enough when the query shares tokens with the stored text. |

Ollama embeddings are opt-in: run a local daemon, set `VOLTMEM_EMBED_BACKEND=ollama` and `VOLTMEM_OLLAMA_URL`. The sidecar image does not pack Ollama. Native Ollama uses `/api/embeddings`. Remote HTTP embeddings are also opt-in: set `VOLTMEM_EMBED_BACKEND=http`, `VOLTMEM_EMBED_BASE_URL`, and `VOLTMEM_EMBED_MODEL`. That path posts to `{base}/v1/embeddings`. If an Ollama build exposes `/v1/embeddings`, that compatible route is the `http` backend, not `ollama`. Default `auto` tries FastEmbed, then sentence-transformers, then native Ollama, then hashing. Missing Ollama does not skip FastEmbed.

Hashing is enough when the query shares tokens with the stored text. The score floor is `0`, so those overlapping tokens still rank. Use the full image when a search must match a fact that shares no tokens with the query.

`:latest` bakes only the embedder MiniLM, `sentence-transformers/all-MiniLM-L6-v2`. That checkpoint turns one string into a 384-d vector for search. The optional Python cross-encoder is a different MiniLM family, `ms-marco-MiniLM-L-6-v2`, and scores a pair. FastEmbed’s catalog id for that checker is `Xenova/ms-marco-MiniLM-L-6-v2`. The image does not download or load it. Sidecar auto-linking stays the Ollama LLM at sleeptime. There is no sidecar env var that turns the cross-encoder on.

### Without Ollama

`:latest` starts, embeds, searches, and writes without an Ollama daemon. FastEmbed MiniLM is already in the image. Default auto-detect does not require Ollama. `:slim` is hashing and also starts without Ollama.

Live `POST .../memories` stays on the heuristic path. Grey frames insert as twins. Default `VOLTMEM_VERIFY_ON_WRITE` is `0`, so writes do not call a verifier.

Twin cleanup is sleeptime `reconcile_twins`. On `:latest`, auto-linking attaches the native Ollama LLM (`qwen2.5-coder:14b`) and posts to `{VOLTMEM_OLLAMA_URL}/api/generate`. Auto never selects HTTP. Set `VOLTMEM_VERIFY_BACKEND=http`, `VOLTMEM_VERIFY_BASE_URL`, and `VOLTMEM_VERIFY_MODEL` to point twin cleanup at a chat host. HTTP embeddings change only the embedder. The optional Python cross-encoder stays opt-in and is not loaded by the sidecar.

If that daemon is unreachable, timed out, or returns unreadable JSON, the verifier keeps both rows. Twins stay. Nothing is cosine-merged. A duplicate is recoverable; a false merge is not.

Python callers can pass `create_memory(..., link_verifier=...)` or `verify_backend="http"`. The sidecar reads the matching `VOLTMEM_VERIFY_*` env vars.

Inside Docker, `VOLTMEM_OLLAMA_URL` defaults to `http://localhost:11434`, which is the container itself. Point it at a URL the container can reach, such as a host gateway or a sibling Ollama service. On Docker Desktop that is often `http://host.docker.internal:11434`. The image does not pack Ollama.

On `:slim`, the layer has no embedder, so auto does not attach a verifier. The sidecar `reconcile_twins` task still falls back to the local 14B LLM at `VOLTMEM_OLLAMA_URL`. Without a reachable daemon, that path also keeps both. Explicit `http` still attaches the chat verifier on slim.

```bash
# Hashing scorer
docker pull ghcr.io/rouche01/voltmem-sidecar:slim

docker run -d --name voltmem \
  -p 8080:8080 \
  -e VOLTMEM_API_KEY="$(openssl rand -hex 32)" \
  -v voltmem-data:/data \
  ghcr.io/rouche01/voltmem-sidecar:slim

# Full image (FastEmbed ONNX MiniLM). Pin a release with :0.11.0 or :0.11.0-slim.
# docker pull ghcr.io/rouche01/voltmem-sidecar:latest
```

Verify:

```bash
curl -s http://127.0.0.1:8080/health
# {"status":"ok"}
```

Save the API key; clients must send it as `X-API-Key`.

> If the package is private on first publish, make it public under the repo
> **Packages** settings, or authenticate: `echo $GITHUB_TOKEN | docker login ghcr.io -u USER --password-stdin`.

---

## Option B — Build from the public Dockerfile

The Dockerfile lives at the root of
[github.com/Rouche01/voltmem](https://github.com/Rouche01/voltmem):

```bash
git clone https://github.com/Rouche01/voltmem.git
cd voltmem

# Full image (default): FastEmbed ONNX MiniLM, no PyTorch, VOLTMEM_EMBEDDINGS=1
docker build -t voltmem-sidecar .


# Slim image: hashing scorer, VOLTMEM_EMBEDDINGS=0
docker build --build-arg EMBEDDINGS=0 -t voltmem-sidecar:slim .

docker run -d --name voltmem \
  -p 8080:8080 \
  -e VOLTMEM_API_KEY=replace-me \
  -v voltmem-data:/data \
  voltmem-sidecar:slim
```

No install of Python on the host is required — only Docker. `EMBEDDINGS` must be `0` or `1`. Omitting it builds the full image.

---

## Option C — Run without Docker

```bash
pip install "voltmem[sidecar,embeddings]"   # or: pip install -e ".[sidecar,embeddings]" from a clone
export VOLTMEM_API_KEY=replace-me
export VOLTMEM_DB_PATH=./voltmem_sidecar.db
export VOLTMEM_EMBEDDINGS=1
# optional: VOLTMEM_EMBED_BACKEND=auto|fastembed|sentence-transformers|ollama|http|hashing
# optional: VOLTMEM_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
# optional: VOLTMEM_OLLAMA_URL=http://localhost:11434
# optional http backend: VOLTMEM_EMBED_BASE_URL=http://tei:80 VOLTMEM_EMBED_API_KEY=
# optional http verifier: VOLTMEM_VERIFY_BACKEND=http VOLTMEM_VERIFY_BASE_URL=... VOLTMEM_VERIFY_MODEL=...
python -m sidecar
# listens on 0.0.0.0:8080 by default
```

`VOLTMEM_EMBED_BACKEND` chooses the runtime: FastEmbed (ONNX), sentence-transformers (PyTorch), Ollama, remote HTTP, or hashing. Default `auto` prefers FastEmbed when the `embeddings` extra is installed. `http` is never selected by auto. `VOLTMEM_EMBED_MODEL` chooses the checkpoint that runtime loads. The default MiniLM model is still `all-MiniLM-L6-v2`, 384-d. FastEmbed’s catalog id for that checkpoint is `sentence-transformers/all-MiniLM-L6-v2`; the `sentence-transformers/` prefix is the publisher name and does not select the PyTorch backend. Existing 384-d MiniLM databases keep working across that runtime swap. Changing the model or dimension needs a re-embed or a new database, including a remote `http` or Ollama model that is not 384-d. Startup probes the embedder and fails if the existing index dim does not match. The vector index rejects mixed dimensions. `VOLTMEM_OLLAMA_URL` is the daemon URL for the native Ollama embed path (`/api/embeddings`) and for the auto link verifier (`/api/generate`). Inside Docker it must be a URL the container can reach. `VOLTMEM_EMBED_BASE_URL` and optional `VOLTMEM_EMBED_API_KEY` are for `http` (`/v1/embeddings`). An Ollama `/v1/embeddings` port, when present, is configured as `http`. Full env table: [sidecar/README.md](../sidecar/README.md).

### Remote HTTP embeddings

`:latest` still embeds in-process with FastEmbed. Use `http` only when you already run a separate embed server. The sidecar posts `{ "model", "input" }` to `{VOLTMEM_EMBED_BASE_URL}/v1/embeddings` with `input` as a string. If that host rejects the string with 400 or 422, VoltMem retries the same text as a one-item array. Leave `VOLTMEM_EMBED_API_KEY` empty for an unauthenticated local server.

Local TEI:

```bash
# TEI listening on the same host or Docker network. No API key.
export VOLTMEM_EMBEDDINGS=1
export VOLTMEM_EMBED_BACKEND=http
export VOLTMEM_EMBED_BASE_URL=http://127.0.0.1:8081
export VOLTMEM_EMBED_MODEL=BAAI/bge-small-en-v1.5
python -m sidecar
```

LiteLLM proxy:

```bash
export VOLTMEM_EMBEDDINGS=1
export VOLTMEM_EMBED_BACKEND=http
export VOLTMEM_EMBED_BASE_URL=http://127.0.0.1:4000
export VOLTMEM_EMBED_MODEL=text-embedding-3-small
export VOLTMEM_EMBED_API_KEY=replace-me   # omit if the proxy is open on loopback
python -m sidecar
```

Generic `/v1/embeddings` gateway:

```bash
export VOLTMEM_EMBEDDINGS=1
export VOLTMEM_EMBED_BACKEND=http
export VOLTMEM_EMBED_BASE_URL=https://embeddings.example
export VOLTMEM_EMBED_MODEL=your-embed-model
export VOLTMEM_EMBED_API_KEY=replace-me
python -m sidecar
```

Keep the embed API key in the sidecar environment. Do not put `VOLTMEM_EMBED_API_KEY` in `/ui`, client code, or a browser. `/ui` is unauthenticated; it only asks for `VOLTMEM_API_KEY` and a tenant id. Bind open TEI or proxy ports to loopback or a private network.

A remote model with a different dimension needs a re-embed or a new `VOLTMEM_DB_PATH`.

### Remote HTTP verifier

Auto-linking stays native Ollama `/api/generate`. Use `http` only when you already run a separate chat host. The sidecar posts `VERIFY_SYSTEM` and `VERIFY_PROMPT` to `{VOLTMEM_VERIFY_BASE_URL}/v1/chat/completions`. A base that already ends in `/v1` or `/v1/chat/completions` is joined without doubling the path. The first request also sends `"response_format": {"type": "json_object"}`. A 400 or 422 retries once without that field. Leave `VOLTMEM_VERIFY_API_KEY` empty for an unauthenticated local server.

Missing Ollama does not select `http`. Set the backend explicitly. Do not reuse `VOLTMEM_EMBED_*` for generate. Explicit `http` probes the host once at startup and fails if the host cannot answer. A later timeout, miss, or unreadable JSON keeps both rows.

Any chat model still needs a held-out score on the frozen 56-pair battery with the shipped prompt. A reachable host is not a drop-in for native Ollama `qwen2.5-coder:14b`.

Local `/v1/chat/completions` host:

```bash
# Chat server listening on the same host or Docker network. No API key.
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
# Native daemon stays the default: leave VOLTMEM_VERIFY_BACKEND unset
# and point VOLTMEM_OLLAMA_URL at /api/generate.
# Use http only when you want Ollama's /v1/chat/completions port.
export VOLTMEM_VERIFY_BACKEND=http
export VOLTMEM_VERIFY_BASE_URL=http://127.0.0.1:11434
export VOLTMEM_VERIFY_MODEL=qwen2.5-coder:14b
python -m sidecar
```

Keep `ollama` for the native daemon API. `http` will not call `/api/generate`, and unset / `auto` / `ollama` will not call `/v1/chat/completions`. Inside Docker, `VOLTMEM_VERIFY_BASE_URL` must be a URL the container can reach.

Python callers can pass the same host with `create_memory(..., verify_backend="http", verify_base_url=..., verify_model=...)`. An explicit `link_verifier=` still wins.

Keep the verifier API key in the sidecar environment. Do not put `VOLTMEM_VERIFY_API_KEY` in `/ui`, client code, or a browser. `/ui` is unauthenticated; it only asks for `VOLTMEM_API_KEY` and a tenant id. Bind open chat ports to loopback or a private network.

---

## Production checklist

1. **Persist `/data`** — map a volume so SQLite survives restarts (`VOLTMEM_DB_PATH=/data/voltmem.db` in the image).
2. **Set `VOLTMEM_API_KEY`** — required in production; `/health` stays open, all `/v1/*` routes require `X-API-Key`.
3. **TLS + public URL** — put the container behind Fly.io, Railway, Render, Cloud Run, or your reverse proxy; Workers cannot call `localhost` in production.
4. **Embeddings** — `:latest` installs FastEmbed / ONNX MiniLM (`VOLTMEM_EMBEDDINGS=1`). First start can take a minute while models load. Default vectors are MiniLM 384-d. `:slim` is hashing. The process starts, embeds, searches, and writes without Ollama. Twin cleanup still needs a reachable verifier: set `VOLTMEM_OLLAMA_URL`, or opt in with `VOLTMEM_VERIFY_BACKEND=http`. Re-embed or start a new DB if you change model or dimension.
5. **Multi-tenant** — pass a stable tenant id per person or app bucket (`alice`, `app-local`); one sidecar / one DB can serve many tenants. The HTTP segment is `{tenant_id}` on `/v1/tenants/…` (`/v1/users/…` is the deprecated alias).

### Example: Fly.io

```bash
fly launch --name voltmem-sidecar --region ams --no-deploy
fly volumes create voltmem_data --size 3 --region ams
fly secrets set VOLTMEM_API_KEY="$(openssl rand -hex 32)"
fly deploy   # uses the repo Dockerfile
```

Mount the volume at `/data` in `fly.toml` (`destination = "/data"`).

---

## Connect `@voltmem/client`

```bash
npm install @voltmem/client
# until published: "file:../voltmem/clients/typescript" after npm run build there
```

```ts
import { VoltMemClient } from "@voltmem/client";

const mem = new VoltMemClient({
  baseUrl: process.env.VOLTMEM_URL!,      // https://voltmem.example.com
  apiKey: process.env.VOLTMEM_API_KEY!,
  tenantId: "alice",                       // person or app bucket; userId still accepted
});

await mem.add("I prefer darker colors and minimal fits");
const hits = await mem.search("style preferences", { limit: 5 });
const stats = await mem.domainStats();
```

Cloudflare Worker secrets: `VOLTMEM_URL`, `VOLTMEM_API_KEY` — never expose the key to browsers.

---

## Memory browser

Operators can open `http://127.0.0.1:8080/ui` on a running sidecar and paste `VOLTMEM_API_KEY` plus a tenant id such as `app-local`. The page lists active memories and draws replacement and shared-event edges from `GET /v1/tenants/{tenant_id}/graph`. **Clear tenant** wipes that tenant’s memories via `DELETE .../memories` after a typed confirm; **Clear domain** (with a domain filter set) clears one kind via `?domain=`. `/ui` itself is unauthenticated; memory calls still send `X-API-Key`. Do not paste `VOLTMEM_EMBED_API_KEY` or `VOLTMEM_VERIFY_API_KEY` into `/ui`. Bind with `HOST=127.0.0.1` when the UI should stay on the machine. Details: [sidecar/README.md](../sidecar/README.md#memory-browser).

---

## Smoke test (curl)

```bash
export BASE=http://127.0.0.1:8080
export KEY=replace-me

curl -s "$BASE/health"

curl -s -X POST "$BASE/v1/tenants/alice/memories" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $KEY" \
  -d '{"data":"I prefer darker colors and minimal fits"}'

curl -s "$BASE/v1/tenants/alice/memories/search?q=style%20preferences&limit=3" \
  -H "X-API-Key: $KEY"

curl -s "$BASE/v1/tenants/app-local/graph" \
  -H "X-API-Key: $KEY" | jq '.nodes | length'

# browser: open "$BASE/ui" and paste KEY + tenant id (app-local, alice, …)
```

Full route table: [sidecar/README.md](../sidecar/README.md).

---

## Publishing the image (maintainers)

CI workflow [`.github/workflows/publish-sidecar.yml`](../.github/workflows/publish-sidecar.yml)
builds both Dockerfile variants for `linux/amd64` and `linux/arm64` and pushes
multi-arch manifests to `ghcr.io/rouche01/voltmem-sidecar`.

Triggers: tags matching `sidecar-v*` (e.g. `sidecar-v0.11.0`) and manual
`workflow_dispatch`. A version tag pushes `:VERSION` and `:latest` (FastEmbed ONNX MiniLM)
plus `:VERSION-slim` and `:slim` (hashing). A manual run pushes `:sha-<short>`
and `:sha-<short>-slim`. Ollama stays an opt-in host daemon; it is not packed into either image.

```bash
git tag sidecar-v0.11.0
git push origin sidecar-v0.11.0
```

After the first successful push, set the GHCR package visibility to **Public**
so anonymous `docker pull` works.
