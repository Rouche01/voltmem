# VoltMem × DolphinBench (trial)

**Paused (2026-12-15):** local harness + 4-case smokes are ready; full 600-task run waits on budget.  
Resume steps and cost estimates: **[PLAN.md](./PLAN.md)**.

Trial harness to evaluate [VoltMem](https://github.com/Rouche01/voltmem) on
[DolphinBench](https://dolphinbench.ai/) ([mem0ai/dolphinbench](https://github.com/mem0ai/dolphinbench)).

DolphinBench grades **memory → tool action** on simulated apps (MCP), not
computer-use. Apron is intentionally out of scope here.

## Layout

| Path | Role |
|------|------|
| `PIN` | Upstream repo URL + commit |
| `upstream/` | Shallow clone of DolphinBench (gitignored) |
| `voltmem_memory.py` | Per-persona durable VoltMem store + freeze/verify |
| `voltmem_harness.py` | Participant adapter (`identity` / `run_agent` / `freeze` / …) |
| `scripts/smoke_local.py` | Multi-case local smoke runner |
| `scripts/smoke_cases.py` | Buried-rule cases + checkers |
| `setup.sh` | Clone, venv, editable VoltMem, symlink harness into upstream |

## Setup

```bash
cd experiments/dolphinbench
./setup.sh
source .venv/bin/activate
```

## Offline smoke (do this first)

Exercises VoltMem write → freeze → read-only → retrieve with the mock MCP apps
started the same way the official runner does. **No model / grading spend.**

```bash
source .venv/bin/activate
python scripts/smoke_local.py                 # $0 offline — all cases
python scripts/smoke_local.py --case discord_releases
OPENAI_API_KEY=ollama OPENAI_BASE_URL=http://127.0.0.1:11434/v1 \
  OPENAI_MODEL=qwen2.5:14b python scripts/smoke_local.py --openai
```

Cases: `discord_releases`, `slack_docs_links`, `email_privacy_inbox`, `coffee_blue_bottle`.
`--openai` is **not** a DolphinBench score — local memory→tool regression only.
Prefer `qwen2.5:14b` (3b tends to ignore rules). See **PLAN.md** for the full-run cost checklist.

Official runner prepare (loads identity, no agent calls):

```bash
cd upstream
source ../.venv/bin/activate
python -m harness.runner prepare --config run.offline.yaml
```

Optional: MCP discovery only

```bash
cd upstream
python -m examples.mcp_connection --persona morgan
```

## Cheap paid slice — important constraint

The public `harness.runner` **always** loads the full release: 3 personas × full
histories (~500k user tokens each) × **200 tests each (600 total)**. There is no
supported “run 5 tests” flag without forking their release validator.

Practical cost ladder:

1. **Offline smoke** (`scripts/smoke_local.py`) — $0, validates VoltMem wiring.
2. **Estimate before paying** — review [dolphinbench.ai/run](https://dolphinbench.ai/run/)
   and upstream `pricing/`; leaderboard rows show agent + memory $ for reference.
3. **Full paid run** (only after you approve spend):

```bash
cd upstream
source ../.venv/bin/activate
export OPENAI_API_KEY=…          # agent
export OPENAI_MODEL=gpt-4o-mini  # or your choice
# Grading (required by evaluate):
export AZURE_OPENAI_ENDPOINT=…
export AZURE_OPENAI_API_KEY=…

python -m harness.runner prepare --config run.yaml
python -m harness.runner ingest --config run.yaml --confirm-paid-calls
python -m harness.runner evaluate --config run.yaml --confirm-paid-calls
python -m harness.runner package --config run.yaml
```

Use a **new** `output:` directory in `run.yaml` whenever model/memory/code changes.
Runs resume unfinished interactions; reconcile `.inflight` markers before deleting them.

`options.mode`:

- `offline` — stub replies; VoltMem still writes/retrieves (local contract tests).
- `openai` — Chat Completions + MCP tools (submission-capable path).

`options.embeddings: true` recommended for serious runs; smoke keeps it `false` for speed.

## Trial status (2026-12-15) — paused

| Step | Result |
|------|--------|
| Upstream pin `81cb6f8` | OK |
| Offline + Ollama 14b 4-case suite | **SMOKE OK** |
| Cloud agent / full 600-task run | **Paused** — need ~$150–500+ agent budget (Sonnet-class thin harness) + Azure grading |
| Resume | Follow **PLAN.md → Resume later** |

Prefer `qwen2.5:14b` for free local `--openai` smokes; `3b` often ignores stored rules.

## References

- Driver contract: `upstream/docs/DRIVER_CONTRACT.md`
- Run & submit: https://dolphinbench.ai/run/
- VoltMem API: `voltmem.Memory` / `create_memory` (`add` / `search`)
