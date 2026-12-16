# VoltMem × DolphinBench — living plan

**Status: PAUSED (2026-12-15)** — revisit when agent + Azure grading budget is available.  
Local harness + 4-case smokes are green; **no full DolphinBench run**.

Update this file after every smoke or paid slice:
1. Append a **Run log** entry (date, command, result, cost/blocker).
2. Move new findings into **Now** / **Next** / **Blocked**.
3. Check items off in **Done** when verified.

Do not mix Apron / computer-use work into this plan.

---

## Resume later (checklist)

1. `cd experiments/dolphinbench && ./setup.sh` (re-clone upstream if missing; pin in `PIN`)
2. `source .venv/bin/activate && python scripts/smoke_local.py` (offline)
3. Smoke on the intended **cloud** agent (Claude / OpenAI / …) — 4 cases must pass  
   Soft cap ≈ **$10** for this step
4. Confirm budget for full run (see estimates below) + Azure judge creds
5. New `output:` dir in `upstream/run.yaml`; `embeddings: true` for serious run
6. Disclose `force_memory_search` + model in `identity()` before submit
7. `prepare` → `ingest` → `evaluate` → `package` only with `--confirm-paid-calls` after approval

---

## Done

- [x] Scaffold `experiments/dolphinbench/` + pin upstream (`PIN` → `81cb6f8`)
- [x] VoltMem persona store (durable DB, freeze / verify, read-only after freeze)
- [x] Participant harness (`voltmem_harness.py`: offline + openai/MCP modes)
- [x] Offline + Ollama `qwen2.5:14b` 4-case suite green
- [x] `voltmem_search` + `force_memory_search` + conflict-aware prompts
- [x] Cost checklist + pause for budget

## Now (when unpaused)

- [ ] Wire preferred cloud provider (Claude via Anthropic or OpenAI-compat gateway)
- [ ] Re-smoke 4 cases on that provider (~$1–10)
- [ ] Set hard USD cap; confirm Azure `AZURE_OPENAI_*` for grading
- [ ] Decide `force_memory_search` policy for leaderboard (disclose in `identity`)

## Next (after smoke on cloud model)

- [ ] Full ingest → evaluate → package
- [ ] Optional: cheap/local ingest + cloud model only on 600 tests
- [ ] Optional: embeddings=true; more buried-rule cases

## Blocked / paused reasons

- No budget for full Claude/OpenAI agent run yet (estimate below)
- OpenAI cloud key: `insufficient_quota` (as of pause)
- Official `evaluate` needs Azure grading creds
- Public runner: full release only (no N-test subset)

## Budget estimates (agent only; grading extra)

| Path | Ballpark |
|------|----------|
| 4-case smoke (cloud) | **~$1–10** |
| Full run, **our thin harness**, Sonnet-class | **~$150–500** typical; hard-stop **~$800** |
| Official Claude Code + Sonnet 5 (leaderboard) | **~$1.1k–$1.8k** — do **not** treat as our target |
| Azure grading | Separate; tens of $ possible — not Claude credit |

VoltMem itself: local / ~$0 memory $. Prefer Haiku or Ollama for ingest if agent budget is tight.

## Findings (carry forward)

| Date | Finding | Action |
|------|---------|--------|
| 2026-12-15 | `qwen2.5:3b` often ignores stored rules | Use ≥14b or cloud Sonnet-class for agent smokes |
| 2026-12-15 | Forced search + conflict prompt → memory→action works locally | Keep as default; disclose on submit |
| 2026-12-15 | Riley has no `place_order` | Coffee case uses Morgan |
| 2026-12-15 | Narrating an action ≠ calling the tool | Assert tool args in smokes |
| 2026-12-15 | Paused for budget | Resume via checklist above |

---

## Run log

### 2026-12-15 — scaffold, suite, pause

```text
Offline 4-case: SMOKE OK
Ollama qwen2.5:14b 4-case: SMOKE OK (~4–5 min)
Cloud OpenAI: insufficient_quota
Full DolphinBench: not started
Paused: revisit when Claude/OpenAI + Azure grading budget available
```

### Template for next runs

```text
### YYYY-MM-DD — <short title>
Command:
Result:
New plan items:
```
