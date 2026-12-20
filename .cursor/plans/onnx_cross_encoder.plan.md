---
name: ONNX / fastembed cross-encoder
overview: "Parked follow-up. Move the optional CrossEncoderVerifier from sentence-transformers/PyTorch to FastEmbed TextCrossEncoder so local pair scoring can share the ONNX runtime. Re-test linking quality. Do not make the cross-encoder the default verifier. Generic HTTP embeddings stays the more urgent product plan after ONNX default embeddings."
todos:
  - id: after-prereqs
    content: "Start only after onnx_default_embeddings has landed (docs-tags + tests-ci). Do not mix this with HTTP embeddings. HTTP remains the next product plan."
    status: completed
  - id: score-probe
    content: "Probe FastEmbed TextCrossEncoder vs sentence-transformers CrossEncoder on the linking pairs: same-pair score correlation, career vs Python/Japanese ranking, CPU/RAM. Record whether Xenova/ms-marco-MiniLM-L-6-v2 is the catalog id for the current ST checkpoint."
    status: completed
  - id: lock-stack
    content: "Lock runtime, catalog model id, extra layout, and cache path. Keep the current pin fastembed>=0.9.1,<0.11 unless the probe proves TextCrossEncoder needs a bump. Do not add Torch."
    status: completed
  - id: verifier-backend
    content: "CrossEncoderVerifier loads FastEmbed TextCrossEncoder by default when fastembed is installed; keep sentence-transformers as compat. Missing FastEmbed/ST raises with the matching extra name."
    status: completed
  - id: linking-retest
    content: "Re-run experiments/cross_encoder_eval.py on both runtimes. DEV-fit only. Held-out 56 frozen. Ranking inversion is a stop. Record ST vs FastEmbed vs Ollama LLM."
    status: completed
  - id: keep-default-verifier
    content: "Auto link_verifier stays LLMLinkVerifier / Ollama at sleeptime. Cross-encoder stays opt-in even if ONNX scores match PyTorch."
    status: completed
  - id: keep-torch-out
    content: "Do not bake the cross-encoder into :latest. Do not reintroduce Torch. embeddings extra may expose TextCrossEncoder; sidecar default must not download or load the CE model."
    status: completed
  - id: docs-tests
    content: "Docs: two MiniLM families (embedder vs cross-encoder), catalog ids, opt-in verifier. Tests with a stub encoder plus an optional FastEmbed load probe. CI stays Torch-free."
    status: completed
isProject: true
---

# ONNX / fastembed cross-encoder

Parked follow-up. Open with the `voltmem` workspace active.

**Do not start until** [`.cursor/plans/onnx_default_embeddings.plan.md`](./onnx_default_embeddings.plan.md) has landed (`docs-tags`, `tests-ci`).

**More urgent sibling:** [`.cursor/plans/generic_http_embeddings.plan.md`](./generic_http_embeddings.plan.md). HTTP embeddings is the next product plan after ONNX default embeddings. This cross-encoder plan is runtime unification for an optional checker.

**Parked follow-up:** [`.cursor/plans/generic_http_link_verifier.plan.md`](./generic_http_link_verifier.plan.md). Document the no-Ollama contract, then add an opt-in HTTP generate verifier. Do not mix into this cross-encoder plan. Start that plan only after `keep-torch-out` and `docs-tests` land.

## Problem

Default embeddings now run on FastEmbed / ONNX MiniLM. The optional pair checker does not:

```266:272:voltmem/verify.py
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "CrossEncoderVerifier needs sentence-transformers "
                    "(pip install voltmem[embeddings-torch])"
                ) from exc
            self._ce = CrossEncoder(self.model_name)
```

That path still wants `embeddings-torch` and PyTorch. The default verifier is already the Ollama LLM at sleeptime, because the MiniLM cross-encoder inverted ranking: Python/Japanese scored above a real career change (`docs/ALLOSTATIC_SURPRISE.md`, `experiments/cross_encoder_eval.py`).

Unifying the local runtime is still useful: one optional ONNX stack, no Torch required to *try* the cheap checker. It is a packaging and eval job. It is not a reason to change the shipped write path.

## Goal

| Mode | Pair checker | Audience |
|---|---|---|
| Default | Ollama `qwen2.5-coder:14b` at sleeptime | Shipped product |
| Opt-in | FastEmbed `TextCrossEncoder` (ONNX) | Local experiment without PyTorch |
| Compat | sentence-transformers `CrossEncoder` | Existing `embeddings-torch` installs |

Same product job as today: embeddings recall, a second stage decides same-fact. **Swap the inference runtime**, then re-measure. Do not assume ONNX scores equal PyTorch scores until the probe says so.

## Non-goals

| Out | Why |
|---|---|
| Making CrossEncoder the default `link_verifier` | Prior eval inverted ranking; LLM had 0 false merges |
| Reusing FastEmbed `TextEmbedding` MiniLM as the checker | Embedder scores one sentence; cross-encoder reads the pair |
| Baking the CE model into `:latest` | Default image stays MiniLM embedder only |
| Reintroducing Torch into `:latest` | Already locked by the ONNX embeddings plan |
| Generic HTTP rerank / TEI `/rerank` | HTTP embeddings is a different plan; remote rerank can wait |
| Tuning the threshold on held-out | `cross_encoder_eval.py` already forbids that |
| Answerability rerank for retrieval (Problem 3) | Separate open problem |

## Probe results

Recorded 2026-12-20 on branch `onnx-cross-encoder` with `experiments/cross_encoder_onnx_probe.py`. FastEmbed 0.10.0, sentence-transformers 5.6.0, Torch present only for the ST side of the probe. 80 linking pairs, `(stored, new)` order.

| Measure | sentence-transformers | FastEmbed |
|---|---|---|
| Model id | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `Xenova/ms-marco-MiniLM-L-6-v2` (catalog listed) |
| Score scale | raw logits, min `-11.299`, max `7.174` | same raw logits |
| Pearson / Spearman | — | `1.0000` / `1.0000` |
| mean / max \|delta\| | — | `0.0000` / `0.0000` |
| Load | 4.43s, RSS 487 MB | 9.61s first fetch, RSS 644 MB |
| Score 80 pairs | 0.93s, 11.7 ms/pair | 0.16s, 2.0 ms/pair |
| Career change | `-6.343` | `-6.343` |
| Python vs Japanese | `2.878` | `2.878` |
| Trap outranks career? | yes | yes |

`Xenova/ms-marco-MiniLM-L-6-v2` is the Transformers.js / ONNX export of the current ST checkpoint. Scores matched to the printed precision, so a FastEmbed port can keep the existing raw-logit DEV threshold path. A follow-up load scored the career pair at `-6.343` with Torch unimported. Ranking inversion is unchanged: Python/Japanese still outranks career change. CE stays opt-in.

## Linking retest

Recorded 2026-12-20. `experiments/cross_encoder_eval.py --backend fastembed` and `--backend sentence-transformers`. DEV threshold fitted only on the 24-pair DEV split, then frozen. Held-out 56 not swept. `remember()` recall used FastEmbed MiniLM at 0.30. Ollama `qwen2.5-coder:14b` re-scored from the existing Battery H cache (`VERIFY_BACKEND=ollama VERIFY_PROMPTS=v2`, 0 new calls).

| Runtime | Career | Python/Japanese | Trap outranks career? | DEV t | Held-out must-link | Held-out false merges | Held-out total |
|---|---|---|---|---|---|---|---|
| FastEmbed CE | `-6.343` | `2.878` | yes | `-1.3023` | 17/28 | 3/28 | 42/56 |
| sentence-transformers CE | `-6.343` | `2.878` | yes | `-1.3023` | 17/28 | 3/28 | 42/56 |
| Ollama `qwen2.5-coder:14b` | — | — | — | — | 21/28 | 0/28 | 49/56 |

Both CE runtimes fail the promotion bar: ranking inverted, 17/28 < 21/28, 3 merges > 2. Stop. Do not retune. CE stays opt-in. Default verifier stays the LLM.

## Default verifier lock

Recorded 2026-12-20. `resolve_link_verifier("auto")` still returns `LLMLinkVerifier` (`qwen2.5-coder:14b`, `/api/generate`). Live writes stay sleeptime (`verify_on_write=False`). Sidecar `MemoryPool` inherits that auto path and does not import `CrossEncoderVerifier`. Callers still opt in by passing a fitted `CrossEncoderVerifier`.

While locking the sidecar path, `create_memory(ollama_url=..., llm_model=...)` was not forwarding those values to `MemoryLayer`, so the auto verifier stayed on `http://localhost:11434` even when `VOLTMEM_OLLAMA_URL` was set. That wiring is now forwarded. The embedder already honored the same URL.

## Image lock

Recorded 2026-12-20. Default `Dockerfile` still installs `.[sidecar,embeddings]`, bakes only `sentence-transformers/all-MiniLM-L6-v2`, and asserts Torch and sentence-transformers are absent. After bake, `/opt/fastembed_cache` contains `models--qdrant--all-minilm-l6-v2-onnx` and no `ms-marco` / Xenova entry. Sidecar `MemoryPool` startup does not import `fastembed.rerank.cross_encoder`. CI and publish probes repeat the cache and Torch checks. Local image `voltmem-sidecar:ci` passed that probe.

## Docs and tests

Recorded 2026-12-20. README, `docs/SIDECAR.md`, and `sidecar/README.md` name both MiniLM families: embedder `sentence-transformers/all-MiniLM-L6-v2` and FastEmbed checker `Xenova/ms-marco-MiniLM-L-6-v2`. README also names the sentence-transformers compat id. The cross-encoder stays opt-in; sidecar has no env for it. Stub-encoder tests stay in `tests/test_voltmem.py`. FastEmbed and ST load probes stay in `tests/test_embeddings.py` and skip when that runtime is absent. CI still installs `embeddings,sidecar` only and asserts Torch is absent.

## Locked stack

Locked 2026-12-20 after the score probe. Implementation follows this table.

| Decision | Lock |
|---|---|
| Runtime | FastEmbed `TextCrossEncoder` on ONNX Runtime CPU. Import `from fastembed.rerank.cross_encoder import TextCrossEncoder`. |
| Catalog model id | `Xenova/ms-marco-MiniLM-L-6-v2`. Same checkpoint as ST `cross-encoder/ms-marco-MiniLM-L-6-v2`. Do not use the embedder id `sentence-transformers/all-MiniLM-L6-v2`. |
| Load order | FastEmbed first when installed. sentence-transformers remains compat when FastEmbed is absent. Injectable stub encoder stays for unit tests. |
| Scores | Raw logits. Keep the existing DEV-fitted threshold path. No 0–1 mapping. |
| Pin | Keep `fastembed>=0.9.1,<0.11`. Probe ran on 0.10.0. 0.9.1 already ships `TextCrossEncoder` and this catalog id. 0.10.0 needs Python `>=3.11`; 3.10 keeps 0.9.x under the current pin. No bump. |
| Extra | `embeddings` already installs FastEmbed. No new extra. `embeddings-torch` stays for ST compat. |
| Cache | Same FastEmbed cache as the embedder: `FASTEMBED_CACHE_PATH`, else `$TMPDIR/fastembed_cache`. Sidecar image keeps `/opt/fastembed_cache`. |
| Image | `:latest` still bakes only the MiniLM embedder. First opt-in CE load may download `Xenova/ms-marco-MiniLM-L-6-v2` into that cache. Do not add Torch. |
| Default verifier | Unchanged: auto stays `LLMLinkVerifier`. CE stays opt-in. |

## Current facts

Recorded 2026-12-19 on branch `onnx-default-embeddings`. These are starting notes; the locked stack above supersedes them.

| Fact | Note |
|---|---|
| Shipped CE model | `cross-encoder/ms-marco-MiniLM-L-6-v2` via sentence-transformers |
| FastEmbed catalog candidate | `Xenova/ms-marco-MiniLM-L-6-v2` (~0.08 GB, Apache-2.0) |
| FastEmbed import | `from fastembed.rerank.cross_encoder import TextCrossEncoder` — not exported from `fastembed` top level in 0.10.0 |
| Pair API | `rerank(query, documents)` and `rerank_pairs([(a, b), ...])` |
| Score shape | FastEmbed examples return raw logits (e.g. `-11.48`, `5.47`), not a 0–1 cosine |
| Package pin today | `fastembed>=0.9.1,<0.11` |
| Default verifier | `resolve_link_verifier("auto")` → `LLMLinkVerifier` |

`sentence-transformers/` in the FastEmbed *embedder* id is a publisher prefix. The cross-encoder catalog id is a different string (`Xenova/...`). Docs must keep those apart.

## Design notes

### Two MiniLM families

- **Embedder:** `all-MiniLM-L6-v2` — one text → 384-d vector. Search / recall.
- **Cross-encoder:** `ms-marco-MiniLM-L-6-v2` — two texts → one relevance score. Optional pair check.

Same “MiniLM” nickname. Different checkpoints. FastEmbed needs the cross-encoder catalog name explicitly, same lesson as not taking BGE as the embedder default.

### Runtime vs quality

A FastEmbed port can succeed as packaging and still fail as a verifier. The eval script already has the stop rule: if Python/Japanese outranks career change, stop. Do not retune.

Pass for *this plan* is:

1. FastEmbed CE loads with no Torch.
2. Linking battery is re-run and recorded against the old ST CE and the Ollama LLM.
3. Default verifier stays the LLM, even if ONNX CE matches ST CE.

The old CE pass bar (`≥21/28` must-link, `≤2` false merges, trap must not outrank career) remains the quality bar for *promoting* CE. Matching that bar still does not automatically replace the LLM.

### Extra / image layout

- `embeddings` already installs FastEmbed. `TextCrossEncoder` can live there without a new extra.
- `:latest` must not download or load the CE model at startup.
- `embeddings-torch` stays for sentence-transformers compat and experiments.
- CI default install stays Torch-free.

Optional later: a sidecar env to select the verifier. Out of scope unless the retest somehow beats the LLM *and* a later decision asks for it.

## Implementation sketch

1. Score probe: ST vs FastEmbed on the linking pairs + the two named traps. Note catalog id, score scale, load time.  
2. Lock stack in this file.  
3. `CrossEncoderVerifier`: prefer FastEmbed, keep ST compat, keep injectable stub encoder for unit tests.  
4. Re-run `experiments/cross_encoder_eval.py` for both runtimes. Keep embedder on FastEmbed MiniLM for the `remember()` path.  
5. Docs + tests. No `:latest` CE bake.

## Success criteria

- [x] FastEmbed `TextCrossEncoder` scores pairs with Torch absent — career pair scored `-6.343` with `torch` and `sentence_transformers` unimported  
- [x] sentence-transformers CE still works when `embeddings-torch` is installed  
- [x] Linking retest recorded: ST CE, FastEmbed CE, Ollama LLM  
- [x] Ranking inversion, if still present, is reported and CE stays opt-in  
- [x] Auto verifier remains `LLMLinkVerifier`  
- [x] `:latest` still has no Torch and does not load the CE model  
- [x] HTTP embeddings plan remains separate  
- [x] Docs name both MiniLM families and keep the cross-encoder opt-in  

## Decisions locked

- Catalog model id: `Xenova/ms-marco-MiniLM-L-6-v2`.
- FastEmbed first when both runtimes are installed; ST remains compat.
- Raw logits + DEV-fitted threshold. No 0–1 mapping.
- Keep `fastembed>=0.9.1,<0.11`. No pin bump.  
