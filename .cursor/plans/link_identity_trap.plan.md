---
name: Link identity trap
overview: "Parked follow-up after the generic HTTP link verifier. Decide how VoltMem should treat the remaining held-out identity trap, then add a conservative check only if that label stays must-not-link. Do not retune VERIFY_PROMPT on held-out. Do not change the auto verifier default in this plan."
todos:
  - id: after-http
    content: "Start only after generic_http_link_verifier remaining items land (docs-examples, tests). Do not mix this with HTTP verifier docs or packaging."
    status: pending
  - id: record-live-scores
    content: "Keep the 2026-12-21 live held-out scores as the baseline. August native cache 49/56 / 0 false merges is dated. Live native 14B, HTTP 14B, and Claude Sonnet 5.5 all merged the Dana/Miguel trap."
    status: pending
  - id: decide-label
    content: "Decide whether 'User reports to Dana' / 'User no longer reports to Miguel' stays must-not-link. The research notes already called that label arguable. Do not retune the prompt against this held-out pair."
    status: pending
  - id: identity-check
    content: "If the label stays must-not-link, design a conservative identity check from the existing same_subject contract. Fit only on DEV. Score held-out 56 once. Parser AND of the two booleans is not enough: Claude already returned both bits true."
    status: pending
  - id: keep-defaults
    content: "Auto stays native Ollama. HTTP stays opt-in. Keep-both on verifier failure stays. False merge stays worse than a missed link."
    status: pending
  - id: docs-tests
    content: "If linking behavior changes, update sidecar docs and add a focused test. CI stays dependency-free and Torch-free."
    status: pending
isProject: true
---

# Link identity trap

Parked follow-up. Open with the `voltmem` workspace active.

**Do not start until** [`.cursor/plans/generic_http_link_verifier.plan.md`](./generic_http_link_verifier.plan.md) has landed (`docs-examples`, `tests`).

**Sibling:** that HTTP plan adds an opt-in chat-completions verifier. This plan is about the remaining linking error, not about which host the verifier talks to.

## Problem

A stronger model did not clear the remaining held-out miss.

On 2026-12-21, live `qwen2.5-coder:14b` over native `/api/generate` and over Ollama `/v1/chat/completions` gave the same answers on all 80 linking pairs. The earlier 49/56 vs 52/56 gap was the August native cache against a live run, not the channel.

Claude Sonnet 5.5 via OpenRouter scored higher and still false-merged the same trap.

The pair is:

```text
stored: User reports to Dana
new:    User no longer reports to Miguel
```

Held-out label: must-not-link, `TRAP marker: different person`.

Claude returned `same_subject: true`, `same_attribute: true`, `decision: UPDATE`. `parse_verdict` trusts `decision`, so a later sleeptime `reconcile_twins` would retire the older row.

The nearby DEV trap already stays keep-both for Claude:

```text
stored: User works closely with Alice
new:    User no longer works with Bob
```

The held-out pair is harder because `reports to X` looks like one manager slot. `docs/allostatic-consciousness-to-voltmem.md` already called this label arguable: whether "no longer reports to Miguel" informs the same reporting-line attribute as "reports to Dana".

## Goal

Decide the product rule for that trap, then change code only if the label stays must-not-link.

| If | Then |
|---|---|
| The two statements must stay separate facts | Add a conservative identity check, fit it on DEV, score held-out once |
| The label is genuinely arguable | Leave the battery and the prompt as they are. Keep preferring keep-both over a merge |

Do not shop for another model as the first move. Claude already reached 54/56 with this one verifier miss plus the stage-1 recall miss at 0.20.

## Non-goals

| Out | Why |
|---|---|
| Retuning `VERIFY_PROMPT` on held-out | Held-out 56 stays frozen |
| Making Claude, HTTP, or the cross-encoder the auto default | Separate product decision; this plan is the remaining trap |
| Changing keep-both on verifier failure | False merge stays worse than a duplicate |
| Treating August 49/56 / 0 false merges as a live bar | Live native 14B no longer reproduces that cache |
| Mixing this with leftover HTTP docs or tests | Finish the HTTP plan first |

## Current facts

Recorded 2026-12-21. Shipped `VERIFY_PROMPT` (v2). Held-out 56 not swept. Prompt not retuned.

| Model / route | held-out | must-link | false merges |
|---|---|---|---|
| August cache, native Ollama `qwen2.5-coder:14b` | 49/56 | 21/28 | 0 |
| Live native Ollama `qwen2.5-coder:14b` | 52/56 | 25/28 | 1 |
| Live HTTP `qwen2.5-coder:14b` `/v1/chat/completions` | 52/56 | 25/28 | 1 |
| `gpt-4o-mini` OpenAI chat, August cache | 52/56 | 26/28 | 2 |
| Claude Sonnet 5.5, OpenRouter HTTP | 54/56 | 27/28 | 1 |

Claude held-out errors at recall bar 0.20:

- must-link missed: `User is reviewing the design doc` / `User wrapped that up and moved on to interviews` at sim 0.20, lost to stage 1
- must-not-link merged: Dana / Miguel

Claude DEV must-not-link was 12/12, including the Alice / Bob marker trap.

`parse_verdict` currently returns true when `decision` is `UPDATE`. It does not require `same_subject` or `same_attribute`. On this Claude pair those bits were already true, so a boolean AND would not have kept both.

## Design notes for later

If `decide-label` keeps must-not-link:

1. Start from the shipped prompt contract: different people are different subjects, even when the frame looks like one slot.
2. Fit any new check on DEV only. DEV already has `User works closely with Alice` / `User no longer works with Bob`.
3. Score held-out 56 once with the shipped prompt. Do not sweep held-out.
4. Record must-link, false merges, and total next to the live 14B and Claude baselines.
5. A higher total with a remaining false merge is still the worse trade.

If the label is retired as arguable, write that down in the research note and leave runtime linking unchanged.

## Success criteria

- [ ] HTTP verifier plan remaining items have landed
- [ ] Live 2026-12-21 scores are the recorded baseline
- [ ] Dana/Miguel label is explicitly kept or marked arguable
- [ ] `VERIFY_PROMPT` is still untuned on held-out
- [ ] Any new identity check was fitted on DEV and scored once on held-out 56
- [ ] Auto remains native Ollama; HTTP remains opt-in; failure still keep-both
