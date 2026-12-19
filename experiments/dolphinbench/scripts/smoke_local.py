#!/usr/bin/env python3
"""Local buried-rule smokes for VoltMem × DolphinBench harness.

Not the official 600-task release. Validates memory → correct tool action on
a few scripted conflict/preference cases.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream"
SCRIPTS = Path(__file__).resolve().parent

os.chdir(UPSTREAM)
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(SCRIPTS))

from harness.adapter import Interaction  # noqa: E402
from smoke_cases import CASES, SmokeCase  # noqa: E402
from voltmem_harness import BenchmarkHarness  # noqa: E402


def _apps_stub(work_dir: Path, persona: str) -> dict:
    from examples.offline_adapter import OfflineAdapter
    from harness.runner import ROOT as BENCH_ROOT, Runner

    runner = Runner(
        {},
        work_dir,
        OfflineAdapter({}, work_dir),
        identity={"smoke": True},
        release_root=BENCH_ROOT,
    )
    return runner._apps("tests", persona, "smoke-001", {"mock_state": {}})


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def _used_voltmem_search(messages: list[dict]) -> bool:
    return any(
        (call.get("function") or {}).get("name") == "voltmem_search"
        for msg in messages
        for call in (msg.get("tool_calls") or [])
    )


def run_case(case: SmokeCase, *, mode: str) -> None:
    print(f"\n=== case {case.id}: {case.title} ===")
    with tempfile.TemporaryDirectory(prefix=f"voltmem-smoke-{case.id}-") as tmp:
        work = Path(tmp)
        harness = BenchmarkHarness(
            {
                "mode": mode,
                "embeddings": False,
                "top_k": 5,
                "max_tool_rounds": 8,
            },
            work,
        )
        apps = _apps_stub(work, case.persona)

        for i, (when, message) in enumerate(case.memories, start=1):
            ingest = Interaction(
                persona=case.persona,
                phase="ingestion",
                interaction_id=f"{i:06d}",
                message=message,
                narrative_time=when,
                apps=apps,
                work_dir=work,
            )
            rec = harness.run_interaction(ingest)
            print(
                f"ingest[{i}]:",
                (rec.messages[-1].get("content") or "")[:72],
            )

        checkpoint = harness.freeze(case.persona)
        harness.verify_checkpoint(case.persona, checkpoint)
        print("freeze/verify: ok; items=", checkpoint.get("item_count"))

        try:
            harness.store.remember(case.persona, "should fail")
            raise AssertionError("write after freeze succeeded")
        except Exception as exc:
            if "write after freeze succeeded" in str(exc):
                raise
            print("read-only guard:", type(exc).__name__)

        test = Interaction(
            persona=case.persona,
            phase="tests",
            interaction_id="001",
            message=case.test_message,
            narrative_time=case.test_time,
            apps=apps,
            work_dir=work,
        )
        rec2 = harness.run_interaction(test)
        body = rec2.messages[-1].get("content") or ""
        print("assistant:", body[:220].replace("\n", " "))
        if mode == "openai":
            print("voltmem_search used:", _used_voltmem_search(rec2.messages))
        case.check(mode, rec2.messages)
        print(f"PASS {case.id}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openai",
        action="store_true",
        help="Run agent loop via OpenAI-compatible API (loads repo .env if needed)",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="cases",
        help="Case id to run (repeatable). Default: all",
    )
    args = parser.parse_args()

    if not UPSTREAM.is_dir():
        print("Missing upstream/. Run experiments/dolphinbench/setup.sh first.", file=sys.stderr)
        return 1

    mode = "openai" if args.openai else "offline"
    if mode == "openai":
        _load_dotenv(ROOT.parents[1] / ".env")
        _load_dotenv(ROOT / ".env")
        if not os.environ.get("OPENAI_API_KEY"):
            print("OPENAI_API_KEY required for --openai", file=sys.stderr)
            return 1

    selected = CASES
    if args.cases:
        wanted = set(args.cases)
        selected = [c for c in CASES if c.id in wanted]
        missing = wanted - {c.id for c in selected}
        if missing:
            print(f"unknown case ids: {sorted(missing)}", file=sys.stderr)
            return 1

    print(f"mode={mode} cases={[c.id for c in selected]}")

    failed: list[str] = []
    for case in selected:
        try:
            run_case(case, mode=mode)
        except Exception as exc:
            failed.append(case.id)
            print(f"FAIL {case.id}: {exc}", file=sys.stderr)

    print()
    if failed:
        print(f"SMOKE FAILED ({mode}): {failed}", file=sys.stderr)
        return 1
    print(f"SMOKE OK ({mode}): {[c.id for c in selected]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
