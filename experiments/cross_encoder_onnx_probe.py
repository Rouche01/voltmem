"""
Score probe: FastEmbed TextCrossEncoder vs sentence-transformers CrossEncoder.
=============================================================================

Same linking pairs, same (stored, new) order. Records catalog id, score scale,
same-pair correlation, career vs Python/Japanese ranking, load time, and RSS.

This is a measurement script. It does not change CrossEncoderVerifier.

Run:
    .venv/bin/python experiments/cross_encoder_onnx_probe.py
"""

from __future__ import annotations

import math
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from linking_pairs import SPLITS  # noqa: E402

ST_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FE_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

CAREER = (
    "User works as a data analyst",
    "User explicitly said they changed careers and now work as a nurse",
)
PYTHON_JA = (
    "User is proficient in Python",
    "User is proficient in Japanese",
)


def _rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def _pairs():
    rows = []
    for split, (pos, neg) in SPLITS.items():
        if split == "all":
            continue
        for stored_domain, stored, new_domain, new, note in pos:
            rows.append((split, "must-link", stored, new, note))
        for stored_domain, stored, new_domain, new, note in neg:
            rows.append((split, "must-not", stored, new, note))
    return rows


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return float("nan")
    return num / (dx * dy)


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float:
    return _pearson(_rank(xs), _rank(ys))


def _summarize(name: str, scores: list[float]) -> None:
    print(
        f"  {name:<12} n={len(scores)}  min={min(scores):8.3f}  "
        f"max={max(scores):8.3f}  mean={sum(scores) / len(scores):8.3f}"
    )


def main() -> None:
    print("=" * 84)
    print("CROSS-ENCODER SCORE PROBE — ST vs FastEmbed")
    print("=" * 84)

    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers missing; pip install voltmem[embeddings-torch]"
        ) from exc
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError as exc:
        raise SystemExit("fastembed TextCrossEncoder missing") from exc

    catalog = [
        m["model"] if isinstance(m, dict) else getattr(m, "model", str(m))
        for m in TextCrossEncoder.list_supported_models()
    ]
    print(f"  ST checkpoint     {ST_MODEL}")
    print(f"  FastEmbed catalog {FE_MODEL}  listed={FE_MODEL in catalog}")
    print(f"  supported CE      {', '.join(catalog)}")

    rss0 = _rss_mb()
    t0 = time.perf_counter()
    st = CrossEncoder(ST_MODEL)
    st_load = time.perf_counter() - t0
    rss_st = _rss_mb()
    print(f"  ST load           {st_load:.2f}s  RSS {rss_st:.0f} MB  (delta {rss_st - rss0:.0f})")

    t1 = time.perf_counter()
    fe = TextCrossEncoder(model_name=FE_MODEL)
    fe_load = time.perf_counter() - t1
    rss_fe = _rss_mb()
    print(f"  FastEmbed load    {fe_load:.2f}s  RSS {rss_fe:.0f} MB  (delta {rss_fe - rss_st:.0f})")

    rows = _pairs()
    pairs = [(stored, new) for _split, _kind, stored, new, _note in rows]

    t2 = time.perf_counter()
    st_scores = [float(x) for x in st.predict(pairs)]
    st_s = time.perf_counter() - t2

    t3 = time.perf_counter()
    fe_scores = [float(x) for x in fe.rerank_pairs(pairs)]
    fe_s = time.perf_counter() - t3

    n = len(pairs)
    print(f"  scored {n} linking pairs")
    print(f"  ST time           {st_s:.2f}s  ({(st_s / n) * 1000:.1f} ms/pair)")
    print(f"  FastEmbed time    {fe_s:.2f}s  ({(fe_s / n) * 1000:.1f} ms/pair)")
    _summarize("ST", st_scores)
    _summarize("FastEmbed", fe_scores)
    print(f"  Pearson r         {_pearson(st_scores, fe_scores):.4f}")
    print(f"  Spearman rho      {_spearman(st_scores, fe_scores):.4f}")

    abs_delta = [abs(a - b) for a, b in zip(st_scores, fe_scores)]
    print(f"  mean |delta|      {sum(abs_delta) / n:.4f}")
    print(f"  max |delta|       {max(abs_delta):.4f}")

    st_career = float(st.predict([(CAREER[0], CAREER[1])])[0])
    st_trap = float(st.predict([(PYTHON_JA[0], PYTHON_JA[1])])[0])
    fe_career = float(next(iter(fe.rerank_pairs([(CAREER[0], CAREER[1])]))))
    fe_trap = float(next(iter(fe.rerank_pairs([(PYTHON_JA[0], PYTHON_JA[1])]))))

    print("\n  ranking check (do not retune if inverted):")
    print(f"    ST career                 {st_career:8.3f}")
    print(f"    ST Python vs Japanese     {st_trap:8.3f}")
    print(f"    ST trap outranks career?  {st_trap > st_career}")
    print(f"    FE career                 {fe_career:8.3f}")
    print(f"    FE Python vs Japanese     {fe_trap:8.3f}")
    print(f"    FE trap outranks career?  {fe_trap > fe_career}")

    print("\n  largest absolute score gaps:")
    ranked = sorted(
        zip(abs_delta, st_scores, fe_scores, rows),
        key=lambda item: item[0],
        reverse=True,
    )
    for delta, st_s, fe_s, (split, kind, _st, _nt, note) in ranked[:8]:
        print(f"    |d|={delta:7.3f}  ST={st_s:8.3f}  FE={fe_s:8.3f}  {split} {kind}  {note}")


if __name__ == "__main__":
    main()
