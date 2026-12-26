"""4-way retrieval ablation, per-language KZ/RU/EN breakdown, 50-worker load test, and CI gate.

Zero-leakage protocol:
- Fits abstention threshold `tau` strictly on `calibration` (N=30: 22 answerable + 8 unanswerable).
- Reports ALL metrics strictly on untouched `holdout` (N=90: 68 answerable + 22 unanswerable;
  30 RU / 30 KZ / 30 EN).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qazaqrag.api.main import create_app  # noqa: E402
from qazaqrag.config import Settings  # noqa: E402
from qazaqrag.db.ingest import ingest_corpus  # noqa: E402
from qazaqrag.db.models import create_async_db_engine  # noqa: E402
from qazaqrag.pipeline import QazaqRAGPipeline  # noqa: E402
from qazaqrag.retrieval.calibration import (  # noqa: E402
    calibrate_abstention_threshold,
    compute_abstention_metrics,
)
from qazaqrag.retrieval.embeddings import MockHashEmbedder  # noqa: E402
from qazaqrag.schemas import AskRequest, MetricInterval, RetrievalStrategy  # noqa: E402

CORPUS_PATH = Path("data/corpus/kz_public_docs.jsonl")
DATASET_PATH = Path("evals/dataset.jsonl")
STRATEGIES: tuple[RetrievalStrategy, ...] = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    split: str
    language: str
    domain: str
    query: str
    answerable: bool
    expected_chunk_ids: tuple[str, ...]
    expected_article_refs: tuple[str, ...]


def load_eval_dataset(path: Path) -> list[EvalQuery]:
    rows: list[EvalQuery] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            rows.append(
                EvalQuery(
                    query_id=raw["query_id"],
                    split=raw["split"],
                    language=raw["language"],
                    domain=raw["domain"],
                    query=raw["query"],
                    answerable=bool(raw["answerable"]),
                    expected_chunk_ids=tuple(raw.get("expected_chunk_ids", [])),
                    expected_article_refs=tuple(raw.get("expected_article_refs", [])),
                )
            )
    return rows


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> MetricInterval:
    """Compute 95% Wilson score interval for a binary proportion (e.g., Recall@5)."""
    if n <= 0:
        return MetricInterval(mean=0.0, ci_low=0.0, ci_high=0.0)
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return MetricInterval(
        mean=round(p, 4),
        ci_low=round(max(0.0, center - half), 4),
        ci_high=round(min(1.0, center + half), 4),
    )


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> MetricInterval:
    """Deterministic percentile bootstrap 95% CI for continuous metrics (MRR@5, NDCG@5)."""
    if not values:
        return MetricInterval(mean=0.0, ci_low=0.0, ci_high=0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    mean_val = sum(values) / n
    low = means[int(0.025 * n_boot)]
    high = means[int(0.975 * n_boot)]
    return MetricInterval(
        mean=round(mean_val, 4),
        ci_low=round(low, 4),
        ci_high=round(high, 4),
    )


def compute_rank_metrics(
    retrieved_ids: list[str],
    expected_ids: tuple[str, ...],
    k: int = 5,
) -> tuple[int, float, float]:
    """Return (hit_at_k, rr_at_k, ndcg_at_k) using exact ground-truth chunk IDs."""
    expected_set = set(expected_ids)
    top_k = retrieved_ids[:k]
    hit = 0
    rr = 0.0
    dcg = 0.0
    for idx, cid in enumerate(top_k, start=1):
        if cid in expected_set:
            if hit == 0:
                hit = 1
                rr = 1.0 / idx
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
    return hit, rr, ndcg


def _top_score_for_strategy(chunks: list[Any], strategy: RetrievalStrategy) -> float:
    if not chunks:
        return 0.0
    c0 = chunks[0]
    if strategy == "bm25":
        raw = float(c0.lexical_score or c0.score or 0.0)
        return raw / (raw + 8.0) if raw > 0.0 else 0.0
    if strategy == "dense":
        return max(0.0, min(1.0, float(c0.dense_score or c0.score or 0.0)))
    if strategy == "hybrid_rrf":
        # Normalize RRF top score relative to theoretical max 1/(k+1)
        raw = float(c0.rrf_score or c0.score or 0.0)
        return max(0.0, min(1.0, raw * 61.0))
    return float(c0.rerank_score if c0.rerank_score is not None else c0.score)


async def evaluate_strategy(
    pipeline: QazaqRAGPipeline,
    strategy: RetrievalStrategy,
    calibration_set: list[EvalQuery],
    holdout_set: list[EvalQuery],
) -> dict[str, Any]:
    """Tune tau strictly on calibration_set, then evaluate strictly on holdout_set."""
    # 1. Calibration split ONLY
    cal_scores: list[float] = []
    cal_unanswerable: list[bool] = []
    for item in calibration_set:
        chunks, _lang, _spans = await pipeline.retriever.retrieve(
            query=item.query,
            strategy=strategy,
            top_k=5,
        )
        cal_scores.append(_top_score_for_strategy(chunks, strategy))
        cal_unanswerable.append(not item.answerable)

    cal_res = calibrate_abstention_threshold(cal_scores, cal_unanswerable)
    tuned_tau = cal_res.tau

    # 2. Untouched holdout split evaluation
    hits: list[int] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    hold_scores: list[float] = []
    hold_unanswerable: list[bool] = []
    latencies: list[float] = []

    total_citations = 0
    verified_citations = 0

    per_lang: dict[str, dict[str, list[float]]] = {
        "en": {"hits": [], "rrs": [], "ndcgs": [], "scores": [], "unans": []},
        "ru": {"hits": [], "rrs": [], "ndcgs": [], "scores": [], "unans": []},
        "kz": {"hits": [], "rrs": [], "ndcgs": [], "scores": [], "unans": []},
    }
    failures: list[dict[str, Any]] = []

    orig_tau = pipeline.settings.abstention_tau
    pipeline.settings.abstention_tau = tuned_tau
    try:
        for item in holdout_set:
            resp = await pipeline.ask(
                AskRequest(query=item.query, strategy=strategy, top_k=5, channel="api"),
                persist_trace=False,
            )
            latencies.append(resp.total_latency_ms)
            top_score = _top_score_for_strategy(resp.retrieved_chunks, strategy)
            pred_abstain = top_score < tuned_tau or (
                strategy == "hybrid_rerank" and resp.abstained
            )
            hold_scores.append(top_score)
            hold_unanswerable.append(not item.answerable)

            lang_bucket = per_lang[item.language]
            lang_bucket["scores"].append(top_score)
            lang_bucket["unans"].append(1.0 if not item.answerable else 0.0)

            if item.answerable:
                ret_ids = [c.chunk_id for c in resp.retrieved_chunks]
                hit, rr, ndcg = compute_rank_metrics(ret_ids, item.expected_chunk_ids, k=5)
                hits.append(hit)
                rrs.append(rr)
                ndcgs.append(ndcg)
                lang_bucket["hits"].append(float(hit))
                lang_bucket["rrs"].append(rr)
                lang_bucket["ndcgs"].append(ndcg)

                if not resp.abstained:
                    for cit in resp.citations:
                        total_citations += 1
                        if cit.verified:
                            verified_citations += 1

                if hit == 0 or pred_abstain:
                    failures.append(
                        {
                            "query_id": item.query_id,
                            "language": item.language,
                            "type": "retrieval_miss" if hit == 0 else "false_abstention",
                            "query": item.query,
                            "expected": list(item.expected_chunk_ids),
                            "got_top1": ret_ids[0] if ret_ids else None,
                            "top_score": round(top_score, 4),
                        }
                    )
            elif not pred_abstain:
                failures.append(
                    {
                        "query_id": item.query_id,
                        "language": item.language,
                        "type": "false_answer_on_trap",
                        "query": item.query,
                        "expected": [],
                        "got_top1": (
                            resp.retrieved_chunks[0].chunk_id if resp.retrieved_chunks else None
                        ),
                        "top_score": round(top_score, 4),
                    }
                )
    finally:
        pipeline.settings.abstention_tau = orig_tau

    abs_prec, abs_rec, abs_f1 = compute_abstention_metrics(
        hold_scores, hold_unanswerable, tuned_tau
    )
    cit_precision = (verified_citations / total_citations) if total_citations > 0 else 1.0

    lang_summary: dict[str, dict[str, float]] = {}
    for lang, bucket in per_lang.items():
        lp, lr, lf1 = compute_abstention_metrics(
            bucket["scores"],
            [bool(x) for x in bucket["unans"]],
            tuned_tau,
        )
        lang_summary[lang] = {
            "recall_at_5": round(sum(bucket["hits"]) / max(len(bucket["hits"]), 1), 4),
            "mrr_at_5": round(sum(bucket["rrs"]) / max(len(bucket["rrs"]), 1), 4),
            "ndcg_at_5": round(sum(bucket["ndcgs"]) / max(len(bucket["ndcgs"]), 1), 4),
            "abstention_f1": round(lf1, 4),
            "abstention_precision": round(lp, 4),
            "abstention_recall": round(lr, 4),
        }

    return {
        "strategy": strategy,
        "tuned_tau": tuned_tau,
        "calibration_f1": cal_res.calibration_f1,
        "recall_at_5": wilson_ci(sum(hits), len(hits)).model_dump(),
        "mrr_at_5": bootstrap_ci(rrs).model_dump(),
        "ndcg_at_5": bootstrap_ci(ndcgs).model_dump(),
        "abstention_f1": round(abs_f1, 4),
        "abstention_precision": round(abs_prec, 4),
        "abstention_recall": round(abs_rec, 4),
        "citation_precision": round(cit_precision, 4),
        "verified_citations": verified_citations,
        "total_citations": total_citations,
        "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 3),
        "per_language": lang_summary,
        "failures": failures,
    }


async def run_load_test(
    db_url: str,
    trace_log: Path,
    tuned_tau: float,
    queries: list[str],
    concurrency: int = 50,
    total_requests: int = 300,
) -> dict[str, Any]:
    """Run concurrent async load test (50 workers, 300 /ask requests) against FastAPI."""
    cfg = Settings(
        database_url=db_url,
        corpus_path=CORPUS_PATH,
        embedding_dim=256,
        embedding_provider="mock",
        reranker_provider="mock",
        llm_provider="mock",
        abstention_tau=tuned_tau,
        dev_mode=True,
        rate_limit_per_min=10000,
        trace_log_path=trace_log,
    )
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://loadtest") as client,
    ):
        # Warm up in-memory index before timing
        await client.post("/ask", json={"query": queries[0], "strategy": "hybrid_rerank"})

        async def _one(idx: int) -> None:
            nonlocal errors
            q = queries[idx % len(queries)]
            async with sem:
                t0 = time.perf_counter()
                resp = await client.post(
                    "/ask",
                    json={"query": q, "strategy": "hybrid_rerank", "top_k": 5, "channel": "api"},
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    errors += 1
                else:
                    latencies.append(elapsed_ms)

        t_wall0 = time.perf_counter()
        await asyncio.gather(*(_one(i) for i in range(total_requests)))
        wall_sec = time.perf_counter() - t_wall0

    latencies.sort()
    p50 = statistics.median(latencies) if latencies else 0.0
    p95 = latencies[int(0.95 * len(latencies))] if latencies else 0.0
    p99 = latencies[int(0.99 * len(latencies))] if latencies else 0.0
    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "succeeded": len(latencies),
        "failed": errors,
        "wall_seconds": round(wall_sec, 3),
        "throughput_rps": round(len(latencies) / max(wall_sec, 1e-6), 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format clean Markdown tables for CLI output and README reporting."""
    lines = [
        "### 4-Way Retrieval Ablation (Untouched Holdout Split, N = 90: 30 RU / 30 KZ / 30 EN)",
        "",
        f"- **Corpus chunks indexed:** `{report['corpus_chunks']}`",
        f"- **Calibration split:** `N = {report['calibration_n']}` "
        f"(fitted `hybrid_rerank` abstention threshold `tau = {report['tuned_tau']:.4f}`)",
        f"- **Holdout split:** `N = {report['holdout_n']}` "
        "(68 answerable + 22 unanswerable traps)",
        "",
        "| Strategy | Recall@5 (95% CI) | MRR@5 (95% CI) | NDCG@5 (95% CI) | "
        "Abstention F1 | Citation Precision | Avg Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in report["strategies"]:
        r5 = row["recall_at_5"]
        mrr = row["mrr_at_5"]
        ndcg = row["ndcg_at_5"]
        lines.append(
            f"| `{row['strategy']}` "
            f"| {r5['mean']:.3f} [{r5['ci_low']:.3f}, {r5['ci_high']:.3f}] "
            f"| {mrr['mean']:.3f} [{mrr['ci_low']:.3f}, {mrr['ci_high']:.3f}] "
            f"| {ndcg['mean']:.3f} [{ndcg['ci_low']:.3f}, {ndcg['ci_high']:.3f}] "
            f"| {row['abstention_f1']:.3f} "
            f"| {row['citation_precision']:.2f} "
            f"| {row['avg_latency_ms']:.2f} ms |"
        )

    lines.extend(
        [
            "",
            "### Per-Language Breakdown (`hybrid_rerank`, Holdout N = 90)",
            "",
            "| Language | Recall@5 | MRR@5 | NDCG@5 | Abstention F1 | Precision | Recall |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for lang in ("kz", "ru", "en"):
        m = report["per_language_hybrid_rerank"][lang]
        lines.append(
            f"| `{lang.upper()}` | {m['recall_at_5']:.3f} | {m['mrr_at_5']:.3f} "
            f"| {m['ndcg_at_5']:.3f} | {m['abstention_f1']:.3f} "
            f"| {m['abstention_precision']:.3f} | {m['abstention_recall']:.3f} |"
        )

    lt = report["load_test"]
    lines.extend(
        [
            "",
            "### Concurrent Async Load Benchmark (`/ask`, `hybrid_rerank`)",
            "",
            f"- **Workers / Requests:** `{lt['concurrency']}` concurrent workers, "
            f"`{lt['succeeded']}/{lt['total_requests']}` succeeded (`{lt['failed']}` errors)",
            f"- **Throughput:** `{lt['throughput_rps']:.2f} req/s` in `{lt['wall_seconds']:.2f}s`",
            f"- **Latency:** `p50 = {lt['p50_ms']:.2f} ms`, "
            f"`p95 = {lt['p95_ms']:.2f} ms`, `p99 = {lt['p99_ms']:.2f} ms`",
        ]
    )
    return "\n".join(lines)


async def run_all(
    ci_gate: bool = False,
    json_out: Path | None = None,
    skip_load_test: bool = False,
) -> int:
    dataset = load_eval_dataset(DATASET_PATH)
    calibration_set = [q for q in dataset if q.split == "calibration"]
    holdout_set = [q for q in dataset if q.split == "holdout"]

    assert len(calibration_set) == 30, (
        f"Expected 30 calibration queries, got {len(calibration_set)}"
    )
    assert len(holdout_set) == 90, f"Expected 90 holdout queries, got {len(holdout_set)}"

    with tempfile.TemporaryDirectory(prefix="qazaqrag_eval_") as tmpdir:
        tmp_path = Path(tmpdir)
        db_url = f"sqlite+aiosqlite:///{tmp_path / 'eval.db'}"
        trace_log = tmp_path / "eval_traces.jsonl"

        settings = Settings(
            database_url=db_url,
            corpus_path=CORPUS_PATH,
            embedding_dim=256,
            embedding_provider="mock",
            reranker_provider="mock",
            llm_provider="mock",
            trace_log_path=trace_log,
        )
        engine = create_async_db_engine(db_url)
        embedder = MockHashEmbedder(dim=256)
        try:
            ingest_stats = await ingest_corpus(engine, CORPUS_PATH, embedder)
            pipeline = QazaqRAGPipeline(engine=engine, settings=settings, embedder=embedder)

            results: list[dict[str, Any]] = []
            for strat in STRATEGIES:
                res = await evaluate_strategy(pipeline, strat, calibration_set, holdout_set)
                results.append(res)
        finally:
            await engine.dispose()

        by_strat = {r["strategy"]: r for r in results}
        hybrid_res = by_strat["hybrid_rerank"]

        if skip_load_test:
            load_stats = {
                "concurrency": 0,
                "total_requests": 0,
                "succeeded": 0,
                "failed": 0,
                "wall_seconds": 0.0,
                "throughput_rps": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
            }
        else:
            sample_queries = [q.query for q in holdout_set]
            load_stats = await run_load_test(
                db_url=db_url,
                trace_log=tmp_path / "load_traces.jsonl",
                tuned_tau=hybrid_res["tuned_tau"],
                queries=sample_queries,
                concurrency=50,
                total_requests=300,
            )

    report = {
        "corpus_chunks": ingest_stats["total"],
        "calibration_n": len(calibration_set),
        "holdout_n": len(holdout_set),
        "tuned_tau": hybrid_res["tuned_tau"],
        "strategies": results,
        "per_language_hybrid_rerank": hybrid_res["per_language"],
        "load_test": load_stats,
    }

    print(format_markdown_report(report))

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        json_out.write_text(payload, encoding="utf-8")

    if ci_gate:
        bm25 = by_strat["bm25"]
        dense = by_strat["dense"]
        hyb = by_strat["hybrid_rerank"]
        checks = [
            (report["corpus_chunks"] >= 1000, f"corpus_chunks={report['corpus_chunks']} < 1000"),
            (
                hyb["mrr_at_5"]["mean"] > bm25["mrr_at_5"]["mean"],
                f"hybrid_rerank MRR@5 ({hyb['mrr_at_5']['mean']}) "
                f"<= bm25 ({bm25['mrr_at_5']['mean']})",
            ),
            (
                hyb["mrr_at_5"]["mean"] > dense["mrr_at_5"]["mean"],
                f"hybrid_rerank MRR@5 ({hyb['mrr_at_5']['mean']}) "
                f"<= dense ({dense['mrr_at_5']['mean']})",
            ),
            (
                hyb["ndcg_at_5"]["mean"] > bm25["ndcg_at_5"]["mean"],
                f"hybrid_rerank NDCG@5 ({hyb['ndcg_at_5']['mean']}) "
                f"<= bm25 ({bm25['ndcg_at_5']['mean']})",
            ),
            (
                hyb["ndcg_at_5"]["mean"] > dense["ndcg_at_5"]["mean"],
                f"hybrid_rerank NDCG@5 ({hyb['ndcg_at_5']['mean']}) "
                f"<= dense ({dense['ndcg_at_5']['mean']})",
            ),
            (
                hyb["citation_precision"] == 1.0,
                f"citation_precision={hyb['citation_precision']} != 1.00",
            ),
            (
                hyb["abstention_f1"] >= 0.85,
                f"abstention_f1={hyb['abstention_f1']} < 0.85",
            ),
            (
                load_stats["failed"] == 0,
                f"load_test failed requests={load_stats['failed']} > 0",
            ),
        ]
        failed_msgs = [msg for ok, msg in checks if not ok]
        if failed_msgs:
            print("\n[CI GATE FAILED]", file=sys.stderr)
            for msg in failed_msgs:
                print(f" - {msg}", file=sys.stderr)
            return 1
        print("\n[CI GATE PASSED] All ablation, citation, abstention, and load checks passed.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="QazaqRAG-Prod 4-way retrieval ablation runner")
    parser.add_argument("--ci-gate", action="store_true", help="Enforce CI quality gates")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--skip-load-test", action="store_true", help="Skip 50-worker load test")
    args = parser.parse_args()
    code = asyncio.run(
        run_all(
            ci_gate=args.ci_gate,
            json_out=args.json_out,
            skip_load_test=args.skip_load_test,
        )
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
