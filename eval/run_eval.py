"""Retrieval benchmark for UAS: BM25, Dense, Hybrid, TBM-Guided + ablations + significance tests.

Outputs (eval/results/):
  summary.csv          overall metrics per configuration
  per_category.csv     nDCG@5 / MRR@5 per query category per configuration
  significance.csv     paired tests TBM-Guided vs Hybrid (Wilcoxon + bootstrap CI)
  per_query.json       per-query log
  comparison_chart.png chart of main methods per category
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BENCHMARK_PATH, RESULTS_DIR
from src.retriever import ProductRetriever

TOP_K = 5
CATEGORY_LABELS = {
    "a": "A: kebutuhan + nama produk",
    "b": "B: dengan filter tower",
    "d": "D: fakta spesifik",
    "e": "E: perbandingan",
    "f": "F: kebutuhan tanpa nama produk",
}

# (config id, label, mode, router uses keywords, boost)
CONFIGS: list[tuple[str, str, str, bool, float]] = [
    ("bm25", "BM25 (Lexical)", "bm25", True, 1.45),
    ("dense", "Dense (FAISS)", "dense", True, 1.45),
    ("hybrid", "Hybrid (BM25+FAISS, RRF)", "hybrid", True, 1.45),
    ("tbm_guided", "TBM-Guided Hybrid (usulan)", "tbm_guided", True, 1.45),
    # ablations
    ("tbm_semantic_only", "Ablasi: router semantik saja", "tbm_guided", False, 1.45),
    ("tbm_boost_1.2", "Ablasi: boost 1.2", "tbm_guided", True, 1.2),
    ("tbm_boost_2.0", "Ablasi: boost 2.0", "tbm_guided", True, 2.0),
]
MAIN_CONFIGS = ["bm25", "dense", "hybrid", "tbm_guided"]


def compute_metrics(retrieved_pids: list[str], relevant_pids: set[str], k: int = TOP_K) -> dict[str, float]:
    """Hit@K, Recall@K (capped by min(|rel|, K)), MRR@K, NDCG@K over deduplicated product_ids."""
    seen: list[str] = []
    for pid in retrieved_pids:
        if pid not in seen:
            seen.append(pid)
        if len(seen) >= k:
            break

    hits = [1 if pid in relevant_pids else 0 for pid in seen]
    n_rel = max(1, min(len(relevant_pids), k))
    recall = sum(hits) / n_rel
    mrr = next((1.0 / i for i, h in enumerate(hits, start=1) if h), 0.0)
    dcg = sum(h / math.log2(i + 1) for i, h in enumerate(hits, start=1))
    idcg = sum(1 / math.log2(i + 1) for i in range(1, n_rel + 1))
    return {
        "hit": 1.0 if any(hits) else 0.0,
        "recall": recall,
        "mrr": mrr,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def bootstrap_ci(diff: np.ndarray, n: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n, len(diff)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_test(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = a - b
    if np.allclose(diff, 0):
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
    lo, hi = bootstrap_ci(diff)
    return {
        "n": len(diff),
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "wins": int((diff > 1e-9).sum()),
        "losses": int((diff < -1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
        "wilcoxon_p": round(p, 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    queries = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    retriever = ProductRetriever()

    rows: list[dict] = []
    for cfg_id, label, mode, use_kw, boost in CONFIGS:
        retriever.router.use_keywords = use_kw
        retriever.tower_boost = boost
        for q in queries:
            # Category B explicitly asks for a tower restriction -> apply it as a filter.
            tower_filter = q["expected_tbm_tower"] if q["category"] == "b" else None
            res = retriever.retrieve(q["query_text"], mode=mode, top_k=TOP_K * 3, tower_filter=tower_filter)
            m = compute_metrics([c["product_id"] for c in res.chunks], set(q["relevant_product_ids"]))
            expected = set(q["expected_tbm_tower"])
            rows.append(
                {
                    "config": cfg_id,
                    "label": label,
                    "query_id": q["query_id"],
                    "category": q["category"],
                    "n_relevant": len(q["relevant_product_ids"]),
                    **{f"{k}_at_5": round(v, 4) for k, v in m.items()},
                    "tower_hit": 1.0 if expected & {c.get("tbm_tower") for c in res.chunks[:TOP_K]} else 0.0,
                    "predicted_towers": res.predicted_towers,
                    # router accuracy is only defined when the router ran (no explicit filter)
                    "router_correct": (1.0 if expected & set(res.predicted_towers) else 0.0)
                    if mode == "tbm_guided" and tower_filter is None
                    else None,
                    "latency_ms": res.latency_ms,
                }
            )
    retriever.router.use_keywords, retriever.tower_boost = True, 1.45

    df = pd.DataFrame(rows)
    metrics = ["hit_at_5", "recall_at_5", "mrr_at_5", "ndcg_at_5", "tower_hit", "router_correct", "latency_ms"]
    summary = (
        df.groupby(["config", "label"], sort=False)[metrics]
        .mean()
        .round(4)
        .reset_index()
        .rename(columns={"router_correct": "router_acc", "tower_hit": "tower_hit_rate", "latency_ms": "avg_latency_ms"})
    )
    summary.insert(2, "queries", len(queries))
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)

    per_cat = df.pivot_table(index="config", columns="category", values=["ndcg_at_5", "mrr_at_5"], aggfunc="mean", sort=False).round(4)
    per_cat.columns = [f"{m}_{c}" for m, c in per_cat.columns]
    per_cat = per_cat.reindex([c[0] for c in CONFIGS])
    per_cat.to_csv(RESULTS_DIR / "per_category.csv")

    # Paired significance: TBM-Guided (and ablations) vs Hybrid, all queries and need-based (F) queries
    sig_rows = []
    base = df[df.config == "hybrid"].set_index("query_id")
    for cfg_id in ["tbm_guided", "tbm_semantic_only", "tbm_boost_1.2", "tbm_boost_2.0"]:
        other = df[df.config == cfg_id].set_index("query_id")
        for subset, ids in (("all", base.index), ("f_only", base.index[base.category == "f"])):
            for metric in ("ndcg_at_5", "mrr_at_5"):
                sig_rows.append(
                    {"compare": f"{cfg_id} vs hybrid", "subset": subset, "metric": metric,
                     **paired_test(other.loc[ids, metric].to_numpy(), base.loc[ids, metric].to_numpy())}
                )
    sig = pd.DataFrame(sig_rows)
    sig.to_csv(RESULTS_DIR / "significance.csv", index=False)

    (RESULTS_DIR / "per_query.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Chart: nDCG@5 per category for the four main methods
    cats = [c for c in CATEGORY_LABELS if c in set(df.category)]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.2
    colors = ["#64748b", "#2563eb", "#059669", "#d97706"]
    for i, cfg in enumerate(MAIN_CONFIGS):
        vals = [df[(df.config == cfg) & (df.category == c)]["ndcg_at_5"].mean() for c in cats]
        ax.bar([x + (i - 1.5) * width for x in range(len(cats))], vals, width,
               label=dict((c[0], c[1]) for c in CONFIGS)[cfg], color=colors[i])
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([CATEGORY_LABELS[c] for c in cats], rotation=12, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("nDCG@5")
    ax.set_title(f"nDCG@5 per kategori query (n={len(queries)})")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "comparison_chart.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print("\nPer kategori:\n", per_cat.to_string())
    print("\nSignifikansi:\n", sig.to_string(index=False))


if __name__ == "__main__":
    main()
