"""Generation evaluation for UAS: factual accuracy, citation quality, and abstention.

Compares the LLM generator (Groq/Gemini, whichever key is configured) with the extractive
fallback baseline on the same retrieved context (TBM-Guided Hybrid, top-5 chunks).

Metrics
  fact_recall        D queries: share of gold facts (regex, verified against corpus text) found in the answer
  cites_valid        answer cites >= 1 chunk_id that was actually in the context
  hallucinated_ids   share of answers citing a chunk_id that was NOT in the context
  citation_precision share of cited chunks that belong to a relevant product
  both_covered       E queries: answer cites chunks from both compared products
  abstain_correct    X queries (product not in corpus): answer refuses instead of answering
  false_abstain      in-corpus queries where the answer wrongly refuses

Output: eval/results/generation_summary.csv, generation_per_query.json
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BENCHMARK_PATH, RESULTS_DIR
from src.generator import _extractive_fallback, generate_answer
from src.retriever import ProductRetriever

# Products verified (grep) to be absent from data/corpus.jsonl -> the correct behaviour is to abstain.
ABSTAIN_QUERIES = [
    ("X01", "Berapa jumlah socket dan kapasitas memori maksimum Dell PowerEdge R960?"),
    ("X02", "Berapa kapasitas switching Cisco Catalyst 9300-48P?"),
    ("X03", "Apa saja protokol yang didukung Dell PowerStore 1200T?"),
    ("X04", "Berapa throughput Wi-Fi maksimum Juniper Mist AP45?"),
    ("X05", "Berapa rentang daya UPS Eaton 93PM?"),
    ("X06", "Berapa jumlah prosesor maksimum Lenovo ThinkSystem SR860 V3?"),
    ("X07", "Berapa throughput threat prevention Palo Alto PA-3400?"),
    ("X08", "Berapa jumlah bay drive Synology DS1823xs+?"),
]

_ABSTAIN_RE = re.compile(
    r"tidak (ditemukan|tersedia|ada (informasi|data|dokumen)|mendukung|menyebutkan|memuat|mencantumkan|cukup|terdapat)"
    r"|tidak dapat (menjawab|menemukan|memberikan)|belum (tersedia|ada)|not (found|available|mentioned)",
    re.IGNORECASE,
)
# PDF chunks: DOC-PDF-<sha>_p<page>_c<n>; web chunks: DOC-WEB-<sha>_c<n>
_ID_RE = re.compile(r"DOC-(?:PDF|WEB)-[0-9a-f]{64}(?:_p\d+)?_c\d+")


def score(answer: str, chunks: list[dict], q: dict) -> dict:
    context_ids = {c["chunk_id"] for c in chunks}
    pid_of = {c["chunk_id"]: c["product_id"] for c in chunks}
    mentioned = set(_ID_RE.findall(answer))
    valid = mentioned & context_ids
    relevant = set(q.get("relevant_product_ids", []))
    out = {
        "cites_valid": 1.0 if valid else 0.0,
        "hallucinated_ids": 1.0 if mentioned - context_ids else 0.0,
        "abstained": 1.0 if _ABSTAIN_RE.search(answer) else 0.0,
        "citation_precision": (sum(pid_of[c] in relevant for c in valid) / len(valid)) if valid and relevant else None,
        "fact_recall": None,
        "both_covered": None,
    }
    if q.get("gold_facts"):
        out["fact_recall"] = sum(bool(re.search(p, answer, re.IGNORECASE)) for p in q["gold_facts"]) / len(q["gold_facts"])
    if q["category"] == "e":
        out["both_covered"] = 1.0 if relevant <= {pid_of[c] for c in valid} else 0.0
    return out


def main(sleep_s: float = 2.5, rescore: bool = False) -> None:
    """rescore=True re-scores saved answers (generation_per_query.json) without calling the LLM.
    Retrieval is deterministic, so the context chunks are identical to the original run."""
    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    items = [q for q in bench if q["category"] in ("d", "e", "f")]
    items += [{"query_id": i, "category": "x", "query_text": t, "relevant_product_ids": []} for i, t in ABSTAIN_QUERIES]
    saved = {}
    if rescore:
        for r in json.loads((RESULTS_DIR / "generation_per_query.json").read_text(encoding="utf-8")):
            saved[(r["query_id"], r["system"])] = r

    retriever = ProductRetriever()
    rows = []
    for q in items:
        chunks = retriever.retrieve(q["query_text"], mode="tbm_guided", top_k=5).chunks
        if rescore:
            pairs = [(s, saved[(q["query_id"], s)]["answer"], saved[(q["query_id"], s)]["provider"]) for s in ("llm", "extractive")]
        else:
            llm = generate_answer(q["query_text"], chunks)
            ext_answer, _ = _extractive_fallback(q["query_text"], chunks, "baseline")
            pairs = [("llm", llm.answer, llm.provider), ("extractive", ext_answer, "extractive")]
            print(f"{q['query_id']} [{llm.provider}] {llm.answer[:90].replace(chr(10), ' ')}")
            if llm.provider.startswith(("groq", "gemini")):
                time.sleep(sleep_s)  # stay under free-tier rate limits
        for system, answer, provider in pairs:
            rows.append({"query_id": q["query_id"], "category": q["category"], "system": system,
                         "provider": provider, "context_chunk_ids": [c["chunk_id"] for c in chunks],
                         **score(answer, chunks, q), "answer": answer})

    df = pd.DataFrame(rows)
    providers = sorted(set(df[df.system == "llm"].provider))
    if any(p == "extractive_fallback" for p in providers):
        print("PERINGATAN: sebagian jawaban LLM jatuh ke extractive fallback (API gagal/kuota). Lihat kolom provider.")

    in_corpus = df.category != "x"
    summary = []
    for system in ("llm", "extractive"):
        s = df[df.system == system]
        summary.append({
            "system": system,
            "provider": ",".join(sorted(set(s.provider))),
            "fact_recall_D": round(s[s.category == "d"].fact_recall.mean(), 4),
            "cites_valid": round(s[in_corpus[s.index]].cites_valid.mean(), 4),
            "hallucinated_ids": round(s.hallucinated_ids.mean(), 4),
            "citation_precision": round(s[in_corpus[s.index]].citation_precision.dropna().mean(), 4),
            "both_covered_E": round(s[s.category == "e"].both_covered.mean(), 4),
            "abstain_correct_X": round(s[s.category == "x"].abstained.mean(), 4),
            "false_abstain": round(s[in_corpus[s.index]].abstained.mean(), 4),
            "n_in_corpus": int(in_corpus[s.index].sum()),
            "n_abstain": int((s.category == "x").sum()),
        })
    summary_df = pd.DataFrame(summary)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(RESULTS_DIR / "generation_summary.csv", index=False)
    (RESULTS_DIR / "generation_per_query.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.set_option("display.width", 200)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main(rescore="--rescore" in sys.argv)
