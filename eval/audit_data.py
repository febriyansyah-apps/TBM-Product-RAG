"""Data validity audit for the research corpus and benchmark. Writes eval/results/data_audit.md.

Exit code 1 if a blocking check fails (gold label inconsistent with corpus).
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BENCHMARK_PATH, CORPUS_PATH, DATA_DIR, RESULTS_DIR

GENERIC_NAME = re.compile(r"^(download|learn more|datasheet|data sheet|get (brochure|data sheet|the solution))", re.I)


def main() -> int:
    corpus = [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    corr = json.loads((DATA_DIR / "tower_corrections.json").read_text(encoding="utf-8"))

    prod: dict[str, dict] = {}
    text: dict[str, list[str]] = defaultdict(list)
    for r in corpus:
        prod.setdefault(r["product_id"], r)
        text[r["product_id"]].append(r["text"])

    blocking: list[str] = []
    warn: list[str] = []
    lines = ["# Audit Data Penelitian TBM-Product-RAG", ""]

    # 1. Corpus overview
    towers = Counter(p["tbm_tower"] for p in prod.values())
    lines += ["## 1. Ringkasan korpus", "",
              f"- Chunk: **{len(corpus)}**, produk/dokumen: **{len(prod)}**, vendor: **{len({p['vendor'] for p in prod.values()})}**",
              f"- Versi korpus: `{', '.join(sorted({r.get('corpus_version', '-') for r in corpus}))}`, taksonomi TBM `{', '.join(sorted({r.get('taxonomy_version', '-') for r in corpus}))}`",
              "", "| Tower | Dokumen | Chunk |", "|---|---|---|"]
    chunk_t = Counter(r["tbm_tower"] for r in corpus)
    lines += [f"| {t} | {n} | {chunk_t[t]} |" for t, n in towers.most_common()]

    # 2. Label corrections
    applied = [p for p in prod.values() if "tbm_tower_original" in p or "vendor_original" in p]
    expected = len(corr["tower"]) + len(corr["vendor"])
    lines += ["", "## 2. Koreksi label (data/tower_corrections.json)", "",
              f"Diterapkan pada {len(applied)} dokumen dari {expected} aturan.", "",
              "| Dokumen | Produk | Sebelum | Sesudah |", "|---|---|---|---|"]
    for p in applied:
        before = p.get("tbm_tower_original", p.get("vendor_original"))
        after = p["tbm_tower"] if "tbm_tower_original" in p else p["vendor"]
        lines.append(f"| `{p['product_id'][:16]}` | {p['product_name'][:50]} | {before} | {after} |")
    if len(applied) != expected:
        blocking.append(f"Koreksi label belum lengkap: {len(applied)}/{expected}. Jalankan scripts/apply_corrections.py")

    # 3. Benchmark gold validity
    lines += ["", "## 3. Validitas gold label benchmark", ""]
    cats = Counter(q["category"] for q in bench)
    lines.append("Kategori: " + ", ".join(f"{c.upper()}={n}" for c, n in sorted(cats.items())) + f" (total {len(bench)})")
    brand_tokens = {v.lower() for p in prod.values() for v in [p["vendor"]] if len(v) > 2}
    brand_tokens |= {"poweredge", "thinksystem", "fortigate", "aruba", "meraki", "galaxy", "netapp", "flasharray",
                     "servicedesk", "cloudspend", "adaudit", "adesk", "bvms", "veeam", "synology", "dahua", "hikvision"}
    for q in bench:
        rel = q["relevant_product_ids"]
        missing = [r for r in rel if r not in prod]
        if missing:
            blocking.append(f"{q['query_id']}: relevant_product_id tidak ada di korpus: {missing}")
            continue
        gold_towers = {prod[r]["tbm_tower"] for r in rel}
        if not gold_towers & set(q["expected_tbm_tower"]):
            blocking.append(f"{q['query_id']}: expected_tbm_tower {q['expected_tbm_tower']} tidak cocok dengan tower produk relevan {sorted(gold_towers)}")
        for pattern in q.get("gold_facts", []):
            if not any(re.search(pattern, " ".join(text[r]), re.IGNORECASE) for r in rel):
                blocking.append(f"{q['query_id']}: gold fact `{pattern}` tidak ditemukan di teks dokumen relevan")
        if q["category"] == "f":
            leaked = [b for b in brand_tokens if re.search(rf"\b{re.escape(b)}\b", q["query_text"], re.I)]
            if leaked:
                blocking.append(f"{q['query_id']}: query kebutuhan menyebut merek/produk {leaked}")
    n_facts = sum(len(q.get("gold_facts", [])) for q in bench)
    lines.append(f"- Semua relevant_product_ids ada di korpus, tower konsisten, {n_facts} gold fact terverifikasi di teks sumber, query F bebas nama merek: "
                 + ("**YA**" if not blocking else "**TIDAK** (lihat bagian 5)"))
    rel_sizes = Counter(len(q["relevant_product_ids"]) for q in bench)
    lines.append(f"- Ukuran himpunan relevan per query: {dict(sorted(rel_sizes.items()))}")

    # 4. Known quality issues (non-blocking, reported as limitations)
    lines += ["", "## 4. Catatan kualitas data (keterbatasan, tidak diubah)", ""]
    sets = {pid: set(t) for pid, t in text.items()}
    near = []
    for a, b in itertools.combinations(sets, 2):
        j = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
        if j > 0.5:
            near.append((a, b, j))
    lines.append(f"- Pasangan dokumen hampir duplikat (Jaccard chunk > 0.5): {len(near)}")
    lines += [f"  - `{a[:16]}` ~ `{b[:16]}` ({prod[a]['product_name'][:40]}) J={j:.2f}" for a, b, j in near]
    generic = [p for p in prod.values() if GENERIC_NAME.search(p["product_name"].strip())]
    lines.append(f"- Dokumen dengan product_name generik hasil scraping (mis. \"Download Download\"): {len(generic)} "
                 "-> nama tidak informatif; retrieval bergantung pada isi teks.")
    small = [p for p in prod.values() if len(text[p["product_id"]]) <= 2]
    lines.append(f"- Dokumen sangat pendek (<= 2 chunk): {len(small)}")
    rules = Counter(r.get("tbm_mapping_rule", "-") for r in corpus)
    lines.append(f"- Label tower dihasilkan aturan otomatis (`tbm_mapping_rule`), bukan anotasi manusia: {dict(rules.most_common(6))}")
    lines.append("- Sebagian dokumen bukan perangkat TI murni (mis. Kidde fire suppression untuk spray booth, kontrol nyala burner) -> noise domain.")

    # 5. Result
    lines += ["", "## 5. Hasil pemeriksaan", ""]
    lines += [f"- ❌ {b}" for b in blocking] or ["- ✅ Tidak ada masalah yang memblokir."]
    lines += [f"- ⚠️ {w}" for w in warn]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-(len(blocking) + len(warn) + 1):]))
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
