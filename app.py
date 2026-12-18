"""TBM-Product-RAG — Public Streamlit Application for UAS Research."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import BENCHMARK_PATH, GEMINI_API_KEY, GROQ_API_KEY, GROQ_MODEL, RESULTS_DIR, TAXONOMY_PATH
from src.generator import generate_answer
from src.retriever import ProductRetriever, RetrievalMode
from src.taxonomy import get_tower_names, load_taxonomy

st.set_page_config(
    page_title="TBM-Product-RAG",
    page_icon="🧭",
    layout="wide",
)

MODE_INFO: dict[str, tuple[RetrievalMode, str]] = {
    "TBM-Guided Hybrid (Proposed)": (
        "tbm_guided",
        "Hybrid BM25+FAISS; chunk pada TBM Tower hasil prediksi router diberi boost 1.45.",
    ),
    "Hybrid (BM25 + FAISS)": ("hybrid", "Gabungan peringkat BM25 dan FAISS via Reciprocal Rank Fusion (k=60)."),
    "Dense Only (FAISS)": ("dense", "Pencarian semantik memakai embedding multibahasa."),
    "BM25 Only (Lexical)": ("bm25", "Pencocokan kata kunci, kuat untuk kode SKU/model."),
}

METRIC_LABELS = {
    "label": "Metode",
    "queries": "Kueri",
    "hit_at_5": "Hit@5",
    "recall_at_5": "Recall@5",
    "mrr_at_5": "MRR@5",
    "ndcg_at_5": "nDCG@5",
    "tower_hit_rate": "Tower Hit",
    "router_acc": "Akurasi Router",
    "avg_latency_ms": "Latensi (ms)",
}

GENERATION_LABELS = {
    "system": "Sistem",
    "provider": "Provider",
    "fact_recall_D": "Fact Recall (D)",
    "cites_valid": "Sitasi Valid",
    "hallucinated_ids": "ID Halusinasi",
    "citation_precision": "Presisi Sitasi",
    "both_covered_E": "Dua Produk Tercakup (E)",
    "abstain_correct_X": "Abstain Tepat (X)",
    "false_abstain": "False Abstain",
    "n_in_corpus": "n (dalam korpus)",
    "n_abstain": "n (abstain)",
}

ABSTAIN_MARKERS = (
    "tidak mendukung",
    "tidak cukup",
    "tidak ditemukan",
    "tidak terdapat",
    "tidak tersedia dalam",
    "tidak memuat",
)


@st.cache_resource(show_spinner="Memuat indeks FAISS, BM25, dan TBM Taxonomy...")
def load_retriever() -> ProductRetriever:
    return ProductRetriever()


@st.cache_data
def load_corpus_stats() -> pd.DataFrame:
    retriever = load_retriever()
    rows = [
        {
            "product_id": m.get("product_id"),
            "product_name": m.get("product_name"),
            "vendor": m.get("vendor"),
            "tbm_tower": m.get("tbm_tower"),
        }
        for m in retriever.metadata
    ]
    return pd.DataFrame(rows).drop_duplicates(subset=["product_id"])


@st.cache_data
def load_sample_questions() -> list[str]:
    """Pick up to two sample queries per benchmark category (incl. brand-free F)."""
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        bench = json.load(f)
    seen: dict[str, int] = {}
    picked: list[str] = []
    for q in bench:
        cat = q.get("category", "")
        if seen.get(cat, 0) < 2 and not str(q.get("query_id", "")).startswith("X"):
            seen[cat] = seen.get(cat, 0) + 1
            picked.append(q["query_text"])
    return picked[:8]


def read_csv(name: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def _num(pattern: str):
    return lambda v: "–" if pd.isna(v) else pattern.format(v)


def styled_table(df: pd.DataFrame, labels: dict[str, str], highlight: list[str]) -> None:
    """Show a results table with readable headers, 3-decimal numbers and best-value highlight."""
    shown = df[[c for c in labels if c in df.columns]].rename(columns=labels)
    hl = [labels[c] for c in highlight if c in df.columns]
    numeric = shown.select_dtypes("number").columns
    fmt = {c: _num("{:.3f}") for c in numeric}
    for c in ("Kueri", "n (dalam korpus)", "n (abstain)"):
        if c in fmt:
            fmt[c] = "{:.0f}"
    if "Latensi (ms)" in fmt:
        fmt["Latensi (ms)"] = _num("{:.1f}")
    styler = shown.style.format(fmt)
    if hl:
        styler = styler.highlight_max(subset=hl, color="#c8e6c9")
    st.dataframe(styler, width="stretch", hide_index=True)


def is_abstain(answer: str, provider: str) -> bool:
    if provider == "abstention":
        return True
    head = answer.strip()[:200].lower()
    return len(answer) < 600 and any(m in head for m in ABSTAIN_MARKERS)


def clear_query() -> None:
    st.session_state["query_input"] = ""
    st.session_state["sample_choice"] = None
    st.session_state.pop("last_result", None)


def render_result(result: dict) -> None:
    ret, gen = result["ret"], result["gen"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Metode", result["method"])
    c2.metric("Prediksi TBM Tower", ", ".join(ret.predicted_towers) or "-")
    c3.metric("Retrieval Latency", f"{ret.latency_ms} ms")
    c4.metric("Generator", gen.provider.split(":")[0], help=gen.provider)

    st.subheader("Jawaban (grounded pada dokumen)")
    if is_abstain(gen.answer, gen.provider):
        st.warning("Sistem menilai bukti di korpus tidak cukup untuk menjawab pertanyaan ini.")
    if gen.provider == "extractive_fallback":
        st.info("Mode ekstraktif: LLM tidak dapat dipakai, jawaban berupa ringkasan potongan dokumen.")
        if gen.errors:
            with st.expander("Penyebab fallback (diagnosis)"):
                for err in gen.errors:
                    st.code(err, language=None)
    st.markdown(gen.answer)
    with st.expander("Salin jawaban (teks mentah)"):
        st.code(gen.answer, language=None)

    st.subheader(f"Bukti Dokumen Teratas ({len(ret.chunks)} chunks)")
    scores = [float(c.get("retrieval_score") or 0) for c in ret.chunks]
    max_score = max(scores) if scores and max(scores) > 0 else 1.0
    for rank, (chunk, score) in enumerate(zip(ret.chunks, scores), start=1):
        with st.expander(
            f"#{rank} | {chunk.get('product_name')} ({chunk.get('vendor')}) — "
            f"[{chunk.get('tbm_tower')}] | Skor: {chunk.get('retrieval_score')}"
        ):
            st.progress(min(score / max_score, 1.0), text=f"Skor relatif terhadap chunk teratas: {score / max_score:.0%}")
            st.markdown(
                f"**Chunk ID:** `{chunk.get('chunk_id')}` | **Halaman:** {chunk.get('page')} | "
                f"**Tipe:** {chunk.get('document_type')}"
            )
            url = chunk.get("source_url")
            if url:
                st.markdown(f"**Sumber:** [{url}]({url})")
            st.write(chunk.get("text", ""))


def tab_assistant(retriever: ProductRetriever, selected_label: str, mode: RetrievalMode, tower_filter: str, top_k: int) -> None:
    samples = load_sample_questions()
    st.selectbox(
        "Contoh pertanyaan uji (opsional)",
        samples,
        index=None,
        placeholder="Pilih contoh dari benchmark untuk mengisi kolom pertanyaan...",
        key="sample_choice",
        on_change=lambda: st.session_state.update(query_input=st.session_state.get("sample_choice") or ""),
    )

    query = st.text_area(
        "Masukkan pertanyaan produk TI:",
        key="query_input",
        placeholder="Contoh: Untuk pelatihan AI yang membutuhkan beberapa GPU, kemampuan apa yang ditawarkan Dell PowerEdge R760xa?",
        height=90,
    )

    b1, b2, _ = st.columns([1, 1, 6])
    run = b1.button("Cari & Jawab", type="primary")
    b2.button("Bersihkan", on_click=clear_query)

    if run:
        if not query.strip():
            st.warning("Masukkan pertanyaan terlebih dahulu.")
        else:
            with st.spinner("Menjalankan retrieval dan generasi jawaban..."):
                ret = retriever.retrieve(
                    query.strip(),
                    mode=mode,
                    top_k=top_k,
                    tower_filter=None if tower_filter == "All" else tower_filter,
                )
                gen = generate_answer(query.strip(), ret.chunks)
            st.session_state["last_result"] = {"ret": ret, "gen": gen, "method": selected_label.split(" ")[0]}

    if "last_result" in st.session_state:
        render_result(st.session_state["last_result"])
    else:
        st.info(
            "**Cara pakai:** (1) atur metode, filter tower, dan Top-K di sidebar; "
            "(2) tulis atau pilih pertanyaan; (3) klik **Cari & Jawab**. "
            "Bandingkan metode retrieval dengan pertanyaan yang sama untuk melihat perbedaannya."
        )


def tab_taxonomy(products_df: pd.DataFrame) -> None:
    st.subheader("TBM Council Technology Resource Towers (v5.0.1)")
    tax = load_taxonomy(TAXONOMY_PATH)
    counts = products_df["tbm_tower"].value_counts()
    st.bar_chart(counts, y_label="Jumlah produk", x_label="TBM Tower")

    for t in tax.get("towers", []):
        name = t["name"]
        subset = products_df[products_df["tbm_tower"] == name]
        with st.expander(f"{name} — {len(subset)} produk dalam korpus"):
            st.write(t.get("definition", ""))
            st.markdown("**Sub-towers:** " + ", ".join(f"`{s}`" for s in t.get("sub_towers", [])))
            if len(subset):
                st.dataframe(
                    subset[["product_name", "vendor"]]
                    .rename(columns={"product_name": "Produk", "vendor": "Vendor"})
                    .sort_values(["Vendor", "Produk"]),
                    width="stretch",
                    hide_index=True,
                )


def tab_evaluation() -> None:
    summary = read_csv("summary.csv")
    if summary is None:
        st.info("Belum ada hasil evaluasi. Jalankan `python eval/run_eval.py` terlebih dahulu.")
        return

    n_queries = int(summary["queries"].max())
    st.subheader(f"Hasil Evaluasi Retrieval (n={n_queries} kueri produk)")
    sub_ret, sub_cat, sub_sig, sub_gen, sub_audit = st.tabs(
        ["Retrieval & Ablasi", "Per Kategori", "Uji Signifikansi", "Generasi", "Audit Data"]
    )

    with sub_ret:
        styled_table(
            summary,
            METRIC_LABELS,
            ["hit_at_5", "recall_at_5", "mrr_at_5", "ndcg_at_5", "tower_hit_rate"],
        )
        st.caption("Sel hijau = nilai tertinggi per metrik. Baris 'Ablasi' menguji komponen router dan faktor boost.")
        chart_png = RESULTS_DIR / "comparison_chart.png"
        if chart_png.exists():
            st.image(str(chart_png), caption="Perbandingan metode utama per kategori")

    with sub_cat:
        per_cat = read_csv("per_category.csv")
        if per_cat is None:
            st.info("per_category.csv belum tersedia.")
        else:
            st.caption(
                "A = kebutuhan + nama produk, B = pembatasan tower, D = fakta spesifik, "
                "E = perbandingan dua produk, F = kebutuhan tanpa merek."
            )
            names = dict(zip(summary["config"], summary["label"]))
            per_cat = per_cat.assign(config=per_cat["config"].map(lambda c: names.get(c, c)))
            for metric, title in (("ndcg_at_5", "nDCG@5"), ("mrr_at_5", "MRR@5")):
                cols = [c for c in per_cat.columns if c.startswith(metric + "_")]
                part = per_cat[["config"] + cols].rename(
                    columns={"config": "Metode", **{c: f"Kat. {c[-1].upper()}" for c in cols}}
                )
                st.markdown(f"**{title} per kategori**")
                st.dataframe(
                    part.style.format({c: "{:.3f}" for c in part.columns if c != "Metode"}).highlight_max(
                        subset=[c for c in part.columns if c != "Metode"], color="#c8e6c9"
                    ),
                    width="stretch",
                    hide_index=True,
                )

    with sub_sig:
        sig = read_csv("significance.csv")
        if sig is None:
            st.info("significance.csv belum tersedia.")
        else:
            st.caption("Wilcoxon signed-rank berpasangan dan bootstrap 95% CI. p < 0.05 menandakan beda signifikan.")
            st.dataframe(
                sig.style.format(
                    {c: "{:.4f}" for c in ("mean_diff", "ci95_low", "ci95_high", "wilcoxon_p") if c in sig.columns}
                ),
                width="stretch",
                hide_index=True,
            )

    with sub_gen:
        gen_df = read_csv("generation_summary.csv")
        if gen_df is None:
            st.info("Belum ada hasil evaluasi generasi. Jalankan `python eval/eval_generation.py`.")
        else:
            styled_table(
                gen_df,
                GENERATION_LABELS,
                ["fact_recall_D", "cites_valid", "citation_precision", "both_covered_E", "abstain_correct_X"],
            )
            st.caption("LLM vs baseline ekstraktif pada konteks top-5 TBM-Guided.")

    with sub_audit:
        audit = RESULTS_DIR / "data_audit.md"
        if audit.exists():
            st.markdown(audit.read_text(encoding="utf-8"))
        else:
            st.info("data_audit.md belum tersedia. Jalankan `python eval/audit_data.py`.")


CSS = """
<style>
div[data-testid="stMetric"] {background:#f3f6fb;border:1px solid #e1e8f2;border-radius:10px;padding:10px 14px;}
div[data-testid="stMetricValue"] {font-size:1.3rem;}
button[kind="primary"] {font-weight:600;}
div[data-testid="stMainBlockContainer"], div.block-container {padding-top:1.5rem !important;}
section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] {height:0.5rem;min-height:0;padding:0;}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {padding-top:0rem !important;}
h1 {padding-top:0 !important;}
header[data-testid="stHeader"] {background:transparent !important;}
</style>
"""


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("🧭 TBM-Product-RAG")
    st.caption(
        "Prototipe Riset Retrieval-Augmented Generation Berbasis TBM Taxonomy v5.0.1 "
        "untuk Katalog Produk Infrastruktur TI"
    )

    retriever = load_retriever()
    products_df = load_corpus_stats()
    towers = ["All"] + get_tower_names(TAXONOMY_PATH)

    with st.sidebar:
        st.header("Pengaturan Eksperimen")
        selected_label = st.selectbox("Metode Retrieval", list(MODE_INFO.keys()))
        mode, mode_desc = MODE_INFO[selected_label]
        st.caption(mode_desc)
        tower_filter = st.selectbox("Filter TBM Tower", towers)
        if tower_filter != "All":
            st.info(f"Filter aktif: hanya tower **{tower_filter}**.")
        top_k = st.slider("Top-K Dokumen", min_value=1, max_value=10, value=5)

        st.caption(
            f"LLM: Groq {'✅ key terdeteksi · ' + GROQ_MODEL if GROQ_API_KEY else '⚪ key kosong'} · "
            f"Gemini {'✅' if GEMINI_API_KEY else '⚪ key kosong'}"
        )

        st.divider()
        st.metric("Total Produk Unik", len(products_df))
        st.metric("Total Chunks", len(retriever.metadata))
        st.metric("TBM Towers", products_df["tbm_tower"].nunique())

    t_chat, t_tax, t_eval = st.tabs(
        ["💬 Product RAG Assistant", "🗂️ TBM Taxonomy Explorer", "📊 Benchmark & Evaluasi Riset"]
    )
    with t_chat:
        tab_assistant(retriever, selected_label, mode, tower_filter, top_k)
    with t_tax:
        tab_taxonomy(products_df)
    with t_eval:
        tab_evaluation()

    st.divider()
    st.caption(
        "Data: dokumen produk publik (datasheet/halaman produk) · TBM Taxonomy v5.0.1 · "
        "Prototipe riset, bukan rekomendasi pembelian."
    )


if __name__ == "__main__":
    main()
