<div align="center">

# 🧭 TBM-Product-RAG

**Retrieval-Augmented Generation Grounded in the TBM Taxonomy v5.0.1 for IT Infrastructure Product Catalogs**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Dense%20Retrieval-1f6feb)
![BM25](https://img.shields.io/badge/BM25-Lexical-6e7781)
![Taxonomy](https://img.shields.io/badge/TBM%20Taxonomy-v5.0.1-2da44e)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)
![License](https://img.shields.io/badge/License-MIT-blue)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-tbmrag.streamlit.app-FF4B4B?logo=streamlit&logoColor=white)](https://tbmrag.streamlit.app/)

[Overview](#-overview) · [Architecture](#-architecture) · [Data](#-data) · [Results](#-experimental-results) · [Running](#-running-the-app) · [Reproduction](#-reproducing-the-experiments) · [Limitations](#-limitations)

<img src="docs/app-preview.png" alt="TBM-Product-RAG interface" width="880">

</div>

---

## 📌 Overview

Searching IT infrastructure products often fails when users describe a **need** without naming a brand or model. Keyword matching (BM25) excels at SKU and model codes but is weak on need-based queries. Semantic search closes part of that gap but ignores domain structure.

This research proposes **TBM-Guided Hybrid Retrieval**: a *zero-shot router* maps each query to a **TBM Council Technology Resource Tower**, and the RRF scores of chunks in the predicted tower are amplified by a *boost* on top of *Reciprocal Rank Fusion* of BM25 and FAISS. Answers are produced by an LLM constrained to the retrieved documents (*grounded*), with `[chunk_id]` citations.

**Research questions**

| | Question |
|---|---|
| **RQ1** | Does hybrid retrieval (BM25 + dense) outperform each single method on IT product queries? |
| **RQ2** | Does TBM Taxonomy guidance improve retrieval over plain hybrid, especially for queries without product names? |
| **RQ3** | How faithful are LLM answers to the source documents, including abstaining for products not in the corpus? |

## 🧩 Architecture

```mermaid
flowchart LR
    Q["User query"] --> R["TBM Router<br/>(embedding + domain keywords)"]
    Q --> B["BM25<br/>(lexical)"]
    Q --> D["FAISS<br/>(dense, multilingual MiniLM)"]
    B --> F["Reciprocal Rank Fusion<br/>k = 60"]
    D --> F
    R -- "predicted tower" --> T["Boost x1.45<br/>on chunks in the predicted tower"]
    F --> T
    T --> K["Top-K chunks"]
    K --> G["Grounded generator<br/>Groq / Gemini / extractive"]
    G --> A["Answer with chunk_id citations<br/>or abstention"]
```

<details>
<summary><b>🔎 The four retrieval methods compared</b></summary>

| # | Method | Description |
|---|---|---|
| 1 | **BM25** (lexical baseline) | Keyword and SKU/model code matching. |
| 2 | **Dense** (FAISS + FastEmbed) | Semantic search with `paraphrase-multilingual-MiniLM-L12-v2`. |
| 3 | **Hybrid** (BM25 + FAISS) | Rank fusion via *Reciprocal Rank Fusion* (RRF, k = 60). |
| 4 | **TBM-Guided Hybrid** (proposed) | A zero-shot router maps the query to a TBM Tower (embedding similarity to tower definitions + vendor-neutral domain keywords); RRF scores of chunks in the predicted tower are multiplied by a boost of 1.45. |

</details>

<details>
<summary><b>🤖 Answer generator</b></summary>

An LLM via Groq (model from `GROQ_MODEL`; the evaluation used `qwen/qwen3.8-27b`) or Gemini, with a grounded prompt and `[chunk_id]` citations. Without an API key, the system uses an *extractive fallback*, so the app still works.

</details>

## 📦 Data

| Component | Contents |
|---|---|
| `data/corpus.jsonl` | **5,155 chunks** from **224 public product documents** (datasheets and product pages), 38 vendors, 12 TBM Towers |
| `data/tbm_taxonomy_v5.json` | Definitions of the 12 TBM v5.0.1 towers and their sub-towers |
| `data/tower_corrections.json` | Documented corrections to tower/vendor labels (10 towers, 1 vendor); original labels are kept in `tbm_tower_original` |
| `data/index/` | Prebuilt FAISS index, BM25 index, and metadata |
| `eval/benchmark.json` | **60 labeled queries** |

The dataset contains public product documents only, with no internal or distributor data.

<details>
<summary><b>📋 Benchmark categories</b></summary>

| Cat. | n | Description | Relevant/query |
|---|---|---|---|
| A | 10 | Need + product name | 1 |
| B | 10 | Request with a tower restriction (evaluated with a tower filter) | 1–2 |
| D | 10 | Specific facts; has `gold_facts` (regex) verified against source text | 1 |
| E | 10 | Comparison of two products | 2 |
| F | 20 | **Need without brand or product name**; relevant = all documents meeting the need | 1–10 |

Data validity is checked automatically by `eval/audit_data.py` → [`eval/results/data_audit.md`](eval/results/data_audit.md): relevant IDs exist in the corpus, towers are consistent, gold facts appear in the source text, F queries are free of brand names, and the audit checks for duplicates and generic names.

</details>

## 📊 Experimental Results

### Retrieval (n = 60, top-5 unique products)

| Method | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | nDCG@5 (F) | Router accuracy |
|---|---|---|---|---|---|---|
| BM25 | 0.967 | 0.848 | 0.864 | 0.827 | 0.514 | – |
| Dense | 0.967 | 0.833 | 0.838 | 0.787 | 0.506 | – |
| Hybrid (RRF) | 1.000 | 0.858 | 0.931 | 0.853 | 0.563 | – |
| **TBM-Guided (proposed)** | 1.000 | 0.874 | 0.925 | **0.861** | **0.582** | 0.88 |
| Ablation: semantic router only | 1.000 | 0.865 | 0.903 | 0.846 | 0.541 | 0.68 |

Full details: [`summary.csv`](eval/results/summary.csv), [`per_category.csv`](eval/results/per_category.csv), [`significance.csv`](eval/results/significance.csv).

### Generation (top-5 TBM-Guided context)

| System | Fact recall (D, n=10) | Valid citations | Hallucinated IDs | Citation precision | Two-product coverage (E) | Correct abstention (X, n=8) | False abstention |
|---|---|---|---|---|---|---|---|
| LLM (`qwen/qwen3.8-27b`) | **1.00** | 1.00 | 0.00 | **0.90** | 0.70 | **1.00** | 0.00 |
| Extractive baseline | 0.83 | 1.00 | 0.00 | 0.80 | 0.70 | 0.00 | 0.00 |

### Key findings

- **Categories A, B, and D are at ceiling.** Queries that name a product are already solved by BM25 (nDCG = 1.0), so they do not separate the methods.
- **Category F is the real test.** Without product names, nDCG drops to 0.51–0.58, and this is where hybrid and TBM-Guided outperform BM25 and Dense.
- **TBM-Guided vs Hybrid:** nDCG@5 difference = +0.008 (95% CI −0.009 to +0.027; Wilcoxon p = 0.44); on F only +0.020 (p = 0.48). **The difference is not statistically significant**, so RQ2 is not answered positively at this data scale.
- **The semantic router alone is 68% accurate** and reduces performance; vendor-neutral domain keywords raise router accuracy to 88%.
- **The boost of 1.45 was fixed before evaluation.** Values of 1.2 and 2.0 are reported as a sensitivity analysis, not used to pick the best value on the test data.
- **Generation:** the LLM reaches 1.00 fact recall and 1.00 correct abstention, while the extractive baseline cannot abstain. Two-product coverage is 0.70: two cases (E06, E08) occur because the top-5 context does not contain the second product (a retrieval limit), and one case (E09) because the LLM did not cite the second product even though it was in the context.

<details>
<summary><b>🧪 Evaluation protocol</b></summary>

- **Retrieval** (top-5 unique products): Hit@5, Recall@5 (divided by `min(|relevant|, 5)`), MRR@5, nDCG@5, tower hit rate, and router accuracy.
- **Ablations:** semantic router only (no keywords), boost 1.2 / 1.45 / 2.0.
- **Significance:** paired Wilcoxon signed-rank test per query and bootstrap 95% CI (10,000 resamples) for mean differences against Hybrid.
- **Generation:** fact recall (category D), citation validity and precision, two-product coverage (E), abstention accuracy on the 8 product queries not in the corpus (X01–X08), and false abstention; compared against the extractive baseline. Fact recall is scored automatically with regex against facts verified in the source text, so it measures the *presence* of a fact, not the correctness of every sentence.

</details>

## 🚀 Running the App

```powershell
python -m pip install -r requirements.txt
copy .env.example .env      # optional: set GROQ_API_KEY / GEMINI_API_KEY
streamlit run app.py
```

Open `http://localhost:8501`. Without an API key, the app still runs with the extractive fallback.

**Live demo:** https://tbmrag.streamlit.app/

**Interface features**

| Tab | Function |
|---|---|
| 💬 Product RAG Assistant | Ask product questions, choose the retrieval method, filter by tower, set Top-K, and inspect evidence with scores and sources |
| 🗂️ TBM Taxonomy Explorer | Product distribution per tower, definitions, sub-towers, and product lists |
| 📊 Benchmark & Evaluation | Retrieval results, per-category scores, significance tests, generation results, and data audit |

### Deploying to Streamlit Community Cloud

The public version runs at **https://tbmrag.streamlit.app/**. To deploy your own copy:

1. Go to [share.streamlit.io](https://share.streamlit.io), select this repository, and set the entrypoint to `app.py`.
2. (Optional) Add `GROQ_API_KEY` or `GEMINI_API_KEY` under **App Settings → Secrets**.

## 🔁 Reproducing the Experiments

```powershell
python scripts/apply_corrections.py   # idempotent; rebuilds the index if labels changed
python eval/audit_data.py             # data validity audit
python eval/run_eval.py               # retrieval evaluation + ablations + significance tests
python eval/eval_generation.py        # generation evaluation (requires GROQ_API_KEY / GEMINI_API_KEY)
```

## 📁 Repository Structure

```text
TBM-Product-RAG/
├── app.py                  # Streamlit application
├── src/                    # config, ingest, retriever, taxonomy, generator
├── data/                   # corpus, TBM taxonomy, label corrections, index
├── eval/                   # benchmark, evaluation scripts, and result summaries
├── scripts/                # label correction utility
├── docs/                   # documentation assets
└── .streamlit/config.toml  # interface theme
```

## 🚧 Limitations

- Tower labels were produced by an automatic rule (`tbm_mapping_rule`) and only manually corrected for clear errors, so the tower hit rate is partly circular.
- Gold relevance was built by a single annotator (the author) with text verification; inter-annotator agreement has not been measured.
- With n = 60 queries (F = 20), statistical power is limited; no significant superiority claim is made.
- The corpus contains scraping noise (generic product names, near-duplicate documents, some non-IT documents); see [`data_audit.md`](eval/results/data_audit.md).
- The generation evaluation uses a single LLM; a manual review of a sample of answers is recommended.

## 📄 License

Source code is released under the [MIT License](LICENSE). This license **does not cover** the vendor product documents that form the corpus (`data/`); those remain subject to their owners' copyright and terms.

## 📚 Citation

```bibtex
@misc{tbm_product_rag,
  title  = {TBM-Product-RAG: Retrieval-Augmented Generation Grounded in the TBM Taxonomy v5.0.1
            for IT Infrastructure Product Catalogs},
  author = {Febriyansyah},
  year   = {2026},
  note   = {Research prototype},
  url    = {https://github.com/febriyansyah-apps/TBM-Product-RAG}
}
```

---

<div align="center"><sub>Research prototype — not a purchasing recommendation. Data is sourced from public product documents.</sub></div>
