<div align="center">

# 🧭 TBM-Product-RAG

**Retrieval-Augmented Generation Berbasis TBM Taxonomy v5.0.1 untuk Katalog Produk Infrastruktur TI**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Dense%20Retrieval-1f6feb)
![BM25](https://img.shields.io/badge/BM25-Lexical-6e7781)
![Taxonomy](https://img.shields.io/badge/TBM%20Taxonomy-v5.0.1-2da44e)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)
![License](https://img.shields.io/badge/License-MIT-blue)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-tbmrag.streamlit.app-FF4B4B?logo=streamlit&logoColor=white)](https://tbmrag.streamlit.app/)

[Ringkasan](#-ringkasan) · [Arsitektur](#-arsitektur) · [Data](#-data) · [Hasil](#-hasil-eksperimen) · [Menjalankan](#-menjalankan) · [Reproduksi](#-reproduksi-eksperimen) · [Keterbatasan](#-keterbatasan)

<img src="docs/app-preview.png" alt="Antarmuka TBM-Product-RAG" width="880">

</div>

---

## 📌 Ringkasan

Pencarian produk infrastruktur TI sering gagal ketika pengguna menyatakan **kebutuhan** tanpa menyebut nama merek atau model. Pencocokan kata kunci (BM25) unggul untuk kode SKU, tetapi lemah pada kueri berbasis kebutuhan; pencarian semantik menutup sebagian celah tersebut, namun tidak memanfaatkan struktur domain.

Penelitian ini mengajukan **TBM-Guided Hybrid Retrieval**: sebuah *router zero-shot* memetakan kueri ke **TBM Council Technology Resource Tower**, lalu skor chunk pada tower terprediksi diperkuat (*boost*) di atas *Reciprocal Rank Fusion* antara BM25 dan FAISS. Jawaban dihasilkan oleh LLM yang dibatasi pada konteks dokumen (*grounded*) dengan sitasi `[chunk_id]`.

**Pertanyaan penelitian**

| | Pertanyaan |
|---|---|
| **RQ1** | Apakah retrieval hybrid (BM25 + dense) lebih baik daripada masing-masing metode tunggal pada kueri produk TI? |
| **RQ2** | Apakah panduan TBM Taxonomy meningkatkan kualitas retrieval dibanding hybrid biasa, khususnya untuk kueri tanpa nama produk? |
| **RQ3** | Seberapa setia (*faithful*) jawaban LLM terhadap dokumen sumber, termasuk kemampuan abstain untuk produk yang tidak ada di korpus? |

## 🧩 Arsitektur

```mermaid
flowchart LR
    Q["Kueri pengguna"] --> R["TBM Router<br/>(embedding + kata kunci domain)"]
    Q --> B["BM25<br/>(lexical)"]
    Q --> D["FAISS<br/>(dense, MiniLM multilingual)"]
    B --> F["Reciprocal Rank Fusion<br/>k = 60"]
    D --> F
    R -- "tower terprediksi" --> T["Boost x1.45<br/>pada chunk di tower terprediksi"]
    F --> T
    T --> K["Top-K chunk"]
    K --> G["Generator grounded<br/>Groq / Gemini / ekstraktif"]
    G --> A["Jawaban + sitasi chunk_id<br/>atau abstain"]
```

<details>
<summary><b>🔎 Empat metode retrieval yang dibandingkan</b></summary>

| # | Metode | Deskripsi |
|---|---|---|
| 1 | **BM25** (lexical baseline) | Pencocokan kata kunci dan kode SKU/model produk. |
| 2 | **Dense** (FAISS + FastEmbed) | Pencarian semantik dengan `paraphrase-multilingual-MiniLM-L12-v2`. |
| 3 | **Hybrid** (BM25 + FAISS) | Penggabungan peringkat via *Reciprocal Rank Fusion* (RRF, k = 60). |
| 4 | **TBM-Guided Hybrid** (usulan) | Router zero-shot memetakan kueri ke TBM Tower (kemiripan embedding terhadap definisi tower + kata kunci domain netral-vendor); skor RRF chunk pada tower terprediksi dikalikan *boost* 1,45. |

</details>

<details>
<summary><b>🤖 Generator jawaban</b></summary>

LLM via Groq (model dari `GROQ_MODEL`; evaluasi memakai `qwen/qwen3.8-27b`) atau Gemini, dengan *prompt* grounded dan sitasi `[chunk_id]`. Tanpa API key, sistem memakai *extractive fallback* sehingga aplikasi tetap berjalan.

</details>

## 📦 Data

| Komponen | Isi |
|---|---|
| `data/corpus.jsonl` | **5.155 chunk** dari **224 dokumen** produk publik (datasheet/halaman produk), 38 vendor, 12 TBM Tower |
| `data/tbm_taxonomy_v5.json` | Definisi 12 tower dan sub-tower TBM v5.0.1 |
| `data/tower_corrections.json` | Koreksi label tower/vendor terdokumentasi (10 tower, 1 vendor); label asli disimpan di `tbm_tower_original` |
| `data/index/` | Indeks FAISS, BM25, dan metadata yang sudah dibangun |
| `eval/benchmark.json` | **60 kueri** berlabel |

Dataset hanya memuat dokumen produk publik, tanpa data internal atau distributor. Hak cipta dokumen sumber tetap milik masing-masing vendor; setiap chunk menyertakan `source_url` asal dokumennya, dan korpus disertakan semata-mata untuk keperluan riset dan reproduksi.

<details>
<summary><b>📋 Kategori benchmark</b></summary>

| Kat. | n | Deskripsi | Relevan/kueri |
|---|---|---|---|
| A | 10 | Kebutuhan + nama produk | 1 |
| B | 10 | Permintaan dengan pembatasan tower (dievaluasi dengan filter tower) | 1–2 |
| D | 10 | Fakta spesifik; memiliki `gold_facts` (regex) yang diverifikasi dari teks sumber | 1 |
| E | 10 | Perbandingan dua produk | 2 |
| F | 20 | **Kebutuhan tanpa nama merek/produk**; relevan = semua dokumen yang memenuhi kebutuhan | 1–10 |

Validitas data diperiksa otomatis oleh `eval/audit_data.py` → [`eval/results/data_audit.md`](eval/results/data_audit.md): ID relevan ada di korpus, tower konsisten, *gold fact* ada di teks sumber, kueri F bebas nama merek, serta pemeriksaan duplikat dan nama generik.

</details>

## 📊 Hasil Eksperimen

### Retrieval (n = 60, top-5 produk unik)

| Metode | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | nDCG@5 (F) | Akurasi router |
|---|---|---|---|---|---|---|
| BM25 | 0,967 | 0,848 | 0,864 | 0,827 | 0,514 | – |
| Dense | 0,967 | 0,833 | 0,838 | 0,787 | 0,506 | – |
| Hybrid (RRF) | 1,000 | 0,858 | 0,931 | 0,853 | 0,563 | – |
| **TBM-Guided (usulan)** | 1,000 | 0,874 | 0,925 | **0,861** | **0,582** | 0,88 |
| Ablasi: router semantik saja | 1,000 | 0,865 | 0,903 | 0,846 | 0,541 | 0,68 |

Rincian lengkap: [`summary.csv`](eval/results/summary.csv), [`per_category.csv`](eval/results/per_category.csv), [`significance.csv`](eval/results/significance.csv).

### Generasi (konteks top-5 TBM-Guided)

| Sistem | Fact recall (D, n=10) | Sitasi valid | ID halusinasi | Presisi sitasi | Cakupan 2 produk (E) | Abstain benar (X, n=8) | False abstain |
|---|---|---|---|---|---|---|---|
| LLM (`qwen/qwen3.8-27b`) | **1,00** | 1,00 | 0,00 | **0,90** | 0,70 | **1,00** | 0,00 |
| Baseline ekstraktif | 0,83 | 1,00 | 0,00 | 0,80 | 0,70 | 0,00 | 0,00 |

### Temuan utama

- **Kategori A, B, D bersifat *ceiling*.** Kueri yang menyebut nama produk sudah diselesaikan BM25 dengan sempurna (nDCG = 1,0), sehingga tidak membedakan metode.
- **Kategori F adalah ujian sesungguhnya.** Tanpa nama produk, nDCG turun ke 0,51–0,58, dan di sinilah hybrid dan TBM-Guided unggul atas BM25 dan Dense.
- **TBM-Guided vs Hybrid:** selisih nDCG@5 = +0,008 (95% CI −0,009…+0,027; Wilcoxon p = 0,44); khusus F +0,020 (p = 0,48). **Perbedaan ini tidak signifikan secara statistik**, sehingga RQ2 belum terjawab positif pada skala data ini.
- **Router semantik saja hanya 68% akurat** dan menurunkan kinerja; kata kunci domain netral-vendor menaikkan akurasi router menjadi 88%.
- **Nilai *boost* 1,45 ditetapkan sebelum evaluasi.** Variasi 1,2 dan 2,0 dilaporkan sebagai analisis sensitivitas, bukan untuk memilih nilai terbaik pada data uji.
- **Generasi:** LLM mencapai *fact recall* 1,00 dan abstain benar 1,00, sedangkan baseline ekstraktif tidak mampu abstain. Cakupan E = 0,70: dua kasus (E06, E08) disebabkan konteks top-5 tidak memuat produk kedua (batas retrieval), satu kasus (E09) karena LLM tidak mengutip produk kedua yang ada di konteks.

<details>
<summary><b>🧪 Protokol evaluasi</b></summary>

- **Retrieval** (top-5 produk unik): Hit@5, Recall@5 (dibagi `min(|relevan|, 5)`), MRR@5, nDCG@5, *tower hit rate*, akurasi router.
- **Ablasi:** router semantik saja (tanpa kata kunci), *boost* 1,2 / 1,45 / 2,0.
- **Signifikansi:** Wilcoxon signed-rank berpasangan per kueri dan *bootstrap* 95% CI (10.000 resample) untuk selisih rata-rata terhadap Hybrid.
- **Generasi:** *fact recall* (kategori D), validitas dan presisi sitasi, cakupan dua produk (E), ketepatan abstain pada 8 kueri produk yang tidak ada di korpus (X01–X08), dan *false abstain*; dibandingkan dengan baseline ekstraktif. *Fact recall* dinilai otomatis dengan regex terhadap fakta yang diverifikasi di teks sumber, jadi mengukur *kehadiran* fakta, bukan kebenaran seluruh kalimat.

</details>

> 🔗 **Demo langsung:** https://tbmrag.streamlit.app/

## 🚀 Menjalankan

```powershell
python -m pip install -r requirements.txt
copy .env.example .env      # opsional: isi GROQ_API_KEY / GEMINI_API_KEY
streamlit run app.py
```

Buka `http://localhost:8501`. Tanpa API key, aplikasi tetap berjalan dengan *extractive fallback*.

**Fitur antarmuka**

| Tab | Fungsi |
|---|---|
| 💬 Product RAG Assistant | Tanya-jawab produk, pilih metode retrieval, filter tower, Top-K, lihat bukti dokumen beserta skor dan sumber |
| 🗂️ TBM Taxonomy Explorer | Sebaran produk per tower, definisi, sub-tower, dan daftar produk |
| 📊 Benchmark & Evaluasi Riset | Hasil retrieval, per kategori, uji signifikansi, generasi, dan audit data |

### Deploy ke Streamlit Community Cloud

Versi publik berjalan di **https://tbmrag.streamlit.app/**. Untuk men-deploy ulang sendiri:

1. Buka [share.streamlit.io](https://share.streamlit.io), pilih repositori ini dan entrypoint `app.py`.
2. (Opsional) Tambahkan `GROQ_API_KEY` atau `GEMINI_API_KEY` di **App Settings → Secrets**.

## 🔁 Reproduksi Eksperimen

```powershell
python scripts/apply_corrections.py   # idempoten; membangun ulang indeks bila ada label berubah
python eval/audit_data.py             # audit validitas data
python eval/run_eval.py               # evaluasi retrieval + ablasi + uji signifikansi
python eval/eval_generation.py        # evaluasi generasi (butuh GROQ_API_KEY / GEMINI_API_KEY)
```

## 📁 Struktur Repositori

```text
TBM-Product-RAG/
├── app.py                  # Aplikasi Streamlit
├── src/                    # config, ingest, retriever, taxonomy, generator
├── data/                   # korpus, taksonomi TBM, koreksi label, indeks
├── eval/                   # benchmark, skrip evaluasi, dan ringkasan hasil
├── scripts/                # utilitas koreksi label
├── docs/                   # aset dokumentasi
└── .streamlit/config.toml  # tema antarmuka
```

## 🚧 Keterbatasan

- Label tower dihasilkan aturan otomatis (`tbm_mapping_rule`) dan hanya dikoreksi manual untuk kesalahan yang jelas, sehingga *tower hit rate* sebagian bersifat sirkular.
- *Gold relevance* disusun oleh satu anotator (penulis) dengan verifikasi teks; belum ada *inter-annotator agreement*.
- n = 60 kueri (F = 20) sehingga daya statistik terbatas; tidak ada klaim superioritas yang signifikan.
- Korpus memuat noise hasil *scraping* (nama produk generik, dokumen hampir duplikat, beberapa dokumen non-TI); lihat [`data_audit.md`](eval/results/data_audit.md).
- Evaluasi generasi memakai satu model LLM; disarankan pemeriksaan manual atas sampel jawaban.

## 📄 Lisensi

Kode sumber dirilis di bawah [Lisensi MIT](LICENSE). Lisensi ini **tidak mencakup** dokumen produk vendor yang menjadi sumber korpus (`data/`); dokumen tersebut tetap tunduk pada hak cipta dan ketentuan pemiliknya masing-masing.

## 📚 Sitasi

```bibtex
@misc{tbm_product_rag,
  title  = {TBM-Product-RAG: Retrieval-Augmented Generation Berbasis TBM Taxonomy v5.0.1
            untuk Katalog Produk Infrastruktur TI},
  author = {Febriyansyah},
  year   = {2026},
  note   = {Prototipe riset},
  url    = {https://github.com/febriyansyah-apps/TBM-Product-RAG}
}
```

---

<div align="center"><sub>Prototipe riset — bukan rekomendasi pembelian. Data bersumber dari dokumen produk publik.</sub></div>
