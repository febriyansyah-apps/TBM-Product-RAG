# Audit Data Penelitian TBM-Product-RAG

## 1. Ringkasan korpus

- Chunk: **5155**, produk/dokumen: **224**, vendor: **38**
- Versi korpus: `s2d-tbm5-69cc2dd852d71c106f34`, taksonomi TBM `5.0.1`

| Tower | Dokumen | Chunk |
|---|---|---|
| Data Center | 22 | 166 |
| Network | 22 | 574 |
| Smart Devices | 22 | 630 |
| Compute | 22 | 1531 |
| Security | 21 | 265 |
| Storage | 20 | 387 |
| Delivery | 20 | 221 |
| Data | 20 | 482 |
| Risk & Compliance | 19 | 237 |
| Application | 18 | 265 |
| End User | 14 | 363 |
| Tech Management | 4 | 34 |

## 2. Koreksi label (data/tower_corrections.json)

Diterapkan pada 11 dokumen dari 11 aturan.

| Dokumen | Produk | Sebelum | Sesudah |
|---|---|---|---|
| `DOC-PDF-611458c8` | DSS7016DR-S2 All-in-one Security System for Enterp | End User | Smart Devices |
| `DOC-PDF-fdf613ab` | HPE Edgeline EL8000t Converged Edge System Data sh | End User | Compute |
| `DOC-PDF-2cc2d23c` | NVIDIA Accelerators for HPE | End User | Compute |
| `DOC-PDF-d28ebb89` | Cisco UCS C220/C240/B200 M5 Memory Guide Addendum | Cisco Meraki | Cisco |
| `DOC-PDF-ec4e27b7` | PA-5400 Series | Application | Security |
| `DOC-PDF-48591b9c` | RG-CAP72-I Datasheet Official | Risk & Compliance | Network |
| `DOC-WEB-a3462164` | DVA1622 | Synology Inc. | End User | Smart Devices |
| `DOC-WEB-1cb36e5d` | Cisco Catalyst Center Global Manager 1.3.1 Data Sh | End User | Network |
| `DOC-WEB-949cbd9a` | Galaxy VS ASI pour batteries externes Caractéristi | Application | Data Center |
| `DOC-WEB-70fe3c28` | Static Transfer Switches | Network | Data Center |
| `DOC-WEB-902022b6` | Manage Catalyst Center Controllers in Dashboard -  | End User | Network |

## 3. Validitas gold label benchmark

Kategori: A=10, B=10, D=10, E=10, F=20 (total 60)
- Semua relevant_product_ids ada di korpus, tower konsisten, 31 gold fact terverifikasi di teks sumber, query F bebas nama merek: **YA**
- Ukuran himpunan relevan per query: {1: 29, 2: 16, 3: 7, 4: 4, 5: 1, 6: 1, 8: 1, 10: 1}

## 4. Catatan kualitas data (keterbatasan, tidak diubah)

- Pasangan dokumen hampir duplikat (Jaccard chunk > 0.5): 2
  - `DOC-PDF-620cd5c0` ~ `DOC-PDF-c05aa53b` (HPE Alletra dHCI) J=0.54
  - `DOC-WEB-88b0f071` ~ `DOC-WEB-e6cbb004` (Dahua 8CH 1-Bay Smart 1U NETWORK VIDEO R) J=0.66
- Dokumen dengan product_name generik hasil scraping (mis. "Download Download"): 23 -> nama tidak informatif; retrieval bergantung pada isi teks.
- Dokumen sangat pendek (<= 2 chunk): 19
- Label tower dihasilkan aturan otomatis (`tbm_mapping_rule`), bukan anotasi manusia: {'processing_and_virtualization': 1438, 'physical_sensors_and_surveillance': 354, 'connectivity': 345, 'storage_and_backup': 315, 'cloud_product_context:data_services': 265, 'body:workspace_hardware': 241}
- Sebagian dokumen bukan perangkat TI murni (mis. Kidde fire suppression untuk spray booth, kontrol nyala burner) -> noise domain.

## 5. Hasil pemeriksaan

- ✅ Tidak ada masalah yang memblokir.
