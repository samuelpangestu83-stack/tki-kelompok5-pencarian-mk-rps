# tki-kelompok5-pencarian-mk-rps
Tugas Project Temu Kembali Informasi - Sistem pencarian dan rekomendasi mata kuliah dari RPS Prodi STI UNJ (KEL 5)


## Struktur
- `src/extract.py` ekstraksi RPS -> dokumen terstruktur (nama, deskripsi, CPMK, pokok bahasan)
- `src/preprocess.py` normalisasi, tokenisasi, stopword, stemming Sastrawi
- `src/index.py` inverted index buatan sendiri (field-aware)
- `src/ranking.py` TF-IDF (cosine) dan BM25 dengan bobot per field
- `app.py` + `templates/` antarmuka Flask
