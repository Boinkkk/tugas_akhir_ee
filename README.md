# Tugas Akhir & Praktikum Information Extraction (EE)

Repositori ini berisi rangkaian pengerjaan tugas Information Extraction (IE) / Named Entity Recognition (NER) hingga Tugas Akhir:

- **`TUGAS_5/`** — Eksperimen NER berbasis Deep Learning (Bi-LSTM + Word2Vec/CBOW) pada dataset hukum/pidana, beserta laporan PDF dan dependensi pada `TUGAS_5/requirements.txt` (Python 3.10.20).
- **`TUGAS_6/`** — Konversi dataset dan pre-training/fine-tuning model Transformer Bahasa Indonesia (`cahya/bert-base-indonesian-522M`, `indolem/indobert-base-uncased`, `cahya/roberta-base-indonesian-522M`, `Venkatesh4342/xlm-roberta-base-NER-ind`), skenario coba & modifikasi, laporan PDF, serta dependensi pada `TUGAS_6/requirements.txt` (Python 3.14.5).
- **`Tugas_Akhir/`** — Implementasi, duplikasi, dan modifikasi **CalOn** (*Calibrated Zero-Shot Entity, Relation, and Event Extraction*, berbasis [`extraordinarylab/calon`](https://github.com/extraordinarylab/calon.git) commit `0e4e658`) beserta dokumentasi perubahan (`Tugas_Akhir/changes.md`), tiga laporan UAS (`UAS-Code-230411200206.pdf`, `UAS-Summary-230411200206.pdf`, `UAS-Modif-230411200206.pdf`), dan dependensi pada `Tugas_Akhir/requirements.txt` (Python 3.12.13).

## Reproduksi Environment

Setiap folder aktif memiliki file `requirements.txt` masing-masing serta dataset `.csv` pada `TUGAS_5/` dan `TUGAS_6/` (folder `TUGAS_3/`, `TUGAS_4/`, `.cache/`, virtual environment `.venv/`, bobot model biner `.pth`/`.h5`, serta file pribadi di-ignore dari Git):

```bash
# Contoh untuk Tugas_Akhir (dari dalam folder Tugas_Akhir)
pip install -r requirements.txt

# Contoh dengan uv
uv sync
```
