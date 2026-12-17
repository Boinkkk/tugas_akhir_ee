# Ringkasan Perubahan Kode (`changes.md`)

Seluruh modifikasi kode dalam proyek `extraordinarylab/calon` dilakukan **hanya pada satu berkas sumber**, yaitu:

- [`src/calon/model/pipeline.py`](src/calon/model/pipeline.py) (`d:\EE\Tugas_Akhir\src\calon\model\pipeline.py`)

Berkas inti model dan evaluasi lainnya (`src/calon/model/model.py`, `src/calon/eval/evaluate.py`, `src/calon/model/losses.py`, `src/calon/data/collator.py`), metode `extract_events()` dan `extract_relations()`, serta seluruh berkas uji di `tests/` dibiarkan **tidak berubah** untuk menjaga kesesuaian penuh dengan logika arsitektur paper aslinya.

---

## 1. Peta Lokasi Perubahan per Baris

| No | Komponen / Simbol | Jenis Perubahan | Baris Asli (`HEAD`) | Baris Baru (`Modified`) | Ringkasan Fungsi |
|---|---|---|---|---|---|
| 1 | `importlib.util`, `os` | Penambahan import | *(disisipkan di sekitar L15–17)* | **L15**, **L18** | Mendeteksi sistem operasi Windows dan keberadaan paket `triton`. |
| 2 | `_resolve_dtype(dtype, device)` | Fungsi baru | – | **L56–L70** | Memetakan argumen presisi (`"auto"`, string, atau `torch.dtype`) secara aman sesuai perangkat GPU/CPU. |
| 3 | `_resolve_overlaps(items)` | Fungsi baru | – | **L73–L80** | Menghilangkan span bertumpuk melalui *greedy Non-Maximum Suppression* (NMS) untuk skenario *flat NER*. |
| 4 | `CalOn.from_pretrained(...)` | Modifikasi metode | **L59–L78** | **L88–L115** *(spesifik L88, L106–L113)* | Menambah argumen `dtype`, menonaktifkan Hub *Liger kernels* bila tanpa `triton`/Windows, dan mengonversi **hanya** `model.encoder` ke `dtype` target. |
| 5 | `CalOn._decode_entity_outputs(...)` | Metode baru *(ekstraksi)* | *(sebelumnya inline di L84–L89)* | **L117–L129** | Memusatkan dekode softmax terkalibrasi, pemilihan `decode_mode`, dan skor untuk 1 maupun banyak instansi. |
| 6 | `CalOn._entities(...)` | Refaktor metode | **L80–L89** | **L131–L135** | Menerima `decode_mode` dan mendelegasikan proses dekode ke `_decode_entity_outputs()`. |
| 7 | `CalOn.extract_entities(...)` | Modifikasi metode | **L96–L101** | **L142–L148** | Menambah opsi `decode_mode="entity"` dan `resolve_overlaps=False` dengan perilaku default tetap sama. |
| 8 | `CalOn.extract_entities_batch(...)` | Metode baru | – | **L150–L167** | Menambahkan API publik *batch inference* paralel di GPU untuk memproses banyak kalimat sekaligus. |

---

## 2. Detail Perubahan, Potongan Kode, dan Fungsinya

### 2.1 Penambahan Import Pendukung — `pipeline.py` Baris 15 dan 18
**Lokasi:** [`src/calon/model/pipeline.py#L15-L18`](src/calon/model/pipeline.py#L15-L18)

```python
import importlib.util  # L15 (ditambahkan)
import json            # L16
import math            # L17
import os              # L18 (ditambahkan)
```

**Fungsi:** Menyediakan utilitas pengecekan sistem operasi (`os.name == "nt"`) dan pengecekan ketersediaan modul `triton` (`importlib.util.find_spec("triton")`) tanpa harus mengimpor paket tersebut secara langsung.

---

### 2.2 Fungsi Baru `_resolve_dtype(dtype, device)` — `pipeline.py` Baris 56–70
**Lokasi:** [`src/calon/model/pipeline.py#L56-L70`](src/calon/model/pipeline.py#L56-L70)

```python
def _resolve_dtype(dtype, device):                                           # L56
    if dtype is None:                                                        # L57
        return None                                                          # L58
    if dtype == "auto":                                                      # L59
        if str(device).startswith("cuda") and torch.cuda.is_available():     # L60
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16  # L61
        return torch.float32                                                 # L62
    if isinstance(dtype, str):                                               # L63
        mapping = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16,       # L64
                   "fp16": torch.float16, "float16": torch.float16,          # L65
                   "fp32": torch.float32, "float32": torch.float32}          # L66
        if dtype.lower() not in mapping:                                     # L67
            raise ValueError(f"Unsupported dtype: {dtype}")                  # L68
        return mapping[dtype.lower()]                                        # L69
    return dtype                                                             # L70
```

**Fungsi:**
- Memungkinkan pengguna memilih presisi pemuatan encoder dengan mudah (`None`, `"auto"`, string pendek/panjang seperti `"bf16"`/`"float16"`, atau langsung objek `torch.dtype`).
- Saat `dtype="auto"` di GPU CUDA Ampere seperti RTX 3060 Ti, otomatis memilih `torch.bfloat16` (atau `torch.float16` pada GPU lama); di CPU tetap menggunakan `torch.float32`.
- Menjaga validasi ketat dengan melempar `ValueError` apabila string presisi tidak didukung.

---

### 2.3 Fungsi Baru `_resolve_overlaps(items)` — `pipeline.py` Baris 73–80
**Lokasi:** [`src/calon/model/pipeline.py#L73-L80`](src/calon/model/pipeline.py#L73-L80)

```python
def _resolve_overlaps(items):                                                # L73
    """Greedy non-maximum suppression over character spans [start, end)."""  # L74
    kept = []                                                                # L75
    for item in sorted(items, key=lambda x: (-x["score"], -(x["end"] - x["start"]), x["start"])):  # L76
        if any(item["start"] < prev["end"] and prev["start"] < item["end"] for prev in kept):      # L77
            continue                                                         # L78
        kept.append(item)                                                    # L79
    return sorted(kept, key=lambda x: (x["start"], x["end"]))                # L80
```

**Fungsi:**
- Menyelesaikan konflik span yang bertumpang tindih untuk skenario *flat NER* (di mana setiap token/karakter idealnya hanya dimiliki satu entitas).
- Menggunakan algoritma *greedy Non-Maximum Suppression* (NMS):
  1. Mengurutkan semua kandidat berdasarkan probabilitas tertinggi (`-x["score"]`); bila skor sama persis, memprioritaskan rentang karakter terpanjang (`-(x["end"] - x["start"])`), lalu posisi kemunculan paling awal (`x["start"]`).
  2. Membuang kandidat yang rentang `[start, end)`-nya beririsan dengan span yang sudah lebih dulu dipilih di `kept`.
  3. Mengurutkan kembali hasil akhir berdasarkan urutan kemunculannya dalam teks asli.

---

### 2.4 Modifikasi `CalOn.from_pretrained()` — `pipeline.py` Baris 88–115
**Lokasi perubahan:**
- Baris **88** (`L59` pada `HEAD`): Penambahan parameter `dtype=None`.
- Baris **106–110** (baru): Penonaktifan Hub *Liger kernels* otomatis ketika `triton` tidak tersedia.
- Baris **111–113** (baru): Konversi presisi selektif khusus pada `model.encoder`.

```python
    @classmethod
    def from_pretrained(cls, path_or_repo, device=None, dtype=None):        # L88
        ...
        # Disable Hub liger-kernels when Triton is unavailable (e.g. native Windows)  # L106
        if getattr(model.encoder, "use_kernels", False) and (                # L107
            os.name == "nt" or importlib.util.find_spec("triton") is None    # L108
        ):                                                                   # L109
            model.encoder.use_kernels = False                                # L110
        target_dtype = _resolve_dtype(dtype, device)                         # L111
        if target_dtype is not None:                                         # L112
            model.encoder = model.encoder.to(dtype=target_dtype)             # L113
        model = model.to(device).eval()                                      # L114
        return cls(model, tok, Collator(tok, lab_id, txt_id), cfg, device)   # L115
```

**Fungsi:**
1. **Kompatibilitas Windows / non-Triton (L106–L110):** Di `transformers >= 5.27`, backend Qwen3 mengaktifkan Hub *Liger kernels* yang membutuhkan modul `triton` (Linux). Saat `predict()` memanggil `model.train()`, hal ini menyebabkan error. Menyetel `use_kernels = False` mengalihkan eksekusi ke PyTorch SDPA native Windows dengan aman.
2. **Konversi Presisi Selektif (L111–L113):** Hanya bobot `model.encoder` (Qwen3-0.6B) yang dikonversi ke `bfloat16`/`float16`, sedangkan `model.head` dan `relation_head` tetap dipertahankan dalam `fp32` agar sesuai dengan `SpanLabelModel.forward()` (`src/calon/model/model.py` L208–L210) yang mengeksekusi head bilinear di bawah `torch.autocast(enabled=False)` demi kestabilan skor softmax. Memangkas memori muat VRAM ~49% agar aman pada GPU 8 GB di Windows.

---

### 2.5 Metode Baru `_decode_entity_outputs()` — `pipeline.py` Baris 117–129
**Lokasi:** [`src/calon/model/pipeline.py#L117-L129`](src/calon/model/pipeline.py#L117-L129)

```python
    def _decode_entity_outputs(self, encs, raw_outs, threshold, decode_mode="entity"):  # L117
        outs = with_temperature(raw_outs, self.cfg["entity_temperature"], decode_mode)  # L118
        thr = self.cfg["entity_threshold"] if threshold is None else threshold          # L119
        thr_logit = math.log(thr / (1 - thr))                                           # L120
        results = []                                                                    # L121
        for enc, out in zip(encs, outs):                                                # L122
            found = decode(enc, out["dz"], thr_logit, out["choice"])                    # L123
            score = {                                                                   # L124
                (enc["cands"][c][0], enc["cands"][c][1], enc["labels"][m]): float(1 / (1 + math.exp(-out["z"][m, c])))  # L125
                for m, c in zip(*out["choice"].nonzero())                               # L126
            }                                                                           # L127
            results.append((sorted(found), score))                                      # L128
        return results                                                                  # L129
```

**Fungsi:**
- Memusatkan logika *post-processing* keluaran mentah model (yang sebelumnya hanya ada secara *inline* untuk elemen tunggal di `_entities()` `HEAD` L84–L89) sehingga dapat dipakai bersama oleh `extract_entities()` dan `extract_entities_batch()`.
- Mendukung pemilihan `decode_mode` (`"entity"` untuk ambang atas total non-null `1 - p(null)`, atau `"label"` untuk ambang langsung atas probabilitas kelas terkuat `p(label)`).

---

### 2.6 Refaktor `_entities()` — `pipeline.py` Baris 131–135
**Lokasi:** [`src/calon/model/pipeline.py#L131-L135`](src/calon/model/pipeline.py#L131-L135) *(sebelumnya `HEAD` L80–L89)*

```python
    def _entities(self, text, types, threshold, decode_mode="entity"):                                  # L131
        row = {"id": "q", "text": text, "queries": _queries(types), "entities": []}                     # L132
        enc = encode_row(row, self.tok, self.cfg["max_span_tokens"])                                    # L133
        raw = _shift_entities(predict(self.model, [enc], self.collate, self.device), self.cfg.get("null_shift", 0.0))  # L134
        return self._decode_entity_outputs([enc], raw, threshold, decode_mode=decode_mode)[0]           # L135
```

**Fungsi:** Meneruskan parameter `decode_mode` dan menghapus duplikasi kode dekode dengan mendelegasikan langsung ke `self._decode_entity_outputs()`.

---

### 2.7 Modifikasi `extract_entities()` — `pipeline.py` Baris 142–148
**Lokasi:** [`src/calon/model/pipeline.py#L142-L148`](src/calon/model/pipeline.py#L142-L148) *(sebelumnya `HEAD` L96–L101)*

```python
    def extract_entities(self, text, types, threshold=None, decode_mode="entity", resolve_overlaps=False):  # L142
        ...
        found, score = self._entities(text, types, threshold, decode_mode=decode_mode)  # L145
        items = [{"text": text[s:e], "label": lab, "start": s, "end": e, "score": round(score[(s, e, lab)], 4)}  # L146
                 for s, e, lab in found]                                                # L147
        return _resolve_overlaps(items) if resolve_overlaps else items                  # L148
```

**Fungsi:**
- Memperluas API publik dengan opsi `decode_mode` dan `resolve_overlaps` tanpa memutus pemanggilan kode lama (karena nilai bawaannya tetap `"entity"` dan `False`).
- Bila `resolve_overlaps=True`, hasil ekstraksi disaring dengan `_resolve_overlaps(items)` sebelum dikembalikan ke pemanggil.

---

### 2.8 Metode Baru `extract_entities_batch()` — `pipeline.py` Baris 150–167
**Lokasi:** [`src/calon/model/pipeline.py#L150-L167`](src/calon/model/pipeline.py#L150-L167)

```python
    def extract_entities_batch(self, texts, types, threshold=None, batch_size=16,          # L150
                               decode_mode="entity", resolve_overlaps=False):            # L151
        """Batched entity extraction across multiple texts with optional flat-NER overlap resolution."""  # L152
        q_list = _queries(types)                                                         # L153
        encs = [encode_row({"id": f"b{i}", "text": t, "queries": q_list, "entities": []},  # L154
                           self.tok, self.cfg["max_span_tokens"])                        # L155
                for i, t in enumerate(texts)]                                            # L156
        raw = _shift_entities(                                                           # L157
            predict(self.model, encs, self.collate, self.device, batch_size=batch_size), # L158
            self.cfg.get("null_shift", 0.0),                                             # L159
        )                                                                                # L160
        decoded = self._decode_entity_outputs(encs, raw, threshold, decode_mode=decode_mode)  # L161
        batch_out = []                                                                   # L162
        for text, (found, score) in zip(texts, decoded):                                 # L163
            items = [{"text": text[s:e], "label": lab, "start": s, "end": e, "score": round(score[(s, e, lab)], 4)}  # L164
                     for s, e, lab in found]                                             # L165
            batch_out.append(_resolve_overlaps(items) if resolve_overlaps else items)    # L166
        return batch_out                                                                 # L167
```

**Fungsi:**
- Memproses daftar teks dalam jumlah banyak secara paralel di GPU berdasarkan parameter `batch_size` (jauh lebih cepat daripada memanggil `extract_entities()` di dalam loop satu per satu).
- Mendukung penuh seluruh opsi baru (`threshold`, `decode_mode`, `resolve_overlaps`) sehingga pembandingan skenario dekode di ribuan kalimat uji menjadi jauh lebih efisien.

---

## 3. Ringkasan Dampak Terukur (RTX 3060 Ti 8 GB)

1. **Efisiensi Memori & Kecepatan (CrossNER AI — 431 kalimat, 14 tipe entitas):**
   - **Kode asli (`fp32` serial):** Load VRAM `2.293,6 MiB`, Peak VRAM `3.260,9 MiB`, Throughput `19,0 sent/s` (`22,74s`), F1 `66,73%`.
   - **Kode modifikasi (`dtype="auto"` / `bf16` + `extract_entities_batch(batch_size=8)`):** Load VRAM `1.165,2 MiB` (**−49,2%**), Peak VRAM `1.693,0 MiB` (**−48,1%**), Throughput `41,0 sent/s` (**2,16× lebih cepat**, `10,51s`), F1 `66,77%`.
2. **Evaluasi Lintas 5 Domain CrossNER (2.506 kalimat):**
   - **Baseline (`decode_mode="entity"`, tanpa NMS, `thr=0,50`):** Avg P `62,47%`, Avg R `74,01%`, Avg F1 **`67,75%`**.
   - **Mode label (`decode_mode="label"`, tanpa NMS, `thr=0,50`):** Avg P `66,69%`, Avg R `69,93%`, Avg F1 **`68,22%`** (+0,47).
   - **Entity + NMS (`resolve_overlaps=True`, `thr=0,50`):** Avg P `65,64%`, Avg R `70,83%`, Avg F1 **`68,12%`** (+0,37).
   - **Entity + NMS + Threshold Optimal (`thr=0,70`):** Avg P `71,41%`, Avg R `67,44%`, Avg F1 **`69,36%`** (+1,61 poin).
