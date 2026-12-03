# SAMO-SBox Research Studio

**Konstruksi S-Box AES Berbantuan Machine Learning (*Surrogate-Assisted Active Multi-Objective Memetic Search*) & Evaluasi Keamanan Enkripsi Citra Digital**

Team 3 — Mata Kuliah Kriptografi (UNNES Teknik Informatika)

---

## Ringkasan Arsitektur

Seluruh kode riset, pengujian otomatis, dan aplikasi Streamlit menggunakan **satu sumber kebenaran (*single source of truth*)** pada paket `samo_core/`:

```text
UAS/
├── streamlit_app.py                 # Aplikasi Streamlit 5 halaman (Deploy entry point)
├── requirements.txt                 # Dependensi minimal, bebas pickle/sklearn fragility
├── .streamlit/config.toml           # Konfigurasi tema Swiss Academic Lab
├── baboon24.bmp                     # Citra uji standar Mandrill/Baboon (512x512 RGB)
├── samo_core/                       # Mesin inti kriptografi, ML surrogate & analitik citra
│   ├── gf256.py                     # Aljabar GF(2^8), rank GF(2), & 8 S-box referensi literatur
│   ├── metrics.py                   # 28+ metrik eksak (Component NL, SAC, BIC, TO, MTO, GAC, Poly)
│   ├── surrogate.py                 # Spectral Row-XOR (512-dim) Hybrid Surrogate + .npz bebas pickle
│   ├── optimizer.py                 # SAMO-SBox organik (zero hardcoding) + S8 Cycle Optimizer
│   ├── aes_cipher.py                # AES-128 custom S-box (CTR tervektorisasi + CBC) + SAMOIMG2 (HMAC-SHA256)
│   └── image_eval.py                # Entropi Global/Lokal, Chi-Square, Korelasi, NPCR/UACI Wu-2011, Serangan
├── assets/                          # Design tokens 3-lapisan & artefak .npz terlatih (bebas pickle)
├── scripts/                         # Skrip eksperimen reprodusibel & pembangkit notebook
├── tests/                           # Unit test otomatis (FIPS 197, S-box44, HMAC tamper, .npz)
├── research_outputs/                # Seluruh tabel CSV, JSON, dan citra hasil eksperimen terverifikasi
└── Research_SBox_ML_Image_Evaluation_Detailed.ipynb
```

---

## Cara Menjalankan Lokal

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Menjalankan Unit Test & Reproduksi Riset

```bash
# 1. Verifikasi kriptografi (FIPS 197, S-box44, Component NL, rank GF(2), HMAC-SHA256)
python -m unittest discover -s tests -v

# 2. Reproduksi seluruh eksperimen (Ablasi ML, Multi-Seed, Audit 28 Metrik, Mandrill Multi-Trial)
python -u scripts/run_research_pipeline.py
```

---

## Deploy ke Streamlit Community Cloud (1-Klik)

1. Push folder proyek ini ke repository GitHub (`.gitignore` sudah mengecualikan `__pycache__/` dan folder arsip lama `untukdikirim/`).
2. Buka [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Pilih repository & branch Anda, lalu isi:
   - **Main file path:** `streamlit_app.py`
4. Klik **Deploy!**
   - Tidak ada file `.joblib`/pickle sehingga **100% aman dari error versi Python/NumPy/scikit-learn**.
   - Semua artefak `.npz`, `baboon24.bmp`, `assets/tokens.css`, dan `research_outputs/*.csv` langsung terbaca otomatis.

---

## Catatan Ilmiah & Keamanan

- **Ekuivalensi Affine:** Seluruh S-box berbentuk $B(X) = K \cdot X^{-1} \oplus C$ di atas polinomial `0x11B` berada dalam kelas ekuivalensi affine yang sama dengan AES (sehingga Component NL = 112, DU = 4, LAP = 0,0625, BU = 6, Degree = 7, dan jumlah suku polinomial univariat = 9 identik). Keunggulan SAMO-SBox berfokus pada sifat non-invarian affine: keseragaman elemen matriks SAC & BIC-SAC, eliminasi *Fixed Point* (`FP = 0`, `OFP = 0`), topologi siklus tunggal (`256`), dan *Transparency Order*.
- **Peringatan Produksi:** Aplikasi ini adalah prototipe riset akademik. Jangan gunakan AES dengan S-box kustom untuk melindungi data sensitif nyata; gunakan pustaka kriptografi teraudit dengan **AES-GCM** atau **ChaCha20-Poly1305**.
