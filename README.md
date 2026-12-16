# Pembaca Plat Nomor Indonesia

Sistem yang membaca plat nomor kendaraan Indonesia dari foto, lalu menjawab beberapa pertanyaan praktis: **dari kota mana kendaraan ini terdaftar, jenis platnya apa, kendaraannya EV (listrik) atau ICE (BBM), dan apakah melanggar ganjil-genap hari ini?**

**Demo:** _(link Hugging Face Spaces)_

![Contoh hasil](assets/contoh_hasil.png)
<sub>Nomor plat pada contoh di-blur.</sub>

## Apa yang dilakukan

```
Foto → Deteksi plat (YOLO11n) → Baca teks (EasyOCR) → Koreksi format plat
     → Wilayah (kota/kabupaten) → Warna plat → Lis biru (kendaraan listrik) → Cek ganjil-genap
```

| Tahap | Cara kerja |
|---|---|
| **Deteksi plat** | YOLO11n di-fine-tune pada sekitar 900 foto plat Indonesia. |
| **Baca teks** | EasyOCR tanpa fine-tune, dijalankan sebagai **ensemble**: OCR diulang pada beberapa versi crop (penuh/dipotong tipis, grayscale/CLAHE, diputar atau dikembalikan ke rasio plat bila perlu), lalu hasilnya dipilih lewat voting berbobot confidence. Hanya kotak teks yang sejajar dengan baris nomor yang diambil, supaya baris masa berlaku (`MM.YY`) tidak ikut tersisip. |
| **Koreksi format** | Plat Indonesia selalu berformat *huruf (1–2) · angka (1–4) · huruf (0–3)*. Karakter yang sering tertukar (`0/O`, `8/B`, `5/S`, `1/I`) dikoreksi berdasarkan posisinya, dan bingkai plat yang terbaca sebagai `I` dibuang. |
| **Validasi** | Hasil baca ditolak, bukan dipaksakan jadi plat, kalau kode depannya tidak ada di Indonesia, nomornya diawali 0, butuh terlalu banyak koreksi (mis. `IJ787HH` → `T 87 HH`), atau keyakinan OCR sangat rendah. Di aplikasi, hasil seperti ini masuk daftar "diabaikan" beserta alasannya. |
| **Wilayah** | Kode depan dan huruf pertama seri belakang dicocokkan ke tabel 55 kode depan × 463 kota/kabupaten. Contohnya `B 1234 TJK` → Jakarta Timur, `AD 5021 CA` → Kabupaten Klaten. |
| **Warna plat** | Warna latar plat dikelompokkan dengan k-means di ruang HSV: putih (pribadi), hitam (format lama), kuning (umum), merah (dinas). |
| **Kategori EV / ICE** | Proporsi piksel biru di area lis: **bawah** plat (format EV 2020, Keputusan Korlantas No. 5/2020) atau **tegak di sisi kanan** (plat EV putih format baru) → **EV**; tanpa lis biru → **ICE** (mesin BBM). Hybrid memakai plat biasa, jadi masuk ICE. |
| **Ganjil-genap** | Angka terakhir nomor polisi dicocokkan dengan tanggal. Plat kuning dan kendaraan listrik dikecualikan. |

### Wilayah tidak selalu ditebak
Kolom **tingkat** menunjukkan seberapa yakin sistem:
- **kota/kab**: huruf seri ada di tabel.
- **kemungkinan**: huruf seri tidak ada di tabel, tapi mirip huruf yang ada, sehingga kemungkinan OCR salah baca (mis. `H` ↔ `W`).
- **kode depan**: hanya kode depan yang bisa dipastikan. Ini termasuk plat B bernomor 1–3 digit (mis. `B 123 VIN`), yang sering merupakan nomor pilihan dengan huruf seri yang dipilih sendiri oleh pemiliknya. Aturan ini heuristik, bukan aturan resmi.

## Hasil

Diukur di test set yang tidak dipakai untuk training maupun kalibrasi.

| Bagian | Hasil | Jumlah sampel |
|---|---|---|
| Deteksi plat | mAP@50 **0,933** · mAP@50-95 0,774 · precision 0,915 · recall 0,875 | 70 gambar, 128 plat |
| Warna dasar plat | akurasi **98%** | 47 plat |
| Lis biru (kendaraan listrik) | recall **100%** · precision 84% | 21 plat listrik |
| Baca plat end-to-end (OCR ensemble) | **41%** plat terbaca persis · CER 0,249 · wilayah benar 67% | 27 gambar |

### OCR: tiap perbaikan diukur terpisah
Diukur pada crop ground truth (deteksi dianggap sempurna). Metode dipilih berdasarkan data **val**; test hanya untuk laporan akhir.

| Metode OCR | Val: plate acc. | Val: CER | Test: plate acc. | Test: CER |
|---|---|---|---|---|
| EasyOCR mentah | 33% | 0,286 | 19% | 0,329 |
| + koreksi format plat | 38% | 0,247 | 26% | 0,322 |
| **+ OCR ensemble (voting)** | **58%** | **0,119** | **41%** | **0,229** |

Ensemble menaikkan akurasi baca di val dari 38% ke 58%, dan pola kenaikannya sama di test. Sampelnya kecil (24 dan 27 gambar), jadi angka ini masih kasar.

**Uji foto dunia nyata.** Foto dari dalam mobil di jalan tol, yang tidak ada di dataset, terbaca sempurna: `B 1677 SYD` → Jakarta Selatan, putih, bukan listrik, melanggar ganjil-genap pada tanggal genap. _(Tambahkan hasil 10–20 foto lagi di sini.)_

### Kenapa OCR masih lemah
Deteksi, warna, dan lis biru hasilnya baik. Yang paling lemah adalah pembacaan teks. Analisis kegagalan di notebook menunjukkan penyebabnya:
1. **Baris masa berlaku ikut tersisip** di tengah nomor (`E3193`**`0817`**`PS`). Sudah diperbaiki dengan memilih kotak teks berdasarkan posisi vertikal, dan akurasi dataset Samuel naik dari 11% ke 50%.
2. **Gambar di dataset tes di-*stretch* ke 640×640 dan sebagian diputar 90°**, sehingga huruf terdistorsi dan EasyOCR hanya menangkap potongan teks.
3. **Huruf yang bentuknya mirip tertukar** (`M`/`H`, `N`/`H`). Koreksi posisi tidak bisa menolong, karena keduanya sama-sama huruf.

Sebagian dari masalah di atas sudah dikurangi dengan OCR ensemble: crop yang dipotong tipis menghindari baut atau bingkai terbaca sebagai huruf, rotasi dan perbaikan rasio membantu gambar yang terdistorsi, dan voting meredam kesalahan yang hanya muncul di satu versi crop. Sisanya kemungkinan butuh fine-tune OCR.

### Eksperimen yang tidak membantu
Sebelum memutuskan untuk fine-tune OCR, lima perbaikan murah diuji di **set dev**: 68 crop plat, yaitu 24 gambar val + 44 gambar train dari dataset tes yang tidak diaugmentasi. EasyOCR tidak dilatih dengan data ini, jadi set dev aman dipakai untuk memilih metode. Test set tidak disentuh.

| Perbaikan | Hasil di set dev | Dipakai? |
|---|---|---|
| Ensemble sekarang (pembanding) | 43/68 (val 14/24) | ✅ |
| Decoder beam search (bukan greedy) | identik, 43/68 | ❌ |
| Varian tambahan: plat gelap dibalik warnanya + binarisasi Otsu | 42/68 | ❌ |
| Voting per posisi karakter (bukan per string) | identik, 43/68 | ❌ |
| Tie-break dengan tabel wilayah | identik, 43/68 | ❌ |
| Deteksi resolusi lebih tinggi (YOLO `imgsz` 960 / 1280) | recall val turun 98,6% → 97,2% / 66,0% | ❌ |

Kesalahan yang tersisa kebanyakan adalah salah baca karakter oleh EasyOCR sendiri (`1`↔`7`, `4`↔`2`, `9`↔`6`, `M`→`H`), yang muncul di semua varian crop. Voting atau preprocessing tidak bisa memperbaikinya, jadi langkah berikutnya memang model OCR khusus plat.

Satu temuan sampingan: crop train dari dataset Samuel **tidak bisa dipakai untuk mengukur OCR**, karena augmentasinya mencakup flip vertikal (teks terbalik dan tercermin) dan blur berat yang tidak terjadi di foto nyata.

## Analisis: asal registrasi plat B
Dari label 190 plat B unik di dataset, huruf pertama seri belakang dipetakan ke wilayah:

![Asal registrasi plat B](assets/asal_plat_b.png)

Sekitar 30 plat memakai huruf seri yang **tidak tercantum** di tabel wilayah (R, Q, A, J, I, Y, D, …). Kemungkinan ini nomor pilihan, seri lama, atau tabelnya belum lengkap.

## Temuan selama pengerjaan
- **Label poligon.** Dataset `indonesian_plate_detection` memberi label berupa poligon 4–6 titik, bukan bounding box. Awalnya terbaca keliru sebagai kotak, sehingga crop meleset ke badan mobil. Setelah diperbaiki, akurasi warna naik dari 51% ke 96% (data train).
- **Kebocoran augmentasi.** Dataset Samuel berisi 3 salinan augmentasi per foto. Split dibuat per foto asli, supaya salinan dari foto yang sama tidak masuk ke train dan test sekaligus.
- **Label palsu.** Nama file seperti `IMG-20180108-WA0108` sempat terbaca sebagai plat `WA 0108`, lalu dibuang dari evaluasi.

## Keterbatasan
- **Tabel wilayah berasal dari sumber sekunder**, yaitu artikel Auto2000 (2025), bukan dokumen resmi Korlantas. Kode `L` (Surabaya) tidak ada di artikel dan ditambahkan manual. Seri `BM X` tercatat untuk dua kabupaten.
- **Aturan ganjil-genap disederhanakan.** Aturan sebenarnya hanya berlaku di ruas jalan dan jam tertentu, dan daftar pengecualiannya bisa berubah.
- **Plat merah, hijau, dan biru hampir tidak ada di dataset**, jadi ketiganya tidak dievaluasi.
- **Dataset didominasi foto close-up**, dan dataset Samuel didominasi plat E (Cirebon dan sekitarnya).

## Menjalankan
**Notebook (Colab):** buka `plat_nomor_id.ipynb`, pilih *Runtime → T4 GPU*, lalu taruh kedua zip dataset dan `data/region_codes.csv` di `MyDrive/plat-nomor-id/`, kemudian *Run all*. Training memakan sekitar 20 menit. Setelah itu `best.pt` tersimpan di Drive dan dipakai ulang di run berikutnya.

**Aplikasi Streamlit:** salin `best.pt` ke folder `webapp/`, lalu dari root repo jalankan:
```
pip install -r webapp/requirements.txt
streamlit run webapp/streamlit_app.py
```
**Deploy ke Streamlit Community Cloud:** push repo ini ke GitHub (termasuk `webapp/best.pt`, 5,5 MB), buka share.streamlit.io → *Create app*, pilih repo, isi *Main file path* `webapp/streamlit_app.py`, lalu di *Advanced settings* pilih Python 3.12. `webapp/requirements.txt` memasang PyTorch versi CPU (lebih ringan), dan `webapp/packages.txt` memasang library sistem yang dibutuhkan OpenCV. Saat pertama kali jalan, EasyOCR mengunduh modelnya (±100 MB), jadi pemakaian pertama butuh sekitar 1–2 menit.

**Gradio / Hugging Face Spaces (alternatif):** isi folder `space/` + `best.pt`, lalu jalankan `python app.py`.

Logika di `webapp/core.py` dan `space/core.py` dirakit otomatis dari notebook, jadi sama dengan yang dievaluasi.

**Tabel wilayah:** `data/region_codes.csv` dibuat oleh `data/build_region_codes.py` dari artikel Auto2000 yang disimpan sebagai PDF. PDF-nya tidak disertakan di repo.

## Struktur
```
plat_nomor_id.ipynb        notebook utama: data, training, pipeline, evaluasi, demo
data/
  build_region_codes.py    PDF artikel → region_codes.csv
  region_codes.csv         kode depan + huruf seri → kota/kabupaten
  prepare_indo_alpr.py     (opsional) siapkan dataset INDO-ALPR untuk fine-tune OCR
webapp/                    aplikasi Streamlit (streamlit_app.py + core.py + best.pt)
space/                     alternatif: demo Gradio untuk Hugging Face Spaces
.streamlit/config.toml     tema aplikasi Streamlit
```

## Pengembangan berikutnya
- Fine-tune OCR dengan dataset [INDO-ALPR](https://data.mendeley.com/datasets/j3256db3fz/1) (6.174 crop plat, CC BY 4.0).
- Tracking dan voting antar-frame untuk video.

## Sumber & atribusi
- Dataset (CC BY 4.0): [Indonesian License Plates](https://universe.roboflow.com/samuel-nathaniel-h-f0y9g/indonesian-license-plates) (Samuel Nathaniel H) dan [indonesian_plate_detection](https://universe.roboflow.com/tes-60jyf/indonesian_plate_detection), Roboflow Universe.
- Tabel wilayah: Auto2000, "Kode Plat Nomor Belakang Kendaraan dan Daerahnya Seluruh Indonesia", 23 Feb 2025.
- Lis biru kendaraan listrik: Keputusan Korlantas Polri No. 5 Tahun 2020.
