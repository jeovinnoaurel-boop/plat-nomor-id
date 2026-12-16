---
title: Pembaca Plat Nomor Indonesia
emoji: 🚗
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-4.0
---

# Pembaca Plat Nomor Indonesia

Unggah foto kendaraan. Aplikasi ini mendeteksi plat (YOLO11n), membaca nomornya (EasyOCR), lalu menebak asal wilayah sampai kota/kabupaten, warna plat, ada tidaknya lis biru kendaraan listrik, dan status ganjil-genap.

Hasilnya bukan informasi resmi. Tabel wilayah berasal dari sumber sekunder (artikel Auto2000, 2025), dan aturan ganjil-genap di sini disederhanakan.

Kode, evaluasi, dan keterbatasannya ada di repositori projek.

**Dataset (CC BY 4.0):** [Indonesian License Plates](https://universe.roboflow.com/samuel-nathaniel-h-f0y9g/indonesian-license-plates) dan [indonesian_plate_detection](https://universe.roboflow.com/tes-60jyf/indonesian_plate_detection) dari Roboflow Universe.
