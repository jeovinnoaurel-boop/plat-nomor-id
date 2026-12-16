"""Pembaca Plat Nomor Indonesia: aplikasi Streamlit.

Logika deteksi dan pembacaan ada di core.py (dirakit dari notebook).
Jalankan dari root repo:  streamlit run webapp/streamlit_app.py
"""
from datetime import date
from html import escape

import cv2
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pembaca Plat Nomor Indonesia", page_icon="🚗", layout="wide")

MAX_SIDE = 1920          # foto HP dikecilkan dulu supaya cepat
LOW_OCR_CONF = 0.6       # di bawah ini hasil baca diberi peringatan
PLATE_STYLE = {          # warna dasar plat -> (latar, teks)
    "putih": ("#f7f7f5", "#111111"),
    "hitam": ("#141414", "#f2f2f2"),
    "kuning": ("#f2c230", "#111111"),
    "merah": ("#c62828", "#ffffff"),
    "hijau": ("#2e7d32", "#ffffff"),
    "biru": ("#1e4fa3", "#ffffff"),
}

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.plate {display:inline-block; font-family:'DIN Alternate','Arial Narrow',Arial,sans-serif; font-weight:700;
        font-size:1.9rem; letter-spacing:.12em; padding:.25rem 1rem .15rem; border-radius:6px;
        border:3px solid #9a9a9a; line-height:1.2; white-space:nowrap;}
.plate .strip {display:block; height:7px; margin:.2rem -1rem -.15rem; border-radius:0 0 3px 3px;}
.muted {color:#6b7280; font-size:.85rem; margin:0;}
.row {display:flex; justify-content:space-between; gap:1rem; padding:.35rem 0; border-bottom:1px solid #eef0f2;
      font-size:.92rem;}
.row span:first-child {color:#6b7280;}
.row span:last-child {text-align:right; font-weight:500;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model deteksi dan OCR (sekali saja, ±30 detik)...")
def load_core():
    import core
    return core


@st.cache_data(show_spinner=False, max_entries=20)
def run(image_bytes: bytes, conf: float, tanggal: date, ensemble: bool):
    core = load_core()
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, None, []
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    core.ENSEMBLE = ensemble
    vis, plates = core.analyze(img, conf=conf, tanggal=tanggal)
    crops = [cv2.cvtColor(img[max(0, y1):y2, max(0, x1):x2], cv2.COLOR_BGR2RGB) for x1, y1, x2, y2 in
             (p["box"] for p in plates)]
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), crops, plates


def plate_html(text, warna, ev):
    bg, fg = PLATE_STYLE.get(warna, PLATE_STYLE["putih"])
    strip = '<span class="strip" style="background:#1f6fe0"></span>' if ev else ""
    return f'<div class="plate" style="background:{bg};color:{fg}">{escape(text)}{strip}</div>'


def rows_html(items):
    return "".join(f'<div class="row"><span>{escape(k)}</span><span>{escape(str(v))}</span></div>' for k, v in items)


def ganjil_genap_badge(status):
    if status.startswith("MELANGGAR"):
        return "red", ":material/block:"
    if status.startswith("Bebas") or status.startswith("Boleh"):
        return "green", ":material/check_circle:"
    return "gray", ":material/info:"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Pengaturan")
    tanggal = st.date_input("Tanggal cek ganjil-genap", value=date.today(), format="DD/MM/YYYY")
    mode = st.segmented_control("Mode baca", ["Akurat", "Cepat"], default="Akurat", required=True,
                                help="Akurat: OCR dijalankan pada beberapa versi crop lalu di-voting "
                                     "(plate accuracy 41% vs 26% di test set), tapi ±4× lebih lambat.")
    conf = st.slider("Ambang keyakinan deteksi", 0.10, 0.90, 0.25, 0.05,
                     help="Turunkan kalau ada plat yang tidak terdeteksi, naikkan kalau ada kotak yang salah.")
    st.divider()
    st.markdown("**Kategori**")
    st.markdown(":blue-badge[EV] lis biru terdeteksi (kendaraan listrik)  \n"
                ":orange-badge[ICE] tanpa lis biru (mesin BBM; hybrid termasuk di sini)")
    st.divider()
    st.caption("Wilayah ditebak dari tabel kode seri (artikel Auto2000, 2025), bukan data resmi Korlantas. "
               "Aturan ganjil-genap disederhanakan: tidak memperhitungkan ruas jalan dan jam berlaku. "
               "Foto hanya diproses di memori, tidak disimpan.")

# ---------------------------------------------------------------- header + input
st.title("Pembaca Plat Nomor Indonesia")
st.markdown('<p class="muted">Unggah foto kendaraan. Sistem mendeteksi plat, membaca nomornya, lalu menebak '
            'asal wilayah, kategori EV/ICE, warna plat, dan status ganjil-genap.</p>', unsafe_allow_html=True)
st.write("")

sumber = st.segmented_control("Sumber foto", [":material/upload: Unggah foto", ":material/photo_camera: Kamera"],
                              default=":material/upload: Unggah foto", required=True, label_visibility="collapsed")
if "Kamera" in sumber:   # kamera baru diminta izinnya setelah dipilih
    source = st.camera_input("Ambil foto", label_visibility="collapsed")
else:
    source = st.file_uploader("Foto kendaraan", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")

if source is None:
    st.info("Belum ada foto. Hasil paling baik untuk foto dari belakang atau depan kendaraan, "
            "plat terlihat jelas dan tidak terlalu miring.", icon=":material/info:")
    st.stop()

with st.spinner("Membaca plat..." if mode == "Cepat" else "Membaca plat (mode akurat)..."):
    vis, crops, plates = run(source.getvalue(), conf, tanggal, mode == "Akurat")

if vis is None:
    st.error("File ini tidak bisa dibaca sebagai gambar.")
    st.stop()

# ---------------------------------------------------------------- ringkasan
n_ev = sum(p["kategori"] == "EV" for p in plates)
n_lang = sum(p["ganjil_genap"].startswith("MELANGGAR") for p in plates)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Plat terdeteksi", len(plates), border=True)
m2.metric("EV", n_ev, border=True)
m3.metric("ICE", len(plates) - n_ev, border=True)
m4.metric(f"Melanggar ganjil-genap ({tanggal:%d/%m})", n_lang, border=True)

left, right = st.columns([3, 2], gap="large")
with left:
    st.image(vis, width="stretch", caption="Kotak biru = EV, oranye = ICE")

with right:
    if not plates:
        st.warning("Tidak ada plat yang terdeteksi. Coba turunkan ambang keyakinan di sidebar, "
                   "atau pakai foto yang platnya lebih besar.", icon=":material/search_off:")
    for i, (p, crop) in enumerate(zip(plates, crops), 1):
        with st.container(border=True):
            head_l, head_r = st.columns([3, 1], vertical_alignment="center")
            head_l.markdown(plate_html(p["plat"], p["warna"], p["listrik"]), unsafe_allow_html=True)
            with head_r:
                if p["kategori"] == "EV":
                    st.badge("EV", icon=":material/electric_car:", color="blue")
                else:
                    st.badge("ICE", icon=":material/local_gas_station:", color="orange")
            color, icon = ganjil_genap_badge(p["ganjil_genap"])
            st.badge(p["ganjil_genap"], icon=icon, color=color)
            if p["conf_ocr"] < LOW_OCR_CONF:
                st.caption(":orange[:material/warning: Keyakinan OCR rendah. Cek manual dengan crop plat di bawah; "
                           "plat yang terlalu kecil atau buram sering salah baca.]")
            level = {"kota/kab": "pasti (tabel)", "kemungkinan": "perkiraan", "kode depan": "hanya kode depan"}
            st.markdown(rows_html([
                ("Wilayah", p["wilayah"]),
                ("Ketepatan wilayah", level.get(p["tingkat"], p["tingkat"])),
                ("Warna plat", p["warna"]),
                ("Keyakinan deteksi / OCR", f'{p["conf_deteksi"]:.0%} / {p["conf_ocr"]:.0%}'),
            ]), unsafe_allow_html=True)
            if crop.size:
                with st.expander("Lihat crop plat"):
                    st.image(crop, width="stretch", caption=f'Teks mentah OCR: {p["ocr_mentah"] or "-"}')

if plates:
    st.write("")
    with st.expander("Tabel lengkap"):
        df = pd.DataFrame(plates).drop(columns="box")
        st.dataframe(df, hide_index=True)
        st.download_button("Unduh CSV", df.to_csv(index=False).encode(), "hasil_plat.csv", "text/csv",
                           icon=":material/download:")
