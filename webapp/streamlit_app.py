"""Pembaca Plat Nomor Indonesia: aplikasi Streamlit (ramah HP).

Logika deteksi dan pembacaan ada di core.py (dirakit dari notebook).
Jalankan dari root repo:  streamlit run webapp/streamlit_app.py
"""
from datetime import date
from html import escape

import cv2
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pembaca Plat Nomor", page_icon="🚗", layout="wide",
                   initial_sidebar_state="collapsed")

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
CAM, UPLOAD = ":material/photo_camera: Kamera", ":material/image: Galeri / file"
LEVEL_TEXT = {"kota/kab": "pasti (tabel)", "kemungkinan": "perkiraan", "kode depan": "hanya kode depan"}

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1100px;}
h1 {font-size: clamp(1.6rem, 5vw, 2.3rem) !important; margin-bottom: 0 !important;}
.sub {color:#6b7280; font-size:.95rem; margin:.2rem 0 1rem;}
.plate {display:inline-block; font-family:'DIN Alternate','Arial Narrow',Arial,sans-serif; font-weight:700;
        font-size:clamp(1.4rem, 6vw, 1.9rem); letter-spacing:.1em; padding:.2rem .9rem .1rem; border-radius:6px;
        border:3px solid #9a9a9a; line-height:1.25; white-space:nowrap; box-shadow:0 1px 3px rgba(0,0,0,.15);}
.plate .strip-b {display:block; height:7px; margin:.2rem -.9rem -.1rem; border-radius:0 0 3px 3px; background:#1f6fe0;}
.region {font-size:1.05rem; font-weight:600; margin:.6rem 0 .1rem;}
.region small {display:block; font-weight:400; color:#6b7280; font-size:.8rem;}
.row {display:flex; justify-content:space-between; gap:1rem; padding:.4rem 0; border-bottom:1px solid #eef0f2;
      font-size:.9rem;}
.row span:first-child {color:#6b7280;}
.row span:last-child {text-align:right; font-weight:500;}
.summary {display:flex; flex-wrap:wrap; gap:.5rem; margin:.5rem 0 1rem;}
.chip {border-radius:999px; padding:.3rem .8rem; font-size:.9rem; font-weight:600; background:#f1f3f5;}
.chip.ev {background:#e3eefc; color:#1550b5;} .chip.ice {background:#fdf0e1; color:#a35200;}
.chip.bad {background:#fde8e8; color:#b42318;}
.tip {background:#f4f6f8; border-radius:10px; padding:.75rem 1rem; font-size:.88rem; color:#374151;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Menyiapkan model (sekali saja, ±1 menit)...")
def load_core():
    import core
    return core


@st.cache_data(show_spinner=False, max_entries=20)
def run(image_bytes: bytes, conf: float, tanggal: date, ensemble: bool):
    core = load_core()
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, [], []
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    core.ENSEMBLE = ensemble
    vis, plates = core.analyze(img, conf=conf, tanggal=tanggal)
    crops = [cv2.cvtColor(img[max(0, y1):y2, max(0, x1):x2], cv2.COLOR_BGR2RGB)
             for x1, y1, x2, y2 in (p["box"] for p in plates)]
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), crops, plates


def plate_html(text, warna, ev):
    bg, fg = PLATE_STYLE.get(warna, PLATE_STYLE["putih"])
    strip = '<span class="strip-b"></span>' if ev else ""
    return f'<div class="plate" style="background:{bg};color:{fg}">{escape(text)}{strip}</div>'


def rows_html(items):
    return "".join(f'<div class="row"><span>{escape(k)}</span><span>{escape(str(v))}</span></div>' for k, v in items)


def plate_card(p, crop):
    with st.container(border=True):
        top_l, top_r = st.columns([3, 1], vertical_alignment="center")
        top_l.markdown(plate_html(p["plat"], p["warna"], p["listrik"]), unsafe_allow_html=True)
        with top_r:
            if p["kategori"] == "EV":
                st.badge("EV", icon=":material/electric_car:", color="blue")
            else:
                st.badge("ICE", icon=":material/local_gas_station:", color="orange")

        st.markdown(f'<div class="region">{escape(p["wilayah"])}'
                    f'<small>Asal wilayah · {LEVEL_TEXT.get(p["tingkat"], p["tingkat"])}</small></div>',
                    unsafe_allow_html=True)
        gg = p["ganjil_genap"]
        if gg.startswith("MELANGGAR"):
            st.badge(gg, icon=":material/block:", color="red")
        elif gg.startswith(("Bebas", "Boleh")):
            st.badge(gg, icon=":material/check_circle:", color="green")
        else:
            st.badge(gg, icon=":material/info:", color="gray")
        if p["conf_ocr"] < LOW_OCR_CONF:
            st.caption(":orange[:material/warning: Keyakinan baca rendah. Cocokkan dengan foto crop di bawah.]")

        with st.expander("Detail"):
            if crop.size:
                st.image(crop, width="stretch")
            st.markdown(rows_html([
                ("Warna plat", p["warna"]),
                ("Teks mentah OCR", p["ocr_mentah"] or "-"),
                ("Keyakinan deteksi", f'{p["conf_deteksi"]:.0%}'),
                ("Keyakinan baca", f'{p["conf_ocr"]:.0%}'),
            ]), unsafe_allow_html=True)


# ---------------------------------------------------------------- header
st.title("Pembaca Plat Nomor")
st.markdown('<p class="sub">Foto kendaraan → nomor plat, asal wilayah, EV atau ICE, dan status ganjil-genap.</p>',
            unsafe_allow_html=True)

# ---------------------------------------------------------------- input
with st.expander(":material/tune: Pengaturan", expanded=False):
    c1, c2 = st.columns(2)
    tanggal = c1.date_input("Tanggal cek ganjil-genap", value=date.today(), format="DD/MM/YYYY")
    mode = c2.segmented_control("Mode baca", ["Akurat", "Cepat"], default="Akurat", required=True,
                                help="Akurat: plat dibaca beberapa kali lalu di-voting (lebih tepat, ±4× lebih lambat).")
    conf = st.slider("Kepekaan deteksi", 0.10, 0.90, 0.25, 0.05,
                     help="Turunkan kalau plat tidak terdeteksi, naikkan kalau ada kotak yang bukan plat.")

sumber = st.segmented_control("Sumber foto", [CAM, UPLOAD], default=UPLOAD, required=True,
                              label_visibility="collapsed", width="stretch")
if sumber == CAM:
    source = st.camera_input("Arahkan kamera ke plat", resolution="1080p", label_visibility="collapsed")
    st.caption(":material/cameraswitch: Di HP, ketuk ikon putar di pojok untuk beralih ke kamera belakang.")
else:
    source = st.file_uploader("Foto kendaraan", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
    st.caption(":material/smartphone: Di HP, tombol ini juga bisa langsung membuka kamera. Foto dari kamera "
               "bawaan HP paling tajam, jadi hasilnya paling akurat.")

if source is None:
    st.markdown('<div class="tip"><b>Tips foto yang bagus</b><br>'
                '• Plat terlihat utuh dan cukup besar (minimal ±1/5 lebar foto)<br>'
                '• Ambil dari depan atau belakang, jangan terlalu miring<br>'
                '• Hindari silau lampu atau pantulan matahari di plat</div>', unsafe_allow_html=True)
    st.stop()

with st.spinner("Membaca plat..."):
    vis, crops, results = run(source.getvalue(), conf, tanggal, mode == "Akurat")

if vis is None:
    st.error("File ini tidak bisa dibaca sebagai gambar.", icon=":material/broken_image:")
    st.stop()

plates = [(p, c) for p, c in zip(results, crops) if p["valid"]]
rejected = [(p, c) for p, c in zip(results, crops) if not p["valid"]]

# ---------------------------------------------------------------- hasil
n_ev = sum(p["kategori"] == "EV" for p, _ in plates)
n_bad = sum(p["ganjil_genap"].startswith("MELANGGAR") for p, _ in plates)
chips = [f'<span class="chip">{len(plates)} plat terbaca</span>',
         f'<span class="chip ev">{n_ev} EV</span>', f'<span class="chip ice">{len(plates) - n_ev} ICE</span>']
if n_bad:
    chips.append(f'<span class="chip bad">{n_bad} melanggar ganjil-genap ({tanggal:%d/%m})</span>')
st.markdown(f'<div class="summary">{"".join(chips)}</div>', unsafe_allow_html=True)

left, right = st.columns([3, 2], gap="large")
with right:
    if not plates:
        st.warning("Belum ada plat yang bisa dibaca dengan yakin. Coba foto lebih dekat, kurangi silau, "
                   "atau turunkan kepekaan deteksi di Pengaturan.", icon=":material/search_off:")
    for p, crop in plates:
        plate_card(p, crop)
    if rejected:
        with st.expander(f":material/visibility_off: {len(rejected)} deteksi diabaikan (bukan plat / tidak terbaca)"):
            for p, crop in rejected:
                if crop.size:
                    st.image(crop, width=220)
                st.caption(f'Terbaca "{p["ocr_mentah"] or "-"}": {p["alasan"]}.')
with left:
    st.image(vis, width="stretch", caption="Biru = EV · oranye = ICE · abu-abu = diabaikan")

if plates:
    with st.expander(":material/table: Tabel & unduh CSV"):
        df = pd.DataFrame([p for p, _ in plates]).drop(columns=["box", "valid", "alasan"])
        st.dataframe(df, hide_index=True)
        st.download_button("Unduh CSV", df.to_csv(index=False).encode(), "hasil_plat.csv", "text/csv",
                           icon=":material/download:")

st.divider()
st.caption("Wilayah ditebak dari tabel kode seri (artikel Auto2000, 2025), bukan data resmi Korlantas. "
           "Aturan ganjil-genap disederhanakan (tidak memperhitungkan ruas jalan dan jam berlaku). "
           "EV dideteksi dari lis biru pada plat; hybrid memakai plat biasa sehingga masuk ICE. "
           "Foto hanya diproses di memori dan tidak disimpan.")
