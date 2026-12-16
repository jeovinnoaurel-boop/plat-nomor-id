"""Logika pembaca plat nomor Indonesia.

File ini DIRAKIT OTOMATIS dari notebook plat_nomor_id.ipynb, jadi logikanya sama dengan yang
dievaluasi di sana. Ubah notebook-nya, bukan file ini.

Butuh file di folder yang sama: best.pt (bobot YOLO hasil training) dan region_codes.csv.
Model dimuat saat modul ini di-import.
"""
from collections import defaultdict
from datetime import date
from pathlib import Path
import re

import cv2
import easyocr
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

HERE = Path(__file__).parent
EV_THRESHOLD = 0.15   # ambang lis biru hasil kalibrasi di notebook (bagian 3c)

region_df = pd.read_csv(HERE / "region_codes.csv")
REGION = defaultdict(list)
for r in region_df.itertuples():
    REGION[(r.prefix, r.series_letter)].append(r.region)
AREA = region_df.groupby("prefix").area.first().to_dict()



MIN_OCR_CONF = 0.3


PREFIX_EXTRA = {"L": "Kota Surabaya", "RI": "Kendaraan pejabat negara"}


PREFIX_NAME = {"B": "DKI Jakarta & sekitarnya"}


SIMILAR = {"H": "WNM", "W": "HMNV", "N": "HMW", "M": "NHW", "U": "VOD", "V": "UY", "O": "DQUC",
           "D": "OQ", "Q": "OD", "E": "FB", "F": "EP", "P": "FR", "R": "PB", "B": "RE", "K": "X",
           "X": "KY", "C": "GO", "G": "C", "I": "JLT", "J": "I", "L": "I", "T": "IY", "Y": "VT"}


KNOWN_PREFIX = set(AREA) | set(PREFIX_EXTRA)


def prefix_name(prefix):
    return PREFIX_EXTRA.get(prefix) or PREFIX_NAME.get(prefix) or AREA.get(prefix, "Tidak diketahui")


def lookup_region(prefix, suffix, number=None):
    """Kembalikan (teks wilayah, tingkat): 'kota/kab', 'kemungkinan', 'kode depan', atau 'tidak diketahui'."""
    if prefix not in KNOWN_PREFIX:
        return "Tidak diketahui", "tidak diketahui"
    if prefix == "B" and number and len(number) <= 3 and suffix:
        return f"{prefix_name(prefix)} (kemungkinan nomor pilihan, seri belum tentu menunjukkan kota)", "kode depan"
    if suffix and (prefix, suffix[0]) in REGION:
        return " / ".join(REGION[(prefix, suffix[0])]), "kota/kab"
    if suffix:
        alts = [(a, REGION[(prefix, a)]) for a in SIMILAR.get(suffix[0], "") if (prefix, a) in REGION]
        if alts:
            regions = " / ".join(dict.fromkeys(r for _, rs in alts for r in rs))
            mirip = "/".join(a for a, _ in alts)
            return f"Kemungkinan {regions} (seri {suffix[0]} tidak terdaftar, mirip {mirip})", "kemungkinan"
    if prefix in PREFIX_EXTRA:
        return PREFIX_EXTRA[prefix], "kode depan"
    note = f"seri {suffix[0]} tidak terdaftar" if suffix else "tanpa huruf seri"
    return f"{prefix_name(prefix)} ({note})", "kode depan"


TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}


TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "J": "1", "Z": "2",
            "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}


def _convert(seg, kind):
    out, cost = "", 0
    for ch in seg:
        ok = ch.isalpha() if kind == "L" else ch.isdigit()
        if ok:
            out += ch
        else:
            table = TO_LETTER if kind == "L" else TO_DIGIT
            if ch not in table:
                return None, 0
            out += table[ch]
            cost += 1
    return out, cost


def parse_plate(raw):
    """'B1Z34TJK' -> {'prefix': 'B', 'number': '1234', 'suffix': 'TJK', 'text': 'B 1234 TJK', 'fixes': 1}"""
    full = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    # Versi tanpa blok masa berlaku MMYY yang tersisip (mis. "E31930817PS" -> "E3193PS")
    variants = [(full, 0)] + [(full[:i] + full[i + 4:], 1) for i in range(1, len(full) - 3)
                              if re.fullmatch(r"(0[1-9]|1[0-2])\d\d", full[i:i + 4])]
    best = None
    # Karakter di ujung boleh dibuang dengan penalti: bingkai plat yang terbaca "I"/"1" di kiri/kanan,
    # atau angka masa berlaku yang ikut terbaca di kanan.
    for (base, pen), left, cut in [(v, l, c) for v in variants for l in range(0, 3) for c in range(0, 5)]:
        s = base[left:len(base) - cut]
        for p in (1, 2):
            for d in range(1, 5):
                rest = len(s) - p - d
                if not 0 <= rest <= 3:
                    continue
                parts = []
                cost = pen + left + cut
                for seg, kind in ((s[:p], "L"), (s[p:p + d], "D"), (s[p + d:], "L")):
                    conv, c = _convert(seg, kind)
                    if conv is None:
                        break
                    parts.append(conv)
                    cost += c
                else:
                    if parts[1].startswith("0"):
                        cost += 1   # nomor polisi tidak diawali 0
                    score = (parts[0] not in KNOWN_PREFIX, cost, -d)
                    if best is None or score < best[0]:
                        best = (score, parts, cost)
    if best is None:
        return None
    _, (pre, num, suf), cost = best
    return {"prefix": pre, "number": num, "suffix": suf,
            "text": " ".join(x for x in (pre, num, suf) if x), "fixes": cost}


def plate_issue(p, ocr_conf=1.0):
    """None kalau hasil baca masuk akal sebagai plat Indonesia, selain itu alasan penolakannya."""
    if not p:
        return "teks tidak berformat plat"
    if p["prefix"] not in KNOWN_PREFIX:
        return f"kode depan {p['prefix']} tidak ada di Indonesia"
    if p["number"].startswith("0"):
        return "nomor plat tidak pernah diawali 0"
    if p["fixes"] >= 3 or (p["fixes"] >= 2 and len(p["number"]) <= 2):
        return "teks harus dikoreksi terlalu banyak supaya mirip plat"
    if ocr_conf < MIN_OCR_CONF:
        return "keyakinan OCR terlalu rendah"
    return None


def plate_color(crop_bgr):
    h, w = crop_bgr.shape[:2]
    core = crop_bgr[int(0.1 * h):int(0.72 * h), int(0.05 * w):int(0.95 * w)]
    if core.size < 30:
        return "tidak pasti"
    px = cv2.cvtColor(core, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    _, lbl, centers = cv2.kmeans(px, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                 3, cv2.KMEANS_PP_CENTERS)
    H, S, V = centers[np.bincount(lbl.ravel()).argmax()]
    if V < 70:
        return "hitam"
    if S < 60:
        return "putih" if V >= 120 else "hitam"
    if H < 10 or H >= 165:
        return "merah"
    if 15 <= H < 35:
        return "kuning"
    if 35 <= H < 85:
        return "hijau"
    if 90 <= H < 130:
        return "biru"
    return "tidak pasti"


def _blue_ratio(area_bgr):
    if area_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(area_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float(((H >= 95) & (H <= 130) & (S > 70) & (V > 50)).mean())


def blue_strip_ratio(crop_bgr):
    """Proporsi piksel biru di area lis. Dua posisi diperiksa, diambil yang terbesar:
    bawah (plat EV format 2020) dan sisi kanan (plat EV putih format baru)."""
    h, w = crop_bgr.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    bottom = crop_bgr[int(0.75 * h):]
    right = crop_bgr[int(0.15 * h):int(0.85 * h), int(0.82 * w):int(0.97 * w)]  # tepi luar crop tidak ikut
    return max(_blue_ratio(bottom), _blue_ratio(right))


def crop_box(img, x, y, w, h, pad=0.05, normalized=True):
    H, W = img.shape[:2]
    if normalized:
        x, y, w, h = x * W, y * H, w * W, h * H
    x1, y1 = int(max(0, x - w / 2 - pad * w)), int(max(0, y - h / 2 - pad * h))
    x2, y2 = int(min(W, x + w / 2 + pad * w)), int(min(H, y + h / 2 + pad * h))
    return img[y1:y2, x1:x2]


def cek_ganjil_genap(number, color, is_ev, tanggal=None):
    tanggal = tanggal or date.today()
    if color == "kuning":
        return "Bebas (angkutan umum)"
    if is_ev:
        return "Bebas (kendaraan listrik)"
    if not number:
        return "Tidak bisa dicek"
    if tanggal.weekday() >= 5:
        return "Tidak berlaku (akhir pekan)"
    cocok = int(number[-1]) % 2 == tanggal.day % 2
    return ("Boleh lewat" if cocok else "MELANGGAR") + f" (tgl {tanggal.day} {'genap' if tanggal.day % 2 == 0 else 'ganjil'})"


det = YOLO(str(HERE / "best.pt"))
reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)


ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def ocr_gray(gray):
    """Satu kali OCR pada gambar grayscale; hanya baris nomor yang diambil."""
    if gray.size == 0:
        return "", 0.0
    scale = max(1.0, 320 / max(gray.shape[1], 1))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res = reader.readtext(gray, allowlist=ALLOW, detail=1, paragraph=False)
    if not res:
        return "", 0.0
    height = lambda box: max(p[1] for p in box) - min(p[1] for p in box)
    y_mid = lambda box: (max(p[1] for p in box) + min(p[1] for p in box)) / 2
    # Baris nomor = baris kotak teks tertinggi. Kotak lain hanya ikut kalau sejajar secara vertikal,
    # supaya baris masa berlaku di bawahnya tidak tersisip di tengah nomor.
    tallest = max(res, key=lambda r: height(r[0]))
    H, Y = height(tallest[0]), y_mid(tallest[0])
    main = [r for r in res if abs(y_mid(r[0]) - Y) < 0.5 * H and height(r[0]) >= 0.4 * H]
    main.sort(key=lambda r: min(p[0] for p in r[0]))
    return "".join(t for _, t, _ in main), float(np.mean([c for _, _, c in main]))


def ocr_plate(crop_bgr):
    """Metode dasar: satu kali OCR pada crop grayscale."""
    return ocr_gray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)) if crop_bgr.size else ("", 0.0)


CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 8))


def crop_variants(crop_bgr):
    h, w = crop_bgr.shape[:2]
    if h == 0 or w == 0:
        return []
    bases = [crop_bgr]
    if h > 1.2 * w:                       # plat terputar
        bases += [cv2.rotate(crop_bgr, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(crop_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)]
    elif w < 1.8 * h:                     # plat ter-stretch
        bases.append(cv2.resize(crop_bgr, (int(3 * h), h), interpolation=cv2.INTER_CUBIC))
    out = []
    for b in bases:
        bh, bw = b.shape[:2]
        for img in (b, b[int(0.06 * bh):int(0.94 * bh), int(0.04 * bw):int(0.96 * bw)]):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            out += [g, CLAHE.apply(g)]
    return out


def read_plate(crop_bgr):
    """OCR ensemble. Kembalikan (raw, conf, hasil parse_plate atau None)."""
    votes, best = defaultdict(float), {}
    fallback = ("", 0.0)
    for g in crop_variants(crop_bgr):
        raw, conf = ocr_gray(g)
        if conf > fallback[1]:
            fallback = (raw, conf)
        p = parse_plate(raw)
        if plate_issue(p):        # kode depan tidak dikenal / nomor diawali 0: bukan kandidat
            continue
        votes[p["text"]] += conf / (1 + p["fixes"])
        if p["text"] not in best or conf > best[p["text"]][1]:
            best[p["text"]] = (raw, conf, p)
    if not votes:
        return fallback[0], fallback[1], parse_plate(fallback[0])
    return best[max(votes, key=votes.get)]


def draw_label(vis, xyxy, text, color=(0, 220, 0)):
    """Kotak plat + teks di atas latar gelap, ukurannya menyesuaikan lebar foto. EV biru, ICE oranye."""
    x1, y1, x2, y2 = map(int, xyxy)
    scale = max(0.5, vis.shape[1] / 1000)
    thick = max(1, round(scale * 2))
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick + 1)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    ty = y1 - 6 if y1 - th - base - 6 > 0 else y2 + th + 6
    cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 8, ty + base), (20, 20, 20), -1)
    cv2.putText(vis, text, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


ENSEMBLE = True


def analyze(img_bgr, conf=0.25, tanggal=None):
    res = det(img_bgr, conf=conf, verbose=False)[0]
    out, vis = [], img_bgr.copy()
    for xyxy, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = xyxy
        crop = crop_box(img_bgr, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, normalized=False)
        if ENSEMBLE:
            raw, ocr_conf, p = read_plate(crop)
        else:
            raw, ocr_conf = ocr_plate(crop)
            p = parse_plate(raw)
        color = plate_color(crop)
        ev = blue_strip_ratio(crop) >= EV_THRESHOLD
        issue = plate_issue(p, ocr_conf)
        box = [int(x1), int(y1), int(x2), int(y2)]
        if issue:   # bukan plat atau tidak terbaca: jangan tampilkan seolah-olah plat
            out.append({"valid": False, "alasan": issue, "plat": "Tidak terbaca", "ocr_mentah": raw,
                        "koreksi": None, "kategori": "-", "wilayah": "-", "tingkat": "-", "warna": color,
                        "listrik": False, "ganjil_genap": "-", "conf_deteksi": round(float(c), 2),
                        "conf_ocr": round(ocr_conf, 2), "box": box})
            draw_label(vis, (x1, y1, x2, y2), "?", color=(150, 150, 150))
            continue
        region, level = lookup_region(p["prefix"], p["suffix"], p["number"])
        out.append({
            "valid": True, "alasan": "", "plat": p["text"], "ocr_mentah": raw, "koreksi": p["fixes"],
            "kategori": "EV" if ev else "ICE",
            "wilayah": region, "tingkat": level, "warna": color, "listrik": ev,
            "ganjil_genap": cek_ganjil_genap(p["number"], color, ev, tanggal),
            "conf_deteksi": round(float(c), 2), "conf_ocr": round(ocr_conf, 2), "box": box,
        })
        draw_label(vis, (x1, y1, x2, y2), f'{p["text"]} | {out[-1]["kategori"]}',
                   color=(235, 140, 30) if ev else (0, 170, 255))
    return vis, out


def demo_fn(image_rgb, tanggal_str):
    if image_rgb is None:
        return None, pd.DataFrame()
    try:
        tgl = date.fromisoformat(tanggal_str.strip())
    except ValueError:
        tgl = date.today()
    vis, res = analyze(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), tanggal=tgl)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), pd.DataFrame(res).drop(columns="box", errors="ignore")
