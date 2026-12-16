"""Bangun region_codes.csv dari artikel Auto2000 (disimpan sebagai PDF).

Sumber : "Kode Plat Nomor Belakang Kendaraan dan Daerahnya Seluruh Indonesia",
         Auto2000, terbit 23 Feb 2025,
         https://auto2000.co.id/berita-dan-tips/kode-plat-nomor-belakang
Status : sumber sekunder (artikel dealer), bukan dokumen resmi Korlantas/Samsat.
         PDF-nya jangan ikut di-commit; cukup CSV hasilnya beserta atribusi ini.

Format tabel di PDF: baris nama wilayah, lalu satu atau lebih baris kode,
misalnya "BK - A**/B*/C*" atau "G - A/H/*S". Tanda * tidak dijelaskan di
artikel, jadi yang diambil hanya hurufnya (huruf pertama seri belakang).

Pakai: python build_region_codes.py <file.pdf> [output.csv]
"""
import csv
import re
import sys
from pathlib import Path

import pymupdf

SECTION = re.compile(r"^\d\.\s+(.+)$")
CODE = re.compile(r"^([A-Z]{1,2})\s*[^\w\s*/]\s*(?:\1\s*[^\w\s*/]\s*)?([A-Z*/ \[\]0-9]+)$")
# Tanpa \b: di PDF ada nama yang menempel, misalnya "KabupatenKlaten".
NAME = re.compile(r"^(Kota|Kabupaten|Kab\.|Sebagian)")
TABLE_END = "Bingung? Begini Cara Membaca Kode Plat"


def parse(pdf_path):
    lines = [l.strip() for page in pymupdf.open(pdf_path) for l in page.get_text().splitlines()]
    start = next(i for i, l in enumerate(lines) if l.startswith("1. Sumatera"))
    end = next(i for i, l in enumerate(lines) if i > start and l.startswith(TABLE_END))

    rows, section, region = [], None, None
    for line in lines[start:end]:
        if m := SECTION.match(line):
            section = m.group(1).strip()
        elif NAME.match(line):
            # "KabupatenKaro" -> "Kabupaten Karo"
            region = re.sub(r"^(Kabupaten|Kota)(?=[A-Z])", r"\1 ", line)
        elif m := CODE.match(line):
            prefix, codes = m.groups()
            codes = re.sub(r"\[\d+\]", "", codes)  # buang footnote seperti [7]
            # token: "A**", "*S", "A", atau "J*K*" (typo di PDF, dua huruf menempel)
            for star_pre, letter, star_post in re.findall(r"(\**)([A-Z])(\**)", codes):
                rows.append({"prefix": prefix, "series_letter": letter,
                             "stars": len(star_pre) + len(star_post),
                             "region": region, "area": section})
    return rows


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "region_codes.csv"
    rows = parse(sys.argv[1])

    # Satu huruf bisa muncul dua kali untuk wilayah berbeda (bentrok di artikelnya
    # sendiri). Dua-duanya disimpan; yang memakai lookup harus siap dengan >1 hasil.
    seen, unique = {}, []
    for r in rows:
        key = (r["prefix"], r["series_letter"], r["region"])
        if key not in seen:
            seen[key] = True
            unique.append(r)

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prefix", "series_letter", "stars", "region", "area"])
        w.writeheader()
        w.writerows(sorted(unique, key=lambda r: (r["prefix"], r["series_letter"], r["region"])))

    prefixes = sorted({r["prefix"] for r in unique})
    print(f"{len(unique)} baris, {len(prefixes)} kode depan -> {out}")
    print("Kode depan:", " ".join(prefixes))
    by_key = {}
    for r in unique:
        by_key.setdefault((r["prefix"], r["series_letter"]), []).append(r)
    for (p, s), rs in by_key.items():
        if len(rs) > 1:
            print(f"BENTROK {p} {s}: " + " vs ".join(f"{r['region']} ({'*' * r['stars']})" for r in rs))


if __name__ == "__main__":
    main()
