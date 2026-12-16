"""Siapkan INDO-ALPR dari zip yang sudah diunduh manual.

Sumber : https://data.mendeley.com/datasets/j3256db3fz/1 (tombol "Download All", 7,11 GB)
Lisensi: CC BY 4.0 (Wahyu, Suciati, Fatichah, 2023, doi:10.17632/j3256db3fz.1)

Script ini hanya mengekstrak folder original/ dari zip (folder augmentation/
dilewati), lalu membuat labels.csv dari nama file:
"AG 1738 YS_5656.png" -> plate "AG 1738 YS".

Pakai: python prepare_indo_alpr.py <path ke INDO-ALPR.zip> [folder_tujuan]
"""
import csv
import sys
import zipfile
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg"}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    zip_path = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "indo_alpr"

    rows = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = Path(info.filename).parts
            if info.is_dir() or "original" not in parts:
                continue
            rel = Path(*parts[parts.index("original") + 1:])
            if rel.suffix.lower() not in IMG_EXT:
                continue
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with z.open(info) as src, open(target, "wb") as dst:
                    dst.write(src.read())
            split = rel.parts[0] if len(rel.parts) > 1 else ""
            plate = rel.stem.rsplit("_", 1)[0]
            rows.append({"split": split, "file": rel.as_posix(), "plate": plate})

    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "file", "plate"])
        w.writeheader()
        w.writerows(rows)

    by_split = {}
    for r in rows:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    print(f"{len(rows)} gambar diekstrak ke {out}: {by_split}")
    n_b = sum(r["plate"].startswith("B ") for r in rows)
    print(f"Plat B: {n_b}")


if __name__ == "__main__":
    main()
