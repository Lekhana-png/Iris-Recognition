# organize_casia.py
import argparse, shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def organize(raw_root: Path, out_root: Path, subjects_limit: int = 0, max_per_person: int = 0):
    assert raw_root.exists(), f"Raw root not found: {raw_root}"
    out_root.mkdir(parents=True, exist_ok=True)

    # CASIA subject folders are numeric: 000..999; inside each: L/ and R/
    subjects = sorted([p for p in raw_root.iterdir() if p.is_dir() and p.name.isdigit()],
                      key=lambda p: int(p.name))
    if subjects_limit and subjects_limit > 0:
        subjects = subjects[:subjects_limit]

    copied_total = 0
    for s_idx, subj_dir in enumerate(subjects, 1):
        subj_id = int(subj_dir.name)
        dest_dir = out_root / f"person_{subj_id:04d}"
        dest_dir.mkdir(parents=True, exist_ok=True)

        count_for_person = 0
        for lr in [p for p in subj_dir.iterdir() if p.is_dir()]:
            for img in lr.rglob("*"):
                if img.suffix.lower() not in IMG_EXTS:
                    continue
                if max_per_person and count_for_person >= max_per_person:
                    break
                dst = dest_dir / img.name
                if not dst.exists():
                    shutil.copy2(img, dst)
                    copied_total += 1
                    count_for_person += 1
            if max_per_person and count_for_person >= max_per_person:
                break

        print(f"[{s_idx}/{len(subjects)}] person_{subj_id:04d}: {count_for_person} images")

    print(f"\nDone. Copied {copied_total} images into {out_root}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="data/iris_raw/CASIA-Iris-Thousand")
    ap.add_argument("--out-root", default="data/iris")
    ap.add_argument("--subjects", type=int, default=0)         # 0 = all
    ap.add_argument("--max-per-person", type=int, default=0)   # 0 = all
    args = ap.parse_args()
    organize(Path(args.raw_root), Path(args.out_root), args.subjects, args.max_per_person)
