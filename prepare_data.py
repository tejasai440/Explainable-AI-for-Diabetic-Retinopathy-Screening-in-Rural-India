"""Step 1. Preprocess every image once and save a small cached copy.

    python prepare_data.py --csv train.csv --img-dir train_images --out data/aptos

Writes <out>/images/<id>.png (cropped, CLAHE, 224x224) and <out>/labels.csv with
the stratified train/val/test split. Training then reads the cache, which is
many times faster than decoding the full-size photographs every epoch.
"""
import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2

from drxai.config import IMG_SIZE, SEED
from drxai.data import add_splits, read_label_csv
from drxai.preprocess import preprocess


def _one(id_code, img_dir, out_dir, size):
    dst = out_dir / f"{id_code}.png"
    if dst.exists():
        return True
    for ext in (".png", ".jpeg", ".jpg"):
        src = img_dir / f"{id_code}{ext}"
        if src.exists():
            img = cv2.imread(str(src))
            if img is None:
                return False
            cv2.imwrite(str(dst), cv2.cvtColor(preprocess(img, size), cv2.COLOR_RGB2BGR))
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=IMG_SIZE)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    df = read_label_csv(a.csv)
    with Pool(a.workers) as pool:
        ok = pool.map(partial(_one, img_dir=Path(a.img_dir), out_dir=out / "images", size=a.size),
                      df["id_code"], chunksize=32)
    missing = len(df) - sum(ok)
    df = add_splits(df[ok].reset_index(drop=True), a.seed)
    df.to_csv(out / "labels.csv", index=False)
    print(f"Cached {len(df)} images to {out / 'images'} ({missing} missing or unreadable)")
    print(df.groupby(["split", "diagnosis"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
