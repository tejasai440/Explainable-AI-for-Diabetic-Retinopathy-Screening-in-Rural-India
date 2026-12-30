"""Make a small fake 'fundus' dataset so the whole pipeline can be smoke-tested
without downloading APTOS. The images are NOT medical data: grade g simply gets
more dark-red and yellow blobs. Use only to check that the code runs.

    python tests/make_synthetic.py --out /tmp/synth --n 300
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def fake_fundus(grade, rng, w=640, h=480):
    img = np.zeros((h, w, 3), np.uint8)
    c, r = (w // 2 + rng.integers(-8, 8), h // 2), h // 2 - 12
    base = (int(rng.integers(20, 45)), int(rng.integers(60, 95)), int(rng.integers(150, 205)))  # BGR
    cv2.circle(img, c, r, base, -1)
    cv2.circle(img, (c[0] + r // 2, c[1]), r // 7, (150, 215, 245), -1)            # optic disc
    for _ in range(6):                                                              # vessels
        a = rng.uniform(0, 2 * np.pi)
        end = (int(c[0] + r * np.cos(a)), int(c[1] + r * np.sin(a)))
        cv2.line(img, (c[0] + r // 2, c[1]), end, (25, 30, 110), 2)
    for _ in range(grade * 7):                                                      # "lesions"
        a, d = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.8) * r
        p = (int(c[0] + d * np.cos(a)), int(c[1] + d * np.sin(a)))
        col = (15, 15, 90) if rng.random() < 0.6 else (120, 225, 240)
        cv2.circle(img, p, int(rng.integers(3, 7)), col, -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    noise = rng.normal(0, 4, img.shape)
    return np.uint8(np.clip(img + noise * (img.sum(2, keepdims=True) > 0), 0, 255))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out); (out / "train_images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    grades = rng.choice(5, size=a.n, p=[0.45, 0.12, 0.25, 0.08, 0.10])   # roughly APTOS-like imbalance
    rows = []
    for i, g in enumerate(grades):
        cv2.imwrite(str(out / "train_images" / f"s{i:04d}.png"), fake_fundus(int(g), rng))
        rows.append({"id_code": f"s{i:04d}", "diagnosis": int(g)})
    pd.DataFrame(rows).to_csv(out / "train.csv", index=False)
    print(f"Wrote {a.n} synthetic images to {out}")
