"""Screen one image from the command line.

    python predict.py path/to/fundus.png --model models/best_model.pt
"""
import argparse
import json
from pathlib import Path

import cv2

from drxai.inference import Screener, read_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="models/best_model.pt")
    ap.add_argument("--save", default=None, help="where to write the Grad-CAM overlay (default: <image>_gradcam.png)")
    a = ap.parse_args()

    res = Screener(a.model).screen(read_image(a.image))
    print(json.dumps(res["report"], indent=2))
    dst = a.save or str(Path(a.image).with_name(Path(a.image).stem + "_gradcam.png"))
    cv2.imwrite(dst, cv2.cvtColor(res["heatmap"], cv2.COLOR_RGB2BGR))
    print("Grad-CAM overlay:", dst)


if __name__ == "__main__":
    main()
