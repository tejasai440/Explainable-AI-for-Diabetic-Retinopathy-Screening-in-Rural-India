"""Rebuilds notebooks/dr_xai_kaggle.ipynb from the current source files.
Run this after editing any file in drxai/ or the top-level scripts:

    python notebooks/build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["drxai/__init__.py", "drxai/config.py", "drxai/preprocess.py", "drxai/data.py", "drxai/model.py",
         "drxai/gradcam.py", "drxai/metrics.py", "drxai/referral.py", "drxai/inference.py",
         "prepare_data.py", "train.py", "evaluate.py", "predict.py"]

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("# Explainable AI for Diabetic Retinopathy Screening in Rural India\n"
   "Project batch MP-A18. EfficientNet-B0 (transfer learning) + Grad-CAM, trained on APTOS 2019.\n\n"
   "**Before running:**\n"
   "1. *Add Input* → search **APTOS 2019 Blindness Detection** → add it (accept the competition rules first).\n"
   "2. *Settings → Accelerator* → **GPU T4**.\n"
   "3. *Settings → Internet* → **On** (needed once, to download ImageNet weights).\n"
   "4. *Run All*. When it finishes, download `best_model.pt` from the Output panel.")
md("## 1. Project source code\nThese cells write the project files into `/kaggle/working/dr-xai`.")
code("import os\nos.makedirs('/kaggle/working/dr-xai/drxai', exist_ok=True)\nos.chdir('/kaggle/working/dr-xai')")
for f in FILES:
    code(f"%%writefile {f}\n" + (ROOT / f).read_text())
md("## 2. Locate the dataset")
code("import glob, os\n"
     "hits = [p for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'aptos' in p.lower()]\n"
     "assert hits, 'APTOS 2019 not found. Add the dataset with Add Input (see the top of the notebook).'\n"
     "SRC = os.path.dirname(hits[0])\n"
     "print('Dataset folder:', SRC, '|', len(os.listdir(SRC + '/train_images')), 'images')")
md("## 3. Preprocess once and cache\n"
   "Crop black borders, pad to square, resize to 224×224, CLAHE. Also makes the stratified 80/10/10 split.")
code("!python prepare_data.py --csv \"$SRC/train.csv\" --img-dir \"$SRC/train_images\" "
     "--out /kaggle/working/cache --workers 4")
code("import cv2, pandas as pd, matplotlib.pyplot as plt\n"
     "from drxai.config import GRADES\n"
     "df = pd.read_csv('/kaggle/working/cache/labels.csv')\n"
     "fig, ax = plt.subplots(2, 5, figsize=(15, 6))\n"
     "for g in range(5):\n"
     "    i = df[df.diagnosis == g].id_code.iloc[0]\n"
     "    raw = cv2.cvtColor(cv2.imread(f'{SRC}/train_images/{i}.png'), cv2.COLOR_BGR2RGB)\n"
     "    ax[0, g].imshow(raw); ax[0, g].set_title(f'{GRADES[g]} (original)'); ax[0, g].axis('off')\n"
     "    ax[1, g].imshow(cv2.cvtColor(cv2.imread(f'/kaggle/working/cache/images/{i}.png'), cv2.COLOR_BGR2RGB))\n"
     "    ax[1, g].set_title('after preprocessing'); ax[1, g].axis('off')\n"
     "plt.tight_layout(); plt.show()\n"
     "df.diagnosis.map(dict(enumerate(GRADES))).value_counts().reindex(GRADES).plot.bar(\n"
     "    title='Class distribution (APTOS 2019)', rot=20); plt.show()")
md("## 4. Train\nAdam, lr 1e-4, class-weighted cross-entropy, early stopping on validation quadratic weighted kappa.")
code("!python train.py --data /kaggle/working/cache --out /kaggle/working/run "
     "--epochs 30 --batch-size 32 --lr 1e-4 --patience 7 --workers 2")
md("## 5. Evaluate on the held-out test split")
code("!python evaluate.py --data /kaggle/working/cache --run /kaggle/working/run")
code("from IPython.display import Image, display\n"
     "for f in ['training_curves.png', 'confusion_matrix.png', 'gradcam_samples.png']:\n"
     "    display(Image(f'/kaggle/working/run/{f}'))")
md("## 6. Screen a single image (what the web app does)")
code("import json, matplotlib.pyplot as plt\n"
     "from drxai.inference import Screener, read_image\n"
     "s = Screener('/kaggle/working/run/best_model.pt')\n"
     "row = df[(df.split == 'test') & (df.diagnosis >= 2)].iloc[0]\n"
     "res = s.screen(read_image(f'{SRC}/train_images/{row.id_code}.png'))\n"
     "fig, ax = plt.subplots(1, 2, figsize=(10, 5))\n"
     "ax[0].imshow(res['processed']); ax[0].set_title(f'True grade: {GRADES[row.diagnosis]}'); ax[0].axis('off')\n"
     "ax[1].imshow(res['heatmap']); ax[1].set_title('Grad-CAM'); ax[1].axis('off'); plt.show()\n"
     "print(json.dumps(res['report'], indent=2))")
md("## 7. Files to download\n`best_model.pt` goes into the `models/` folder of the project on your laptop. "
   "The PNG figures and `metrics.json` are for the review presentation and the report.")
code("import shutil\n"
     "for f in ['best_model.pt', 'metrics.json', 'classification_report.txt', 'history.json',\n"
     "          'training_curves.png', 'confusion_matrix.png', 'gradcam_samples.png']:\n"
     "    shutil.copy(f'/kaggle/working/run/{f}', f'/kaggle/working/{f}')\n"
     "shutil.rmtree('/kaggle/working/cache')   # keep the Output panel small\n"
     "print(open('/kaggle/working/classification_report.txt').read())")

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
out = ROOT / "notebooks" / "dr_xai_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("Wrote", out, f"({len(cells)} cells)")
