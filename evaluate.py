"""Step 3. Evaluate on the held-out test split and save figures for the report.

    python evaluate.py --data data/aptos --run runs/effb0

Writes metrics.json, classification_report.txt, confusion_matrix.png,
training_curves.png and gradcam_samples.png into the run folder.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from drxai.config import GRADES
from drxai.data import FundusDataset, normalize
from drxai.gradcam import GradCAM, overlay_heatmap
from drxai.metrics import compute_metrics
from drxai.model import gradcam_layer, load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", default="runs/effb0")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()

    run, data = Path(a.run), Path(a.data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(run / "best_model.pt", device)
    df = pd.read_csv(data / "labels.csv")
    df = df[df.split == a.split].reset_index(drop=True)

    ys, probs = [], []
    with torch.no_grad():
        for x, y in DataLoader(FundusDataset(df, data / "images"), batch_size=64, num_workers=2):
            probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
            ys += y.tolist()
    probs = np.concatenate(probs)
    preds = probs.argmax(1)
    m = compute_metrics(ys, preds, probs)
    json.dump(m, open(run / "metrics.json", "w"), indent=1)

    lines = [f"{a.split} split, n={m['n']}, checkpoint epoch {ckpt.get('epoch')}", "",
             f"Accuracy                  {m['accuracy']:.4f}",
             f"Quadratic weighted kappa  {m['quadratic_weighted_kappa']:.4f}",
             f"Macro precision/recall/F1 {m['macro']['precision']:.4f} / {m['macro']['recall']:.4f} / {m['macro']['f1']:.4f}",
             "", f"{'Grade':<18}{'Precision':>10}{'Recall':>10}{'F1':>10}{'Support':>10}"]
    for g, c in m["per_class"].items():
        lines.append(f"{g:<18}{c['precision']:>10.4f}{c['recall']:>10.4f}{c['f1']:>10.4f}{c['support']:>10d}")
    r = m["referable_dr"]
    lines += ["", "Referable DR (Moderate or worse) as a yes/no screening decision:",
              f"  Sensitivity {r['sensitivity']:.4f}   Specificity {r['specificity']:.4f}"
              + (f"   AUC {r['auc']:.4f}" if "auc" in r else ""),
              f"  Missed referable cases: {r['missed_cases']}   False referrals: {r['false_referrals']}"]
    (run / "classification_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # confusion matrix
    cm = np.array(m["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5), GRADES, rotation=30, ha="right"); ax.set_yticks(range(5), GRADES)
    ax.set_xlabel("Predicted grade"); ax.set_ylabel("True grade")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(run / "confusion_matrix.png", dpi=160); plt.close(fig)

    # training curves
    if (run / "history.json").exists():
        h = pd.DataFrame(json.load(open(run / "history.json")))
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for ax, key, title in zip(axes, ["loss", "acc", "kappa"], ["Loss", "Accuracy", "Quadratic weighted kappa"]):
            ax.plot(h.epoch, h[f"train_{key}"], label="train"); ax.plot(h.epoch, h[f"val_{key}"], label="validation")
            ax.set_title(title); ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(run / "training_curves.png", dpi=160); plt.close(fig)

    # Grad-CAM examples: two correctly graded images per class where available
    cam = GradCAM(model, gradcam_layer(model))
    fig, axes = plt.subplots(4, 5, figsize=(13, 10.5))
    for g in range(5):
        idx = [i for i in range(len(df)) if ys[i] == g and preds[i] == g][:2] or [i for i in range(len(df)) if ys[i] == g][:2]
        for k in range(2):
            a0, a1 = axes[2 * k, g], axes[2 * k + 1, g]
            a0.axis("off"); a1.axis("off")
            if k >= len(idx):
                continue
            i = idx[k]
            rgb = cv2.cvtColor(cv2.imread(str(data / "images" / f"{df.id_code[i]}.png")), cv2.COLOR_BGR2RGB)
            heat, _ = cam(normalize(rgb).unsqueeze(0).to(device))
            a0.imshow(rgb); a0.set_title(f"True: {GRADES[g]}", fontsize=10)
            a1.imshow(overlay_heatmap(rgb, heat)); a1.set_title(f"Pred: {GRADES[preds[i]]} ({probs[i].max():.0%})", fontsize=10)
    fig.tight_layout(); fig.savefig(run / "gradcam_samples.png", dpi=140); plt.close(fig)
    print(f"\nFigures saved in {run}/")


if __name__ == "__main__":
    main()
