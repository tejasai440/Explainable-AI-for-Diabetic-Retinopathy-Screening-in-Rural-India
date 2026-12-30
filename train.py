"""Step 2. Train the classifier.

    python train.py --data data/aptos --out runs/effb0

Adam, lr 1e-4, class-weighted cross-entropy, ReduceLROnPlateau, and early
stopping on validation quadratic weighted kappa. The head is trained alone for
the first --warmup-epochs so random head gradients do not damage the pretrained
backbone; after that the whole network is fine-tuned.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from drxai.config import NUM_CLASSES, SEED
from drxai.data import FundusDataset, class_weights
from drxai.metrics import compute_metrics
from drxai.model import build_model, save_checkpoint, set_backbone_trainable


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    total, ys, ps = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device, enabled=device == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total += loss.item() * len(y)
        ys += y.tolist()
        ps += logits.argmax(1).tolist()
    m = compute_metrics(ys, ps)
    return {"loss": total / len(ys), "acc": m["accuracy"], "kappa": m["quadratic_weighted_kappa"],
            "f1": m["macro"]["f1"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder made by prepare_data.py")
    ap.add_argument("--out", default="runs/effb0")
    ap.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights (testing only)")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    df = pd.read_csv(data / "labels.csv")
    tr, va = df[df.split == "train"], df[df.split == "val"]
    print(f"device={device}  train={len(tr)}  val={len(va)}  test={len(df[df.split == 'test'])}")

    dl_tr = DataLoader(FundusDataset(tr, data / "images", train=True), batch_size=a.batch_size, shuffle=True,
                       num_workers=a.workers, pin_memory=device == "cuda", drop_last=len(tr) > a.batch_size)
    dl_va = DataLoader(FundusDataset(va, data / "images"), batch_size=a.batch_size * 2, num_workers=a.workers)

    model = build_model(a.arch, NUM_CLASSES, pretrained=not a.no_pretrained).to(device)
    weights = class_weights(tr["diagnosis"], NUM_CLASSES).to(device)
    print("class weights:", [round(w, 2) for w in weights.tolist()])
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    history, best, bad = [], -1.0, 0
    for epoch in range(1, a.epochs + 1):
        set_backbone_trainable(model, epoch > a.warmup_epochs)
        t0 = time.time()
        t = run_epoch(model, dl_tr, criterion, device, optimizer, scaler)
        v = run_epoch(model, dl_va, criterion, device)
        if epoch > a.warmup_epochs:
            scheduler.step(v["kappa"])
        history.append({"epoch": epoch, **{f"train_{k}": x for k, x in t.items()},
                        **{f"val_{k}": x for k, x in v.items()}, "lr": optimizer.param_groups[0]["lr"]})
        flag = ""
        if v["kappa"] > best:
            best, bad, flag = v["kappa"], 0, "  <- saved"
            save_checkpoint(out / "best_model.pt", model, epoch=epoch, val_kappa=best, val_acc=v["acc"])
        else:
            bad += 1
        print(f"epoch {epoch:02d}  train loss {t['loss']:.4f} acc {t['acc']:.3f} | "
              f"val loss {v['loss']:.4f} acc {v['acc']:.3f} kappa {v['kappa']:.3f} f1 {v['f1']:.3f} "
              f"| {time.time() - t0:.0f}s{flag}")
        json.dump(history, open(out / "history.json", "w"), indent=1)
        if bad >= a.patience:
            print(f"Early stopping: no validation kappa improvement for {a.patience} epochs.")
            break
    print(f"Best validation kappa {best:.4f}. Model: {out / 'best_model.pt'}")


if __name__ == "__main__":
    main()
