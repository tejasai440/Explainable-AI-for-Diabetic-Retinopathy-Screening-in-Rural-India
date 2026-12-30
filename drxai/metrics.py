"""Evaluation metrics listed in the synopsis, plus referable-DR sensitivity/specificity."""
import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from .config import GRADES, REFERABLE_FROM_GRADE


def compute_metrics(y_true, y_pred, probs=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(GRADES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)

    t, q = y_true >= REFERABLE_FROM_GRADE, y_pred >= REFERABLE_FROM_GRADE
    tp, tn, fp, fn = (t & q).sum(), (~t & ~q).sum(), (~t & q).sum(), (t & ~q).sum()
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels)),
        "macro": {"precision": float(mp), "recall": float(mr), "f1": float(mf)},
        "weighted": {"precision": float(wp), "recall": float(wr), "f1": float(wf)},
        "per_class": {GRADES[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                  "support": int(s[i])} for i in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "referable_dr": {"sensitivity": float(tp / max(tp + fn, 1)), "specificity": float(tn / max(tn + fp, 1)),
                         "missed_cases": int(fn), "false_referrals": int(fp)},
    }
    if probs is not None and t.any() and (~t).any():
        out["referable_dr"]["auc"] = float(roc_auc_score(t, np.asarray(probs)[:, REFERABLE_FROM_GRADE:].sum(axis=1)))
    return out
