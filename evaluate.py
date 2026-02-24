"""
========================================================================
STEP 6 — EVALUATION SCRIPT
========================================================================
Run:
    python 06_evaluate.py \
        --data      dataset_clean.jsonl \
        --checkpoint checkpoints/best_model.pt \
        --split     test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from model import HybridVulnerabilityClassifier, CodeBERTTokenizerHelper
from train import VulDataset, make_collate_fn, eval_epoch


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────
    model = HybridVulnerabilityClassifier().to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # ── Dataset ───────────────────────────────────────────────────────
    tok      = CodeBERTTokenizerHelper()
    collate  = make_collate_fn(tok, device)
    ds       = VulDataset(args.data, args.split)
    loader   = torch.utils.data.DataLoader(
        ds, batch_size=8, shuffle=False, collate_fn=collate
    )

    criterion = torch.nn.CrossEntropyLoss()
    use_fp16  = device.type == "cuda"

    _, _, all_preds, all_labels, all_probs = eval_epoch(
        model, loader, criterion, device, use_fp16
    )

    # ── Metrics ───────────────────────────────────────────────────────
    acc   = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", pos_label=1
    )
    auc = roc_auc_score(all_labels, all_probs)
    cm  = confusion_matrix(all_labels, all_preds)

    print("\n" + "=" * 60)
    print(f"EVALUATION RESULTS  (split: {args.split})")
    print("=" * 60)
    print(f"  Accuracy   : {acc:.4f}")
    print(f"  Precision  : {prec:.4f}")
    print(f"  Recall     : {rec:.4f}   ← most important for vulnerability detection")
    print(f"  F1-Score   : {f1:.4f}")
    print(f"  ROC-AUC    : {auc:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"  FN={cm[1][0]}  TP={cm[1][1]}")
    print(f"\n{classification_report(all_labels, all_preds, target_names=['Clean','Vulnerable'])}")

    # ── Save results ──────────────────────────────────────────────────
    results = {
        "split"      : args.split,
        "accuracy"   : acc,
        "precision"  : prec,
        "recall"     : rec,
        "f1"         : f1,
        "roc_auc"    : auc,
        "confusion"  : cm.tolist(),
        "n_samples"  : len(all_labels),
    }
    out = Path(args.checkpoint).parent / f"eval_{args.split}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved → {out}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",       default="dataset_clean.jsonl")
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    ap.add_argument("--split",      default="test", choices=["train", "val", "test"])
    evaluate(ap.parse_args())
