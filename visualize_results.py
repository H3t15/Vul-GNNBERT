"""
========================================================================
VISUALIZATION — Training curves, confusion matrix, ROC, PR curve,
                metrics bar chart, per-class breakdown
========================================================================

Run AFTER training and evaluation are complete:
    python visualize_results.py

Reads:
    checkpoints/history.json      — training history (loss, acc per epoch)
    checkpoints/eval_test.json    — evaluation metrics on test split
    dataset_bigvul.jsonl          — raw data (for re-running predictions)
    checkpoints/best_model.pt     — trained model weights

Saves all plots to:
    visualizations/               — one PNG per chart + one combined PDF

Install extra deps if needed:
    pip install matplotlib seaborn scikit-learn
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works without a display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from pathlib import Path


# ── Style config ────────────────────────────────────────────────────────
DARK_BG   = "#0d1117"
CARD_BG   = "#161b22"
ACCENT    = "#58a6ff"
GREEN     = "#3fb950"
RED       = "#f85149"
YELLOW    = "#d29922"
PURPLE    = "#bc8cff"
ORANGE    = "#e3702e"
TEXT      = "#e6edf3"
SUBTEXT   = "#8b949e"
GRID      = "#21262d"

plt.rcParams.update({
    "figure.facecolor"  : DARK_BG,
    "axes.facecolor"    : CARD_BG,
    "axes.edgecolor"    : GRID,
    "axes.labelcolor"   : TEXT,
    "axes.titlecolor"   : TEXT,
    "xtick.color"       : SUBTEXT,
    "ytick.color"       : SUBTEXT,
    "text.color"        : TEXT,
    "grid.color"        : GRID,
    "grid.linewidth"    : 0.6,
    "font.family"       : "monospace",
    "legend.facecolor"  : CARD_BG,
    "legend.edgecolor"  : GRID,
    "savefig.facecolor" : DARK_BG,
    "savefig.dpi"       : 150,
})

OUT_DIR = Path("visualizations")
OUT_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
#  Data loaders
# ══════════════════════════════════════════════════════════════════════

def load_history(path="checkpoints/history.json"):
    if not Path(path).exists():
        print(f"[WARN] {path} not found — skipping training curves.")
        return None
    with open(path) as f:
        return json.load(f)


def load_eval(path="checkpoints/eval_test.json"):
    if not Path(path).exists():
        print(f"[WARN] {path} not found — skipping metrics charts.")
        return None
    with open(path) as f:
        return json.load(f)


def load_predictions(
    data_path="dataset_bigvul.jsonl",
    ckpt_path="checkpoints/best_model.pt",
    split="test",
    max_samples=2000,
):
    """
    Re-run model on test split to get per-sample probabilities.
    Returns (y_true, y_prob) numpy arrays.
    Falls back gracefully if model/data not available.
    """
    try:
        import torch
        from model import HybridVulnerabilityClassifier, CodeBERTTokenizerHelper, VOCAB_SIZE
        from graph_construction import code_to_pyg
        from torch_geometric.data import Batch
    except ImportError as e:
        print(f"[WARN] Cannot load model for ROC/PR curves: {e}")
        return None, None

    if not Path(ckpt_path).exists():
        print(f"[WARN] {ckpt_path} not found.")
        return None, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model for prediction on {split} split (device={device})...")

    model = HybridVulnerabilityClassifier().to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tok = CodeBERTTokenizerHelper()

    samples = []
    with open(data_path) as f:
        for line in f:
            s = json.loads(line.strip())
            if s.get("split") == split:
                samples.append(s)
            if len(samples) >= max_samples:
                break

    y_true, y_prob = [], []
    BATCH = 8

    for i in range(0, len(samples), BATCH):
        batch_s = samples[i : i + BATCH]
        codes  = [s["code"] for s in batch_s]
        labels = [s["label"] for s in batch_s]

        try:
            lang_list = ["cpp" if s.get("file_path","").endswith((".cpp",".cc")) else "c"
                         for s in batch_s]
            graphs = [code_to_pyg(c, l, lang) for c, l, lang in zip(codes, labels, lang_list)]
            graph_batch = Batch.from_data_list(graphs).to(device)
            enc = tok.encode_batch(codes, device=device)

            with torch.no_grad():
                logits = model(
                    input_ids      = enc["input_ids"],
                    attention_mask = enc["attention_mask"],
                    x              = graph_batch.x,
                    edge_index     = graph_batch.edge_index,
                    batch          = graph_batch.batch,
                )
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

            y_true.extend(labels)
            y_prob.extend(probs.tolist())

            if (i // BATCH) % 10 == 0:
                print(f"  Processed {min(i+BATCH, len(samples))}/{len(samples)}", end="\r")
        except Exception as e:
            continue

    print(f"\n  Got {len(y_true)} predictions.")
    return np.array(y_true), np.array(y_prob)


# ══════════════════════════════════════════════════════════════════════
#  Plot 1 — Training & Validation Curves
# ══════════════════════════════════════════════════════════════════════

def plot_training_curves(history):
    epochs     = [r["epoch"]      for r in history]
    train_loss = [r["train_loss"] for r in history]
    val_loss   = [r["val_loss"]   for r in history]
    train_acc  = [r["train_acc"]  for r in history]
    val_acc    = [r["val_acc"]    for r in history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=16, fontweight="bold",
                 color=TEXT, y=1.02)

    # ── Loss ──────────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(epochs, train_loss, color=ACCENT,  linewidth=2.5,
            marker="o", markersize=4, label="Train Loss")
    ax.plot(epochs, val_loss,   color=ORANGE,  linewidth=2.5,
            marker="o", markersize=4, label="Val Loss",   linestyle="--")

    best_epoch = epochs[val_loss.index(min(val_loss))]
    ax.axvline(best_epoch, color=GREEN, linewidth=1.2, linestyle=":",
               label=f"Best (epoch {best_epoch})")

    ax.fill_between(epochs, train_loss, val_loss,
                    alpha=0.06, color=ACCENT)
    ax.set_title("Loss",     fontsize=13, pad=10)
    ax.set_xlabel("Epoch",   fontsize=11)
    ax.set_ylabel("Loss",    fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y")
    ax.set_xticks(epochs)

    # ── Accuracy ──────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(epochs, [v * 100 for v in train_acc], color=ACCENT, linewidth=2.5,
            marker="o", markersize=4, label="Train Acc")
    ax.plot(epochs, [v * 100 for v in val_acc],   color=PURPLE, linewidth=2.5,
            marker="o", markersize=4, label="Val Acc", linestyle="--")

    best_val_acc = max(val_acc) * 100
    ax.axhline(best_val_acc, color=GREEN, linewidth=1, linestyle=":",
               label=f"Best val: {best_val_acc:.1f}%")

    ax.set_title("Accuracy", fontsize=13, pad=10)
    ax.set_xlabel("Epoch",   fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y")
    ax.set_xticks(epochs)
    ax.set_ylim(40, 100)

    plt.tight_layout()
    out = OUT_DIR / "01_training_curves.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════════════
#  Plot 2 — Confusion Matrix Heatmap
# ══════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(eval_data):
    cm = np.array(eval_data["confusion"])   # [[TN, FP], [FN, TP]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Confusion Matrix", fontsize=16, fontweight="bold", y=1.02)

    labels = ["Clean\n(Non-Vul)", "Vulnerable"]

    # ── Raw counts ─────────────────────────────────────────────────────
    ax = axes[0]
    sns.heatmap(
        cm, annot=True, fmt="d", ax=ax,
        cmap=sns.color_palette([CARD_BG, ACCENT], as_cmap=True),
        linewidths=2, linecolor=DARK_BG,
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": 18, "weight": "bold", "color": TEXT},
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Raw Counts",        fontsize=13, pad=12)
    ax.set_xlabel("Predicted",        fontsize=11)
    ax.set_ylabel("Actual",           fontsize=11)
    ax.tick_params(labelsize=10, colors=TEXT)

    # Annotate TN/FP/FN/TP labels
    for (r, c), label in [((0,0),"TN"), ((0,1),"FP"), ((1,0),"FN"), ((1,1),"TP")]:
        color = GREEN if label in ("TN","TP") else RED
        ax.text(c + 0.5, r + 0.78, label, ha="center", va="center",
                fontsize=11, color=color, fontweight="bold")

    # ── Normalised (%) ─────────────────────────────────────────────────
    ax = axes[1]
    cm_norm = cm.astype(float)
    cm_norm[0] /= cm_norm[0].sum()
    cm_norm[1] /= cm_norm[1].sum()

    sns.heatmap(
        cm_norm, annot=True, fmt=".1%", ax=ax,
        cmap=sns.color_palette([CARD_BG, PURPLE], as_cmap=True),
        linewidths=2, linecolor=DARK_BG,
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": 16, "weight": "bold", "color": TEXT},
        cbar_kws={"shrink": 0.8},
        vmin=0, vmax=1,
    )
    ax.set_title("Normalised (row %)", fontsize=13, pad=12)
    ax.set_xlabel("Predicted",         fontsize=11)
    ax.set_ylabel("Actual",            fontsize=11)
    ax.tick_params(labelsize=10, colors=TEXT)

    plt.tight_layout()
    out = OUT_DIR / "02_confusion_matrix.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════════════
#  Plot 3 — Metrics Bar Chart
# ══════════════════════════════════════════════════════════════════════

def plot_metrics_bar(eval_data):
    metrics = {
        "Accuracy"  : eval_data["accuracy"],
        "Precision" : eval_data["precision"],
        "Recall"    : eval_data["recall"],
        "F1-Score"  : eval_data["f1"],
        "ROC-AUC"   : eval_data["roc_auc"],
    }
    names  = list(metrics.keys())
    values = list(metrics.values())
    colors = [ACCENT, GREEN, YELLOW, PURPLE, ORANGE]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Model Performance Metrics (Test Set)",
                 fontsize=16, fontweight="bold", y=1.02)

    bars = ax.bar(names, [v * 100 for v in values],
                  color=colors, width=0.55, zorder=3,
                  edgecolor=DARK_BG, linewidth=1.5)

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{val*100:.2f}%",
                ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=TEXT)

    # Reference lines
    ax.axhline(50, color=SUBTEXT, linewidth=0.8, linestyle=":", label="Random baseline (50%)")
    ax.axhline(80, color=GREEN,   linewidth=0.8, linestyle=":", alpha=0.5, label="80% threshold")

    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.grid(True, axis="y", zorder=0)
    ax.legend(fontsize=10, loc="lower right")
    ax.tick_params(axis="x", labelsize=12)

    # Subtle gradient fill on bars
    for bar, color in zip(bars, colors):
        bar.set_alpha(0.88)

    plt.tight_layout()
    out = OUT_DIR / "03_metrics_bar.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════════════
#  Plot 4 — ROC Curve
# ══════════════════════════════════════════════════════════════════════

def plot_roc_curve(y_true, y_prob, roc_auc_from_eval=None):
    from sklearn.metrics import roc_curve, auc

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle("ROC Curve", fontsize=16, fontweight="bold", y=1.02)

    # Main curve
    ax.plot(fpr, tpr, color=ACCENT, linewidth=2.5,
            label=f"ROC curve  (AUC = {roc_auc:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.08, color=ACCENT)

    # Random baseline
    ax.plot([0, 1], [0, 1], color=SUBTEXT, linewidth=1.2,
            linestyle="--", label="Random (AUC = 0.50)")

    # Mark optimal threshold (closest to top-left corner)
    distances = np.sqrt((1 - tpr)**2 + fpr**2)
    best_idx  = np.argmin(distances)
    ax.scatter(fpr[best_idx], tpr[best_idx], color=GREEN,
               s=100, zorder=5,
               label=f"Best threshold = {thresholds[best_idx]:.3f}")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)

    plt.tight_layout()
    out = OUT_DIR / "04_roc_curve.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    return roc_auc


# ══════════════════════════════════════════════════════════════════════
#  Plot 5 — Precision-Recall Curve
# ══════════════════════════════════════════════════════════════════════

def plot_pr_curve(y_true, y_prob):
    from sklearn.metrics import precision_recall_curve, average_precision_score

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle("Precision-Recall Curve", fontsize=16, fontweight="bold", y=1.02)

    ax.plot(recall, precision, color=PURPLE, linewidth=2.5,
            label=f"PR curve  (AP = {ap:.4f})")
    ax.fill_between(recall, precision, alpha=0.08, color=PURPLE)
    ax.axhline(baseline, color=SUBTEXT, linewidth=1.2, linestyle="--",
               label=f"Baseline (prevalence = {baseline:.2f})")

    # Mark threshold = 0.5
    idx50 = np.argmin(np.abs(thresholds - 0.5))
    ax.scatter(recall[idx50], precision[idx50], color=YELLOW,
               s=100, zorder=5, label=f"Threshold=0.5  "
               f"(P={precision[idx50]:.3f}, R={recall[idx50]:.3f})")

    ax.set_xlabel("Recall",    fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.05)

    plt.tight_layout()
    out = OUT_DIR / "05_pr_curve.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════════════
#  Plot 6 — Threshold Analysis
# ══════════════════════════════════════════════════════════════════════

def plot_threshold_analysis(y_true, y_prob):
    from sklearn.metrics import precision_score, recall_score, f1_score

    thresholds = np.linspace(0.1, 0.9, 81)
    precisions, recalls, f1s, accs = [], [], [], []

    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_true, preds, zero_division=0))
        recalls   .append(recall_score   (y_true, preds, zero_division=0))
        f1s       .append(f1_score       (y_true, preds, zero_division=0))
        accs      .append((preds == y_true).mean())

    best_f1_thresh = thresholds[np.argmax(f1s)]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Metrics vs. Classification Threshold",
                 fontsize=16, fontweight="bold", y=1.02)

    ax.plot(thresholds, precisions, color=GREEN,  linewidth=2, label="Precision")
    ax.plot(thresholds, recalls,    color=RED,    linewidth=2, label="Recall")
    ax.plot(thresholds, f1s,        color=ACCENT, linewidth=2.5, label="F1-Score", zorder=5)
    ax.plot(thresholds, accs,       color=SUBTEXT,linewidth=1.5,
            label="Accuracy", linestyle="--")

    ax.axvline(0.5, color=YELLOW,  linewidth=1.2, linestyle=":",
               label="Default threshold (0.5)")
    ax.axvline(best_f1_thresh, color=PURPLE, linewidth=1.5, linestyle="-.",
               label=f"Best F1 threshold ({best_f1_thresh:.2f})")

    ax.set_xlabel("Threshold", fontsize=12)
    ax.set_ylabel("Score",     fontsize=12)
    ax.set_xlim(0.1, 0.9)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10, loc="center left")
    ax.grid(True)

    # Annotation box
    best_f1 = max(f1s)
    ax.annotate(
        f"Best F1 = {best_f1:.3f}\nat t = {best_f1_thresh:.2f}",
        xy=(best_f1_thresh, best_f1),
        xytext=(best_f1_thresh + 0.08, best_f1 - 0.12),
        fontsize=9, color=PURPLE,
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2),
    )

    plt.tight_layout()
    out = OUT_DIR / "06_threshold_analysis.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════════════
#  Plot 7 — Summary Dashboard (all metrics in one figure)
# ══════════════════════════════════════════════════════════════════════

def plot_dashboard(history, eval_data, y_true=None, y_prob=None):
    from sklearn.metrics import roc_curve, auc, precision_recall_curve

    has_preds = y_true is not None and y_prob is not None

    fig = plt.figure(figsize=(20, 12), facecolor=DARK_BG)
    fig.suptitle("GNN + CodeBERT Vulnerability Classifier — Results Dashboard",
                 fontsize=18, fontweight="bold", color=TEXT, y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32)

    # ── [0,0] Loss curves ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    if history:
        epochs = [r["epoch"] for r in history]
        ax.plot(epochs, [r["train_loss"] for r in history],
                color=ACCENT,  linewidth=2, label="Train", marker="o", markersize=3)
        ax.plot(epochs, [r["val_loss"]   for r in history],
                color=ORANGE, linewidth=2, label="Val",   marker="o", markersize=3,
                linestyle="--")
        ax.set_title("Loss Curves", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.legend(fontsize=9); ax.grid(True); ax.set_xticks(epochs)
    ax.set_facecolor(CARD_BG)

    # ── [0,1] Accuracy curves ─────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    if history:
        ax.plot(epochs, [r["train_acc"]*100 for r in history],
                color=ACCENT,  linewidth=2, label="Train", marker="o", markersize=3)
        ax.plot(epochs, [r["val_acc"]*100   for r in history],
                color=PURPLE, linewidth=2, label="Val",   marker="o", markersize=3,
                linestyle="--")
        ax.set_title("Accuracy Curves", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(40, 100); ax.legend(fontsize=9); ax.grid(True)
        ax.set_xticks(epochs)
    ax.set_facecolor(CARD_BG)

    # ── [0,2] Metrics bar ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    if eval_data:
        mnames  = ["Acc", "Prec", "Recall", "F1", "AUC"]
        mvalues = [eval_data["accuracy"], eval_data["precision"],
                   eval_data["recall"],   eval_data["f1"],
                   eval_data["roc_auc"]]
        mcolors = [ACCENT, GREEN, YELLOW, PURPLE, ORANGE]
        bars = ax.bar(mnames, [v*100 for v in mvalues],
                      color=mcolors, width=0.6, zorder=3,
                      edgecolor=DARK_BG)
        for bar, val in zip(bars, mvalues):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{val*100:.1f}%", ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color=TEXT)
        ax.axhline(50, color=SUBTEXT, linewidth=0.8, linestyle=":")
        ax.set_ylim(0, 108); ax.set_title("Test Metrics", fontsize=12, fontweight="bold")
        ax.set_ylabel("Score (%)"); ax.grid(True, axis="y", zorder=0)
    ax.set_facecolor(CARD_BG)

    # ── [1,0] Confusion matrix ────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    if eval_data:
        cm = np.array(eval_data["confusion"])
        cm_norm = cm.astype(float)
        cm_norm[0] /= cm_norm[0].sum()
        cm_norm[1] /= cm_norm[1].sum()
        sns.heatmap(cm_norm, annot=True, fmt=".1%", ax=ax,
                    cmap=sns.color_palette([CARD_BG, ACCENT], as_cmap=True),
                    linewidths=1.5, linecolor=DARK_BG,
                    xticklabels=["Clean","Vuln"],
                    yticklabels=["Clean","Vuln"],
                    annot_kws={"size":14,"weight":"bold","color":TEXT},
                    cbar=False)
        ax.set_title("Confusion Matrix (norm.)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_facecolor(CARD_BG)

    # ── [1,1] ROC curve ───────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    ax.set_facecolor(CARD_BG)
    if has_preds:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=ACCENT, linewidth=2,
                label=f"AUC = {roc_auc:.4f}")
        ax.fill_between(fpr, tpr, alpha=0.08, color=ACCENT)
        ax.plot([0,1],[0,1], color=SUBTEXT, linestyle="--", linewidth=1)
        ax.set_title("ROC Curve", fontsize=12, fontweight="bold")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend(fontsize=10); ax.grid(True)
    else:
        ax.text(0.5, 0.5, "Run model predictions\nto see ROC curve",
                ha="center", va="center", color=SUBTEXT, fontsize=11)
        ax.set_title("ROC Curve", fontsize=12, fontweight="bold")

    # ── [1,2] PR curve ────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    ax.set_facecolor(CARD_BG)
    if has_preds:
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        from sklearn.metrics import average_precision_score
        ap = average_precision_score(y_true, y_prob)
        ax.plot(rec, prec, color=PURPLE, linewidth=2, label=f"AP = {ap:.4f}")
        ax.fill_between(rec, prec, alpha=0.08, color=PURPLE)
        ax.axhline(y_true.mean(), color=SUBTEXT, linestyle="--", linewidth=1)
        ax.set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
        ax.legend(fontsize=10); ax.grid(True)
    else:
        ax.text(0.5, 0.5, "Run model predictions\nto see PR curve",
                ha="center", va="center", color=SUBTEXT, fontsize=11)
        ax.set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")

    out = OUT_DIR / "00_dashboard.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("VULNERABILITY CLASSIFIER — RESULTS VISUALIZATION")
    print("=" * 60)

    # Detect dataset file
    data_path = "dataset_bigvul.jsonl"
    if not Path(data_path).exists():
        data_path = "dataset_clean.jsonl"
    print(f"\nDataset file : {data_path}")

    # Load saved results
    history   = load_history()
    eval_data = load_eval()

    # Try to re-run predictions for ROC/PR/threshold plots
    print("\nRunning model predictions on test split (for ROC/PR curves)...")
    y_true, y_prob = load_predictions(
        data_path  = data_path,
        ckpt_path  = "checkpoints/best_model.pt",
        split      = "test",
        max_samples= 2000,
    )
    has_preds = y_true is not None and len(y_true) > 0

    # ── Generate all plots ────────────────────────────────────────────
    print("\nGenerating plots...")

    if history:
        print("\n[1/7] Training curves...")
        plot_training_curves(history)

    if eval_data:
        print("\n[2/7] Confusion matrix heatmap...")
        plot_confusion_matrix(eval_data)

        print("\n[3/7] Metrics bar chart...")
        plot_metrics_bar(eval_data)

    if has_preds:
        print("\n[4/7] ROC curve...")
        plot_roc_curve(y_true, y_prob)

        print("\n[5/7] Precision-Recall curve...")
        plot_pr_curve(y_true, y_prob)

        print("\n[6/7] Threshold analysis...")
        plot_threshold_analysis(y_true, y_prob)

    print("\n[7/7] Combined dashboard...")
    plot_dashboard(history, eval_data, y_true, y_prob)

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("ALL PLOTS SAVED TO:  visualizations/")
    print("=" * 60)
    print()
    print("  00_dashboard.png        ← everything in one image")
    print("  01_training_curves.png  ← loss + accuracy per epoch")
    print("  02_confusion_matrix.png ← raw counts + normalised %")
    print("  03_metrics_bar.png      ← Acc / Prec / Recall / F1 / AUC")

    if has_preds:
        print("  04_roc_curve.png        ← ROC with AUC + best threshold")
        print("  05_pr_curve.png         ← Precision-Recall + AP score")
        print("  06_threshold_analysis.png ← metrics vs threshold sweep")
    else:
        print("  (ROC/PR/threshold plots skipped — model or data not found)")

    if eval_data:
        print(f"\nFinal test metrics:")
        print(f"  Accuracy  : {eval_data['accuracy']*100:.2f}%")
        print(f"  Precision : {eval_data['precision']*100:.2f}%")
        print(f"  Recall    : {eval_data['recall']*100:.2f}%")
        print(f"  F1-Score  : {eval_data['f1']*100:.2f}%")
        print(f"  ROC-AUC   : {eval_data['roc_auc']*100:.2f}%")


if __name__ == "__main__":
    main()  