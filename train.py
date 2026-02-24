"""
========================================================================
STEP 5 — TRAINING SCRIPT (RTX 3050 6GB optimized)
========================================================================
Run:
    python 05_train.py \
        --data   dataset_clean.jsonl \
        --epochs 20 \
        --batch  4 \
        --grad_accum 8 \
        --fp16

Key optimizations for 6GB VRAM:
  • CodeBERT first 8 layers frozen → ~half the grad memory
  • Effective batch = batch_size × grad_accum_steps (4 × 8 = 32)
  • fp16 mixed precision
  • Gradient checkpointing on CodeBERT
  • Graph node cap (MAX_NODES=512) in graph_construction.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader as PyGLoader
from transformers import get_linear_schedule_with_warmup

from model import HybridVulnerabilityClassifier, CodeBERTTokenizerHelper, VOCAB_SIZE
from graph_construction import code_to_pyg


# ── Reproducibility ────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Dataset ────────────────────────────────────────────────────────────

class VulDataset(torch.utils.data.Dataset):
    """
    Loads JSONL, builds PyG graph for each sample, stores raw code for
    CodeBERT tokenisation (done in collate to allow batching).
    """

    def __init__(self, jsonl_path: str, split: str):
        self.samples: list[dict] = []
        self.graphs : list[Data] = []
        errors = 0

        with open(jsonl_path) as f:
            for line in f:
                s = json.loads(line.strip())
                if s.get("split") != split:
                    continue
                try:
                    lang = "cpp" if s.get("file_path", "").endswith((".cpp", ".cc")) else "c"
                    g = code_to_pyg(s["code"], s["label"], lang)
                    g.raw_code = s["code"]
                    self.samples.append(s)
                    self.graphs.append(g)
                except Exception:
                    errors += 1

        print(f"[{split}] {len(self.graphs)} samples loaded  ({errors} skipped)")

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


# ── Collate ────────────────────────────────────────────────────────────

def make_collate_fn(tokeniser: CodeBERTTokenizerHelper, device: torch.device):
    """Returns a collate function that tokenises code AND batches graphs."""

    def collate(data_list: list[Data]):
        codes  = [d.raw_code for d in data_list]
        labels = torch.tensor([d.y.item() for d in data_list], dtype=torch.long)

        # Tokenise for CodeBERT
        enc = tokeniser.encode_batch(codes, device=device)

        # Batch PyG graphs
        batch = Batch.from_data_list(data_list).to(device)

        return enc["input_ids"], enc["attention_mask"], batch, labels.to(device)

    return collate


# ── Training loop ──────────────────────────────────────────────────────

def train_epoch(
    model        : HybridVulnerabilityClassifier,
    loader       : torch.utils.data.DataLoader,
    optimizer    : AdamW,
    scheduler,
    scaler       : GradScaler,
    criterion    : nn.Module,
    device       : torch.device,
    grad_accum   : int,
    use_fp16     : bool,
):
    model.train()
    total_loss = 0.0
    correct = total = 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc="  train", leave=False, ncols=90)
    for step, (input_ids, attn_mask, batch, labels) in enumerate(pbar):
        with autocast(enabled=use_fp16):
            logits = model(
                input_ids      = input_ids,
                attention_mask = attn_mask,
                x              = batch.x,
                edge_index     = batch.edge_index,
                batch          = batch.batch,
            )
            loss = criterion(logits, labels) / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        pbar.set_postfix(loss=f"{loss.item()*grad_accum:.4f}", acc=f"{correct/total:.3f}")

    return total_loss / len(loader), correct / total


@torch.no_grad()
def eval_epoch(
    model     : HybridVulnerabilityClassifier,
    loader    : torch.utils.data.DataLoader,
    criterion : nn.Module,
    device    : torch.device,
    use_fp16  : bool,
):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    for input_ids, attn_mask, batch, labels in loader:
        with autocast(enabled=use_fp16):
            logits = model(
                input_ids      = input_ids,
                attention_mask = attn_mask,
                x              = batch.x,
                edge_index     = batch.edge_index,
                batch          = batch.batch,
            )
            loss = criterion(logits, labels)

        total_loss  += loss.item()
        probs        = torch.softmax(logits, dim=-1)[:, 1]
        preds        = logits.argmax(dim=-1)
        all_preds   .extend(preds.cpu().tolist())
        all_labels  .extend(labels.cpu().tolist())
        all_probs   .extend(probs.cpu().tolist())

    avg_loss = total_loss / len(loader)
    acc      = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    return avg_loss, acc, all_preds, all_labels, all_probs


# ── Main ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",       default="dataset_clean.jsonl")
    ap.add_argument("--epochs",     type=int,   default=20)
    ap.add_argument("--batch",      type=int,   default=4,
                    help="Per-step batch size (effective = batch × grad_accum)")
    ap.add_argument("--grad_accum", type=int,   default=8,
                    help="Gradient accumulation steps → effective batch = batch × grad_accum")
    ap.add_argument("--lr",         type=float, default=3e-4,
                    help="LR for GNN+fusion. CodeBERT gets lr*0.01. Default 3e-4 works well.")
    ap.add_argument("--freeze",     type=int,   default=8,
                    help="Number of CodeBERT layers to freeze (0=none, 12=all)")
    ap.add_argument("--fp16",       action="store_true", default=True)
    ap.add_argument("--workers",    type=int,   default=0,
                    help="DataLoader workers (0 = main process, safer on Windows)")
    ap.add_argument("--out_dir",    default="checkpoints")
    ap.add_argument("--resume",     action="store_true", default=False,
                    help="Resume training from checkpoints/last_checkpoint.pt")
    args = ap.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device        : {device}")
    if device.type == "cuda":
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
        print(f"VRAM          : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Batch size    : {args.batch} (effective {args.batch * args.grad_accum} with grad_accum)")
    print(f"FP16          : {args.fp16 and device.type == 'cuda'}")

    use_fp16 = args.fp16 and device.type == "cuda"

    # ── Datasets ──────────────────────────────────────────────────────
    tok     = CodeBERTTokenizerHelper()
    collate = make_collate_fn(tok, device)

    train_ds = VulDataset(args.data, "train")
    val_ds   = VulDataset(args.data, "val")

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        collate_fn=collate, num_workers=args.workers, pin_memory=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        collate_fn=collate, num_workers=args.workers,
    )

    # ── Model ─────────────────────────────────────────────────────────
    model = HybridVulnerabilityClassifier(freeze_codebert_layers=args.freeze).to(device)

    # Gradient checkpointing for CodeBERT (saves ~40% VRAM at ~20% speed cost)
    # Gradient checkpointing disabled — causes hangs with frozen layers on PyTorch < 2.2
    # model.codebert.encoder.gradient_checkpointing_enable()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Parameters    : {total:,} total  |  {trainable:,} trainable")

    # ── Class weights (handle imbalance) ──────────────────────────────
    labels_all = [s["label"] for s in train_ds.samples]
    n_pos = sum(labels_all)
    n_neg = len(labels_all) - n_pos
    if n_pos > 0 and n_neg > 0:
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float, device=device)
    else:
        pos_weight = None

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, pos_weight.item() if pos_weight is not None else 1.0],
                             device=device),
        label_smoothing=0.1,   # prevents overconfident predictions early in training
    )

    # ── Optimiser & Scheduler ─────────────────────────────────────────
    # Use different LR for CodeBERT vs. new layers (discriminative LR)
    bert_params  = list(model.codebert.parameters())
    other_params = list(model.gnn.parameters()) + list(model.fusion.parameters())

    # Discriminative learning rates:
    #   CodeBERT (pretrained) → very small LR to avoid catastrophic forgetting
    #   GNN + Fusion (randomly initialized) → much larger LR to actually learn
    optimizer = AdamW([
        {"params": bert_params,  "lr": args.lr * 0.01, "weight_decay": 0.01},
        {"params": other_params, "lr": args.lr,         "weight_decay": 1e-4},
    ])

    total_steps  = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = total_steps // 10

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps   = warmup_steps,
        num_training_steps = total_steps,
    )

    scaler = GradScaler(enabled=use_fp16)

    # ── Training loop ─────────────────────────────────────────────────
    os.makedirs(args.out_dir, exist_ok=True)
    best_val_loss = float("inf")
    history = []
    start_epoch = 1

    # ── Resume logic ──────────────────────────────────────────────────
    last_ckpt = Path(args.out_dir) / "last_checkpoint.pt"
    if args.resume and last_ckpt.exists():
        print(f"\nResuming from {last_ckpt} ...")
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch    = ckpt["epoch"] + 1
        best_val_loss  = ckpt.get("best_val_loss", float("inf"))
        history        = ckpt.get("history", [])
        print(f"  Resumed at epoch {start_epoch}  (best val loss so far: {best_val_loss:.4f})")
    elif args.resume:
        print("No checkpoint found — starting from scratch.")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler,
            scaler, criterion, device, args.grad_accum, use_fp16,
        )
        val_loss, val_acc, _, _, _ = eval_epoch(
            model, val_loader, criterion, device, use_fp16,
        )

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"({elapsed:.0f}s)"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss,     "val_acc": val_acc,
        })

        # Save last checkpoint every epoch (for resume)
        torch.save({
            "epoch"         : epoch,
            "state_dict"    : model.state_dict(),
            "optimizer"     : optimizer.state_dict(),
            "scheduler"     : scheduler.state_dict(),
            "scaler"        : scaler.state_dict(),
            "best_val_loss" : best_val_loss,
            "history"       : history,
        }, Path(args.out_dir) / "last_checkpoint.pt")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = Path(args.out_dir) / "best_model.pt"
            torch.save({
                "epoch"      : epoch,
                "state_dict" : model.state_dict(),
                "optimizer"  : optimizer.state_dict(),
                "val_loss"   : val_loss,
            }, ckpt_path)
            print(f"  ✅  Best checkpoint saved → {ckpt_path}")

    # Save training history
    with open(Path(args.out_dir) / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\nTraining complete.")
    print(f"Best val loss : {best_val_loss:.4f}")
    print(f"Checkpoints   : {args.out_dir}/")


if __name__ == "__main__":
    # Rename modules to match relative imports
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from pathlib import Path
    main()