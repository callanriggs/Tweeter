"""Fine-tune BirdCnn10 on the 17-class SF bird call dataset.

Default freeze policy: conv_block1-3 of the Cnn10 backbone frozen; conv_block4, fc1, and the
new classification head trainable (see src/model.py). Loss is class-weighted (inverse
frequency of TRAIN-split chunk counts) since chunk counts range ~250-565/species after
energy-window extraction. Best checkpoint is selected by validation accuracy.

Supports --resume-from to continue training an existing checkpoint's weights (optimizer
state is NOT preserved across resume — only the baseline run's first save predates this
option existing in the checkpoint format) so multi-hour CPU runs don't have to restart
from scratch when we want to extend training past its original epoch budget.
"""
import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")

from src.config import CHECKPOINTS_DIR, RESULTS_DIR, SPECIES, NUM_CLASSES, ALL_SPECIES, NUM_CLASSES_ALL, RANDOM_SEED
from src.dataset import BirdChunkDataset
from src.model import BirdCnn10


def compute_class_weights(train_ds: BirdChunkDataset, dampening: str = "sqrt") -> torch.Tensor:
    """Inverse-frequency class weights, optionally dampened.

    Raw inverse-frequency weighting ("none") gives rare classes very high recall (the model
    over-predicts them under uncertainty) but that only costs precision when a rare class has
    a real acoustic neighbor to steal predictions from — e.g. Brewer's Blackbird (weight 1.6)
    saw its precision collapse to 0.49 by stealing from European Starling, while Western Gull
    (weight 4.1, an even more aggressive weight) stayed precise because nothing else sounds
    like a gull. Dampening the weight curve (sqrt) reduces this sink-class bias across the
    board without needing to special-case any one class.
    """
    counts = train_ds.class_counts().values.astype("float32")
    counts = counts.clip(min=1)
    weights = counts.sum() / (len(counts) * counts)
    if dampening == "sqrt":
        weights = np.sqrt(weights)
    elif dampening != "none":
        raise ValueError(f"Unknown dampening: {dampening}")
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    torch.set_grad_enabled(train)
    for wav, label in tqdm(loader, leave=False, desc="train" if train else "val"):
        wav, label = wav.to(device), label.to(device)
        if train:
            optimizer.zero_grad()
        logits = model(wav)
        loss = criterion(logits, label)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * wav.size(0)
        correct += (logits.argmax(dim=1) == label).sum().item()
        total += wav.size(0)
    torch.set_grad_enabled(True)
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25, help="number of NEW epochs to run this invocation")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--weight-dampening", type=str, default="sqrt", choices=["sqrt", "none"],
                         help="dampen inverse-frequency class weights to reduce rare-class sink-bias (see compute_class_weights)")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--freeze-until-block", type=int, default=4,
                         help="freeze conv_block1..min(N,3); block4 always trainable. N=2 unfreezes block3 too.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=6, help="early stop after N epochs with no val-acc improvement")
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--run-name", type=str, default="baseline")
    parser.add_argument("--data-source", type=str, default="original", choices=["original", "combined", "full"],
                         help="'combined' trains on original+XC-supplement train chunks (17-class, validated on original clean val). "
                              "'full' trains on original+XC-supplement+expansion (38-class, validated on the matching 38-class val set)")
    parser.add_argument("--resume-from", type=str, default=None,
                         help="path to a checkpoint to initialize model weights from (optimizer resets)")
    parser.add_argument("--max-batches", type=int, default=None, help="debug: cap batches/epoch")
    args = parser.parse_args()

    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    is_full = args.data_source == "full"
    species_list = ALL_SPECIES if is_full else SPECIES
    num_classes = NUM_CLASSES_ALL if is_full else NUM_CLASSES

    train_ds = BirdChunkDataset("train", augment=True, source=args.data_source)
    # val always matches the problem's full label space: the original clean val set for the
    # 17-class problem, or original+expansion val for the 38-class problem (so val has signal
    # for every class the model is being scored on, not just the original 17).
    val_ds = BirdChunkDataset("val", augment=False, source="full" if is_full else "original")
    print(f"Train chunks: {len(train_ds)}  Val chunks: {len(val_ds)}  Classes: {num_classes}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, persistent_workers=args.num_workers > 0)

    if args.max_batches:
        from itertools import islice
        train_loader = list(islice(train_loader, args.max_batches))
        val_loader = list(islice(val_loader, max(1, args.max_batches // 4)))

    model = BirdCnn10(num_classes, freeze_until_block=args.freeze_until_block).to(device)

    start_epoch_offset = 0
    best_val_acc = -1.0
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_epoch_offset = ckpt.get("epoch", 0)
        best_val_acc = ckpt.get("val_acc", -1.0)
        print(f"Resumed weights from {args.resume_from} (epoch {start_epoch_offset}, val_acc {best_val_acc:.3f})")
    else:
        model.load_pretrained()

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {n_total:,} total, {n_trainable:,} trainable ({100*n_trainable/n_total:.1f}%)")

    class_weights = compute_class_weights(train_ds, dampening=args.weight_dampening).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                   lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=args.lr_patience)

    log_path = RESULTS_DIR / f"training_log_{args.run_name}.csv"
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "seconds"])

    epochs_without_improvement = 0
    ckpt_path = CHECKPOINTS_DIR / f"best_model_{args.run_name}.pt"

    for i in range(1, args.epochs + 1):
        epoch = start_epoch_offset + i
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        elapsed = time.time() - t0
        scheduler.step(val_acc)
        lr_now = optimizer.param_groups[0]["lr"]

        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f} train_acc={train_acc:.3f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}  lr={lr_now:.2e}  ({elapsed:.0f}s)")

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, train_acc, val_loss, val_acc, lr_now, round(elapsed, 1)])

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({
                "model_state": model.state_dict(),
                "species": species_list,
                "epoch": epoch,
                "val_acc": val_acc,
                "args": vars(args),
            }, ckpt_path)
            print(f"  -> new best val_acc={val_acc:.3f}, saved to {ckpt_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"No val improvement for {args.patience} epochs, stopping early.")
                break

    print(f"\nBest val_acc: {best_val_acc:.3f}  (checkpoint: {ckpt_path})")


if __name__ == "__main__":
    main()
