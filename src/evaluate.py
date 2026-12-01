"""Evaluate a trained checkpoint on the held-out test split: confusion matrix, per-class
precision/recall/F1, overall accuracy, and the most-confused species pairs.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")

from src.config import CHECKPOINTS_DIR, RESULTS_DIR, SPECIES, ALL_SPECIES
from src.dataset import BirdChunkDataset
from src.model import build_model


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for wav, label in tqdm(loader, desc="test", leave=False):
        wav = wav.to(device)
        logits = model(wav)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(label.numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels)


def plot_confusion_matrix(cm, species, out_path):
    import matplotlib.pyplot as plt

    side = max(11, len(species) * 0.32)
    fig, ax = plt.subplots(figsize=(side + 1, side))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(species)))
    ax.set_yticks(range(len(species)))
    ax.set_xticklabels(species, rotation=90, fontsize=7)
    ax.set_yticklabels(species, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test split, chunk-level)")
    if len(species) <= 20:  # per-cell counts become unreadable clutter past ~20 classes
        for i in range(len(species)):
            for j in range(len(species)):
                if cm[i, j] > 0:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            fontsize=6, color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved confusion matrix plot to {out_path}")


def most_confused_pairs(cm, species, top_k=10):
    pairs = []
    for i in range(len(species)):
        for j in range(len(species)):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], species[i], species[j]))
    pairs.sort(key=lambda x: -x[0])
    return pairs[:top_k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, default="baseline")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-on", type=str, default="original_test",
                         choices=["original_test", "xc_heldout", "full_test"],
                         help="which held-out set to evaluate against ('full_test' = 38-class original+expansion test)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = CHECKPOINTS_DIR / f"best_model_{args.run_name}.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    species = ckpt["species"]
    num_classes = len(species)
    assert species in (SPECIES, ALL_SPECIES), \
        "Checkpoint species list doesn't match either the 17-class or 38-class config lists — was it trained with an older species set?"

    model = build_model(num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded {ckpt_path} (epoch {ckpt['epoch']}, val_acc {ckpt['val_acc']:.3f}, {num_classes} classes)")

    if args.eval_on == "xc_heldout":
        test_ds = BirdChunkDataset("heldout", augment=False, source="xc_supplement")
    elif args.eval_on == "full_test":
        test_ds = BirdChunkDataset("test", augment=False, source="full")
    else:
        test_ds = BirdChunkDataset("test", augment=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    print(f"Eval set ({args.eval_on}): {len(test_ds)} chunks")

    output_tag = f"{args.run_name}_{args.eval_on}"

    preds, labels = get_predictions(model, test_loader, device)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), zero_division=0,
    )
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nOverall accuracy on {args.eval_on}: {acc:.3f}  ({len(labels)} chunks)\n")
    print(f"{'species':28s} {'precision':>9s} {'recall':>9s} {'f1':>9s} {'support':>8s}")
    rows = []
    for i, sp in enumerate(species):
        print(f"{sp:28s} {precision[i]:9.3f} {recall[i]:9.3f} {f1[i]:9.3f} {support[i]:8d}")
        rows.append({"species": sp, "precision": precision[i], "recall": recall[i], "f1": f1[i], "support": int(support[i])})

    import pandas as pd
    metrics_df = pd.DataFrame(rows)
    metrics_path = RESULTS_DIR / f"per_class_metrics_{output_tag}.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nSaved per-class metrics to {metrics_path}")

    plot_confusion_matrix(cm, species, RESULTS_DIR / f"confusion_matrix_{output_tag}.png")
    np.save(RESULTS_DIR / f"confusion_matrix_{output_tag}.npy", cm)

    print("\nMost-confused species pairs (true -> predicted, count):")
    for count, true_sp, pred_sp in most_confused_pairs(cm, species):
        print(f"  {true_sp:26s} -> {pred_sp:26s}  {count}")


if __name__ == "__main__":
    main()
