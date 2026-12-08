"""Train an EfficientNet-B0 okra leaf disease classifier.

Usage:
    python train.py --data-dir "/path/to/Okra Leaf Bangladesh/Root"

The dataset is expected to contain one folder per class (nested folders such as
Root/Disease/<class> are flattened; every leaf folder with images is a class).
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import build_model, eval_transform, get_device, train_transform

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_DATA_DIR = Path.home() / "Desktop/okra/Okra Leaf Bangladesh/Root"
ARTIFACTS = Path(__file__).parent / "artifacts"


def collect_samples(root: Path):
    """Return (paths, labels, class_names) treating each image-holding folder as a class."""
    class_dirs = sorted(
        {p.parent for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS},
        key=lambda d: d.name,
    )
    class_names = [d.name for d in class_dirs]
    paths, labels = [], []
    for idx, d in enumerate(class_dirs):
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                paths.append(str(p))
                labels.append(idx)
    return paths, labels, class_names


class ImageDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            preds = logits.argmax(1)
            total_loss += loss.item() * x.size(0)
            correct += (preds == y).sum().item()
            n += x.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())
    return total_loss / n, correct / n, all_preds, all_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    paths, labels, class_names = collect_samples(args.data_dir)
    if not paths:
        raise SystemExit(f"No images found under {args.data_dir}")
    print(f"Found {len(paths)} images in {len(class_names)} classes: {class_names}")

    # Stratified 70 / 15 / 15 split.
    tr_p, tmp_p, tr_y, tmp_y = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=args.seed)
    va_p, te_p, va_y, te_y = train_test_split(
        tmp_p, tmp_y, test_size=0.50, stratify=tmp_y, random_state=args.seed)
    print(f"Split -> train {len(tr_p)}, val {len(va_p)}, test {len(te_p)}")

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     persistent_workers=args.workers > 0)
    train_dl = DataLoader(ImageDataset(tr_p, tr_y, train_transform()), shuffle=True, **loader_kw)
    val_dl = DataLoader(ImageDataset(va_p, va_y, eval_transform()), **loader_kw)
    test_dl = DataLoader(ImageDataset(te_p, te_y, eval_transform()), **loader_kw)

    device = get_device()
    print(f"Device: {device}")
    model = build_model(len(class_names)).to(device)

    # Light class weighting for the mild imbalance (Fresh has the fewest images).
    counts = np.bincount(tr_y, minlength=len(class_names))
    weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.1)

    # Phase 1: warm up the new head with a frozen backbone; phase 2: fine-tune everything.
    warmup_epochs = min(2, args.epochs)
    for p in model.features.parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr)

    ARTIFACTS.mkdir(exist_ok=True)
    best_val, history = 0.0, []
    for epoch in range(1, args.epochs + 1):
        if epoch == warmup_epochs + 1:
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr / 3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - warmup_epochs)

        t0 = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc, _, _ = run_epoch(model, val_dl, criterion, device)
        if epoch > warmup_epochs:
            scheduler.step()

        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        flag = ""
        if va_acc > best_val:
            best_val = va_acc
            torch.save({"state_dict": model.state_dict(), "class_names": class_names},
                       ARTIFACTS / "okra_model.pt")
            flag = "  * saved"
        print(f"Epoch {epoch:2d}/{args.epochs}  train {tr_loss:.3f}/{tr_acc:.3f}  "
              f"val {va_loss:.3f}/{va_acc:.3f}  ({time.time() - t0:.0f}s){flag}")

    # Evaluate the best checkpoint on the held-out test set.
    ckpt = torch.load(ARTIFACTS / "okra_model.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    te_loss, te_acc, preds, truth = run_epoch(model, test_dl, criterion, device)
    print(f"\nTest accuracy: {te_acc:.4f}")
    report = classification_report(truth, preds, target_names=class_names,
                                   output_dict=True, zero_division=0)
    print(classification_report(truth, preds, target_names=class_names, zero_division=0))

    metrics = {
        "class_names": class_names,
        "best_val_acc": best_val,
        "test_acc": te_acc,
        "test_loss": te_loss,
        "split_sizes": {"train": len(tr_p), "val": len(va_p), "test": len(te_p)},
        "class_counts": {c: int(labels.count(i)) for i, c in enumerate(class_names)},
        "history": history,
        "report": report,
        "confusion_matrix": confusion_matrix(truth, preds).tolist(),
        "test_samples": [[p, y] for p, y in zip(te_p, te_y)],
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model and metrics to {ARTIFACTS}")


if __name__ == "__main__":
    main()
