"""Build the 'is this an okra leaf?' reference from the training images.

Run once after training:  python build_ood.py
Stores per-class feature centroids and a distance threshold in artifacts/ood.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import build_model, eval_transform, get_device

DEFAULT_DATA_DIR = Path.home() / "Desktop/okra/Okra Leaf Bangladesh/Root"
ART = Path(__file__).parent / "artifacts"


def features(model, x):
    f = model.avgpool(model.features(x))
    return torch.flatten(f, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--percentile", type=float, default=99.5)
    args = ap.parse_args()

    device = get_device()
    ckpt = torch.load(ART / "okra_model.pt", map_location=device)
    names = ckpt["class_names"]
    model = build_model(len(names), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    tf = eval_transform()

    feats, labels = [], []
    for i, n in enumerate(names):
        files = [p for p in args.data_dir.rglob("*") if p.parent.name == n and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        for p in files:
            x = tf(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                feats.append(features(model, x)[0].cpu().numpy())
            labels.append(i)
    F = np.array(feats)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    y = np.array(labels)
    cents = np.stack([F[y == i].mean(0) for i in range(len(names))])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    dist = 1 - (F @ cents.T).max(1)  # cosine distance to nearest class centroid
    thr = float(np.percentile(dist, args.percentile))
    (ART / "ood.json").write_text(json.dumps({"centroids": cents.tolist(), "threshold": thr}))
    print(f"{len(F)} images, threshold={thr:.4f} (median {np.median(dist):.4f}, max {dist.max():.4f})")


if __name__ == "__main__":
    main()
