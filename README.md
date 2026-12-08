# Okra Leaf Disease Classifier

A Streamlit app that classifies okra leaf photos into 6 classes. It uses an EfficientNet-B0 model fine-tuned on the **Okra Leaf Bangladesh** dataset (1,980 images).

| Folder | Label |
|---|---|
| `Fresh` | Healthy (Fresh) |
| `Insects_eaten_leaves` | Insect Damage |
| `Leaf_curl` | Leaf Curl |
| `Leaf_spot` | Leaf Spot |
| `Predisposition` | Predisposition |
| `Yellow_vein_mosaic_virus` | Yellow Vein Mosaic Virus |

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --data-dir "/path/to/Okra Leaf Bangladesh/Root"
```

- The data is split into stratified train, validation and test sets (70 / 15 / 15).
- Training starts from ImageNet weights. The classifier head trains for 2 epochs with the backbone frozen, then the whole network is fine-tuned with AdamW and a cosine learning-rate schedule.
- Training uses augmentation (random crops, flips, rotation and color jitter), class-weighted loss and label smoothing.
- The checkpoint with the best validation accuracy is saved to `artifacts/okra_model.pt`. Test-set metrics are saved to `artifacts/metrics.json`.
- The script uses CUDA or Apple MPS when available.

Options: `--epochs` (default 15), `--batch-size` (32), `--lr` (1e-3), `--seed` (42).

## Run the app

```bash
streamlit run app.py
```

The app has three tabs:
- **Classify:** upload one or more leaf photos, or take one with the camera, to get a diagnosis, its confidence and the full probability chart.
- **Try test samples:** browse held-out test images and see the model's predictions. This tab only works on the machine where the dataset is stored.
- **Model performance:** training curves, a per-class precision/recall/F1 table, the confusion matrix and the class distribution.
