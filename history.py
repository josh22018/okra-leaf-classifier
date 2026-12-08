"""Tiny on-disk scan history (CSV + thumbnails)."""

import hashlib
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image

HIST_DIR = Path(__file__).parent / "history"
CSV = HIST_DIR / "history.csv"
COLS = ["id", "time", "label", "file", "class", "diagnosis", "confidence", "status"]


def load() -> pd.DataFrame:
    if CSV.exists():
        return pd.read_csv(CSV, dtype={"id": str})
    return pd.DataFrame(columns=COLS)


def image_id(image: Image.Image) -> str:
    buf = BytesIO()
    image.convert("RGB").resize((64, 64)).save(buf, "PNG")
    return hashlib.sha1(buf.getvalue()).hexdigest()[:12]


def add(image: Image.Image, label: str, file: str, cls: str, diagnosis: str,
        confidence: float, status: str) -> bool:
    """Save a scan. Returns False if this image + label is already stored."""
    HIST_DIR.mkdir(exist_ok=True)
    (HIST_DIR / "thumbs").mkdir(exist_ok=True)
    df = load()
    rid = image_id(image) + "-" + hashlib.sha1(label.encode()).hexdigest()[:4]
    if rid in set(df["id"]):
        return False
    thumb = image.convert("RGB")
    thumb.thumbnail((240, 240))
    thumb.save(HIST_DIR / "thumbs" / f"{rid}.jpg", quality=85)
    row = dict(id=rid, time=datetime.now().strftime("%Y-%m-%d %H:%M"), label=label, file=file,
               **{"class": cls}, diagnosis=diagnosis, confidence=round(confidence, 4), status=status)
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(CSV, index=False)
    return True


def delete(ids):
    df = load()
    for i in ids:
        (HIST_DIR / "thumbs" / f"{i}.jpg").unlink(missing_ok=True)
    df[~df["id"].isin(ids)].to_csv(CSV, index=False)


def thumb_path(rid: str) -> Path:
    return HIST_DIR / "thumbs" / f"{rid}.jpg"
