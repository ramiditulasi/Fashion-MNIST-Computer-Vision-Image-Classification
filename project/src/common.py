"""Shared helpers: data loading, class catalogue, metrics."""
import hashlib, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support, confusion_matrix)

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "archive"
OUT = ROOT / "project" / "outputs"
MODELS = ROOT / "project" / "models"
SEED = 42
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def load_idx_images(p):
    d = np.fromfile(p, dtype=np.uint8)
    n = int.from_bytes(d[4:8].tobytes(), "big")
    return d[16:].reshape(n, 28, 28)

def load_idx_labels(p):
    return np.fromfile(p, dtype=np.uint8)[8:]

def load_official():
    Xtr = load_idx_images(ARCHIVE / "train-images-idx3-ubyte")
    ytr = load_idx_labels(ARCHIVE / "train-labels-idx1-ubyte")
    Xte = load_idx_images(ARCHIVE / "t10k-images-idx3-ubyte")
    yte = load_idx_labels(ARCHIVE / "t10k-labels-idx1-ubyte")
    return Xtr, ytr, Xte, yte

def split_train_val(X, y, val_frac=0.1):
    """Stratified validation split from official train only; returns indices too."""
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=val_frac, stratify=y, random_state=SEED)
    return tr, va

def metrics(y, p, proba=None):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(10), zero_division=0)
    m = dict(accuracy=accuracy_score(y, p), balanced_accuracy=balanced_accuracy_score(y, p),
             macro_f1=f1_score(y, p, average="macro"), weighted_f1=f1_score(y, p, average="weighted"))
    if proba is not None:
        top3 = np.argsort(proba, 1)[:, -3:]
        m["top3_accuracy"] = float(np.mean([y[i] in top3[i] for i in range(len(y))]))
    per = pd.DataFrame(dict(class_id=range(10), class_name=CLASSES, precision=pr, recall=rc, f1=f1, support=sup))
    return m, per, confusion_matrix(y, p, labels=range(10))
