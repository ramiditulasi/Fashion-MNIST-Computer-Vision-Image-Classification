"""Data validation, manifest (SQLite), EDA and quality report."""
import json, sqlite3, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

F = OUT / "figures"; F.mkdir(parents=True, exist_ok=True)
Xtr, ytr, Xte, yte = load_official()
rep = {}

# --- CSV vs IDX reconciliation
tr_csv = pd.read_csv(ARCHIVE / "fashion-mnist_train.csv")
te_csv = pd.read_csv(ARCHIVE / "fashion-mnist_test.csv")
rep["csv_columns"] = int(tr_csv.shape[1])
rep["csv_matches_idx_train"] = bool(np.array_equal(tr_csv.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8), Xtr)
                                    and np.array_equal(tr_csv.label.values, ytr))
rep["csv_matches_idx_test"] = bool(np.array_equal(te_csv.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8), Xte)
                                   and np.array_equal(te_csv.label.values, yte))
rep["source_sha256"] = {p.name: sha256(p) for p in sorted(ARCHIVE.iterdir()) if p.is_file()}

# --- quality checks
for n, X, y in [("train", Xtr, ytr), ("test", Xte, yte)]:
    rep[n] = dict(count=len(y), shape=list(X.shape[1:]), dtype=str(X.dtype), pix_min=int(X.min()), pix_max=int(X.max()),
                  label_min=int(y.min()), label_max=int(y.max()), nulls=0,
                  class_counts={CLASSES[k]: int((y == k).sum()) for k in range(10)},
                  blank_images=int((X.reshape(len(X), -1).max(1) == 0).sum()),
                  mean_pixel=float(X.mean()/255), std_pixel=float(X.std()/255))
h = lambda X: [hash(x.tobytes()) for x in X]
htr, hte = h(Xtr), h(Xte)
from collections import Counter
ctr = Counter(htr)
rep["duplicates_within_train"] = int(sum(v - 1 for v in ctr.values() if v > 1))
rep["test_leakage_exact_dupes"] = int(sum(1 for x in hte if x in ctr))
rep["test_leakage_rate"] = rep["test_leakage_exact_dupes"] / len(hte)
# duplicates with conflicting labels
lab = {}
for hh, yy in zip(htr, ytr): lab.setdefault(hh, set()).add(int(yy))
rep["train_dupes_conflicting_labels"] = int(sum(1 for s in lab.values() if len(s) > 1))

tr_idx, va_idx = split_train_val(Xtr, ytr)
rep["split"] = dict(train=len(tr_idx), val=len(va_idx), test=len(yte), seed=SEED,
                    val_class_counts=np.bincount(ytr[va_idx], minlength=10).tolist())
rep["train_vs_test_mean_diff"] = float(abs(Xtr.mean() - Xte.mean()) / 255)
json.dump(rep, open(OUT / "data_quality_report.json", "w"), indent=2)
np.savez(OUT / "split_indices.npz", train=tr_idx, val=va_idx)

# --- SQLite manifest (stand-in for MySQL schema in requirements)
db = sqlite3.connect(OUT / "manifest.sqlite"); c = db.cursor()
c.executescript("""
DROP TABLE IF EXISTS class_catalogue; DROP TABLE IF EXISTS media_assets; DROP TABLE IF EXISTS split_manifest;
CREATE TABLE class_catalogue(class_id INTEGER PRIMARY KEY CHECK(class_id BETWEEN 0 AND 9), class_name TEXT NOT NULL);
CREATE TABLE media_assets(media_asset_id INTEGER PRIMARY KEY, source_file TEXT, source_row INTEGER, class_id INTEGER REFERENCES class_catalogue,
  pixel_sha1 TEXT, dataset_version TEXT, UNIQUE(source_file, source_row));
CREATE TABLE split_manifest(media_asset_id INTEGER PRIMARY KEY REFERENCES media_assets, split TEXT CHECK(split IN('train','val','test')));
CREATE INDEX ix_assets_class ON media_assets(class_id);
""")
c.executemany("INSERT INTO class_catalogue VALUES(?,?)", list(enumerate(CLASSES)))
import hashlib
rows, splits, i = [], [], 0
vset = set(va_idx.tolist())
for name, X, y, f in [("train", Xtr, ytr, "train-images-idx3-ubyte"), ("test", Xte, yte, "t10k-images-idx3-ubyte")]:
    for r in range(len(y)):
        rows.append((i, f, r, int(y[r]), hashlib.sha1(X[r].tobytes()).hexdigest(), "fashion-mnist-v1"))
        splits.append((i, "test" if name == "test" else ("val" if r in vset else "train"))); i += 1
c.executemany("INSERT INTO media_assets VALUES(?,?,?,?,?,?)", rows)
c.executemany("INSERT INTO split_manifest VALUES(?,?)", splits); db.commit()
rep["sql_check"] = dict(c.execute("SELECT split, COUNT(*) FROM split_manifest GROUP BY split").fetchall())
rep["sql_hash_dupes_across_splits"] = c.execute("""SELECT COUNT(DISTINCT a.pixel_sha1) FROM media_assets a JOIN split_manifest s USING(media_asset_id)
  JOIN media_assets b ON a.pixel_sha1=b.pixel_sha1 JOIN split_manifest t ON t.media_asset_id=b.media_asset_id
  WHERE s.split='test' AND t.split IN('train','val')""").fetchone()[0]
json.dump(rep, open(OUT / "data_quality_report.json", "w"), indent=2)

# --- figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (n, y) in zip(ax, [("train", ytr), ("test", yte)]):
    a.bar(CLASSES, np.bincount(y)); a.set_title(f"{n} class counts"); a.tick_params(axis="x", rotation=60)
plt.tight_layout(); plt.savefig(F / "class_counts.png", dpi=110); plt.close()

fig, ax = plt.subplots(2, 5, figsize=(11, 5))
for k, a in enumerate(ax.ravel()):
    a.imshow(Xtr[ytr == k].mean(0), cmap="gray"); a.set_title(CLASSES[k]); a.axis("off")
plt.suptitle("Class mean images"); plt.tight_layout(); plt.savefig(F / "class_means.png", dpi=110); plt.close()

fig, ax = plt.subplots(10, 10, figsize=(10, 10))
rng = np.random.RandomState(SEED)
for k in range(10):
    ids = rng.choice(np.where(ytr == k)[0], 10, replace=False)
    for j, ix in enumerate(ids):
        ax[k, j].imshow(Xtr[ix], cmap="gray"); ax[k, j].axis("off")
        if j == 0: ax[k, j].set_title(CLASSES[k], fontsize=7, loc="left")
plt.tight_layout(); plt.savefig(F / "sample_thumbnails.png", dpi=100); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].hist(Xtr.ravel()[::7], bins=64, alpha=.6, label="train", density=True); ax[0].hist(Xte.ravel()[::7], bins=64, alpha=.6, label="test", density=True)
ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("Pixel intensity")
br = Xtr.reshape(len(Xtr), -1).mean(1); ct = Xtr.reshape(len(Xtr), -1).std(1)
ax[1].boxplot([br[ytr == k] for k in range(10)], tick_labels=range(10)); ax[1].set_title("Brightness by class")
ax[2].boxplot([ct[ytr == k] for k in range(10)], tick_labels=range(10)); ax[2].set_title("Contrast (std) by class")
plt.tight_layout(); plt.savefig(F / "intensity.png", dpi=110); plt.close()
print(json.dumps({k: v for k, v in rep.items() if k != "source_sha256"}, indent=1)[:3500])
