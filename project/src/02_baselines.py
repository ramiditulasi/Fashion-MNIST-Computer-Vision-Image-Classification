"""Classical baselines: tuned on validation only. Test is NOT touched here."""
import json, time, numpy as np, joblib
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from common import *

Xtr, ytr, _, _ = load_official()
s = np.load(OUT / "split_indices.npz"); tr, va = s["train"], s["val"]
flat = lambda X: (X.reshape(len(X), -1) / 255.).astype(np.float32)
H = lambda X: np.array([hog(x, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2)) for x in X], dtype=np.float32)
t = time.time(); Htr = H(Xtr); print("hog", Htr.shape, time.time() - t)
np.save(OUT / "hog_train.npy", Htr)
feats = {"raw": flat(Xtr), "hog": Htr}
res = []
grid = {"logreg_raw": ("raw", lambda C: LogisticRegression(C=C, max_iter=300), [0.1, 1.0]),
        "linsvm_raw": ("raw", lambda C: LinearSVC(C=C, dual=False, max_iter=2000), [0.01, 0.1]),
        "hog_linsvm": ("hog", lambda C: LinearSVC(C=C, dual=False, max_iter=2000), [0.1, 1.0, 10.0])}
for name, (fk, mk, Cs) in grid.items():
    F = feats[fk]; best = None
    for C in Cs:
        m = make_pipeline(StandardScaler(), mk(C)) if fk == "hog" else mk(C)
        t = time.time(); m.fit(F[tr], ytr[tr]); sec = time.time() - t
        acc = float((m.predict(F[va]) == ytr[va]).mean()); print(name, C, acc, sec)
        if best is None or acc > best[1]: best = (C, acc, sec)
    res.append(dict(model=name, best_C=best[0], val_acc=best[1], fit_sec=best[2], grid={str(c): None for c in Cs}))
# kernel SVM on HOG: subsample for tuning (compute-bounded), report honestly
from sklearn.svm import SVC
sub = tr[:15000]
m = make_pipeline(StandardScaler(), SVC(C=10, kernel="rbf")); t = time.time(); m.fit(Htr[sub], ytr[sub])
acc = float((m.predict(Htr[va]) == ytr[va]).mean()); print("hog_rbf_svm(15k)", acc, time.time() - t)
res.append(dict(model="hog_rbf_svm_15k_subsample", best_C=10, val_acc=acc, fit_sec=time.time() - t))
json.dump(res, open(OUT / "baseline_validation.json", "w"), indent=2)
# 3-fold CV on best linear model (pipeline keeps scaler inside folds -> no leakage)
b = max([r for r in res if r["model"] == "hog_linsvm"], key=lambda r: r["val_acc"])
cv = cross_val_score(make_pipeline(StandardScaler(), LinearSVC(C=b["best_C"], dual=False)), Htr[tr][:20000], ytr[tr][:20000],
                     cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
json.dump(dict(model="hog_linsvm", folds=cv.tolist(), mean=float(cv.mean()), n=20000), open(OUT / "baseline_cv.json", "w"))
print("cv", cv)
