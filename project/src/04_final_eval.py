"""Freeze champions, retrain baseline on train split, run the official test ONCE. Writes all metrics."""
import json, time, os, resource, numpy as np, pandas as pd, torch, joblib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *
import importlib.util
spec = importlib.util.spec_from_file_location("cnn", "03_cnn_model.py"); cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)

assert not (OUT / "final_test_results.json").exists(), "Test set already evaluated once; refusing to rerun."
Xtr, ytr, Xte, yte = load_official()
s = np.load(OUT / "split_indices.npz"); tr, va = s["train"], s["val"]
base = {r["model"]: r for r in json.load(open(OUT / "baseline_validation.json"))}
flat = lambda X: (X.reshape(len(X), -1) / 255.).astype(np.float32)
H = lambda X: np.array([hog(x, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2)) for x in X], dtype=np.float32)
Hte = H(Xte); Htr = np.load(OUT / "hog_train.npy")
res, per_all, cms = {}, {}, {}
def ev(name, pred, proba, lat_ms, size):
    m, per, cmx = metrics(yte, pred, proba); m.update(latency_ms_per_image_batch=lat_ms, model_bytes=size); res[name] = m; per_all[name] = per; cms[name] = cmx

# Baselines (fit on 54k train split with validation-selected C)
for name, fk, mk in [("logreg_raw", "raw", lambda C: LogisticRegression(C=C, max_iter=300)),
                     ("hog_linsvm", "hog", lambda C: make_pipeline(StandardScaler(), LinearSVC(C=C, dual=False, max_iter=2000)))]:
    C = base[name]["best_C"]; m = mk(C); Ftr, Fte = (flat(Xtr), flat(Xte)) if fk == "raw" else (Htr, Hte)
    m.fit(Ftr[tr], ytr[tr]); t = time.time(); p = m.predict(Fte); lat = (time.time() - t) / len(Fte) * 1000
    dec = m.decision_function(Fte) if hasattr(m, "decision_function") else m.predict_proba(Fte)
    joblib.dump(m, MODELS / f"{name}.joblib"); ev(name, p, dec, lat, os.path.getsize(MODELS / f"{name}.joblib"))

# CNN champion
ck = torch.load(MODELS / "cnn_champion.pt", weights_only=False); net = cm.Net(ck["config"]["w"], ck["config"]["p"]); net.load_state_dict(ck["state"]); net.eval()
X = ((torch.tensor(Xte, dtype=torch.float32) / 255 - ck["mean"]) / ck["std"]).unsqueeze(1)
with torch.no_grad():
    t = time.time(); logits = net(X); lat = (time.time() - t) / len(X) * 1000
    probs = torch.softmax(logits, 1).numpy()
    one = []
    for i in range(200):
        t = time.time(); net(X[i:i + 1]); one.append((time.time() - t) * 1000)
ev("cnn", probs.argmax(1), probs, lat, os.path.getsize(MODELS / "cnn_champion.pt"))
res["cnn"]["single_image_latency_p50_ms"] = float(np.percentile(one, 50)); res["cnn"]["single_image_latency_p95_ms"] = float(np.percentile(one, 95))
res["cnn"]["params"] = int(sum(p.numel() for p in net.parameters()))
# calibration (ECE) + review threshold
conf = probs.max(1); ok = probs.argmax(1) == yte; bins = np.linspace(0, 1, 11); ece = 0
for a, b in zip(bins[:-1], bins[1:]):
    mk = (conf > a) & (conf <= b)
    if mk.any(): ece += mk.mean() * abs(ok[mk].mean() - conf[mk].mean())
res["cnn"]["ece"] = float(ece)
thr = [dict(threshold=t, review_rate=float((conf < t).mean()), accuracy_on_accepted=float(ok[conf >= t].mean())) for t in [.5, .6, .7, .8, .9, .95]]
json.dump(dict(metrics=res, review_thresholds=thr, test_evaluated_once=True), open(OUT / "final_test_results.json", "w"), indent=2)
pd.concat({k: v for k, v in per_all.items()}).to_csv(OUT / "per_class_metrics.csv")
np.save(OUT / "cnn_test_probs.npy", probs)
# confusion figures + top confusions
fig, ax = plt.subplots(1, 3, figsize=(21, 6.5))
for a, (k, c) in zip(ax, cms.items()):
    a.imshow(c, cmap="Blues"); a.set_title(f"{k} (acc {res[k]['accuracy']:.3f})"); a.set_xticks(range(10)); a.set_yticks(range(10))
    a.set_xticklabels(CLASSES, rotation=70, fontsize=7); a.set_yticklabels(CLASSES, fontsize=7)
    for i in range(10):
        for j in range(10): a.text(j, i, c[i, j], ha="center", va="center", fontsize=6, color="white" if c[i, j] > 500 else "black")
plt.tight_layout(); plt.savefig(OUT / "figures" / "confusion_matrices.png", dpi=100); plt.close()
c = cms["cnn"].copy(); np.fill_diagonal(c, 0)
top = sorted([(int(c[i, j]), CLASSES[i], CLASSES[j]) for i in range(10) for j in range(10) if c[i, j]], reverse=True)[:10]
json.dump([dict(count=n, true=a, predicted=b) for n, a, b in top], open(OUT / "top_confusions.json", "w"), indent=2)
# misclassification gallery
wrong = np.where(~ok)[0]; wrong = wrong[np.argsort(-conf[wrong])][:20]
fig, ax = plt.subplots(2, 10, figsize=(16, 4.2))
for a, i in zip(ax.ravel(), wrong):
    a.imshow(Xte[i], cmap="gray"); a.axis("off"); a.set_title(f"T:{CLASSES[yte[i]][:7]}\nP:{CLASSES[probs[i].argmax()][:7]} {conf[i]:.2f}", fontsize=7)
plt.suptitle("Most confident CNN errors"); plt.tight_layout(); plt.savefig(OUT / "figures" / "confident_errors.png", dpi=100); plt.close()
print(json.dumps(res, indent=1)); print(top)
