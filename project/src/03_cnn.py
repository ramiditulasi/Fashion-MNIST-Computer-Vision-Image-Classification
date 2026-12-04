"""Small CNN (native 28x28 gray). Train/select on val only. Saves champion checkpoint; test untouched."""
import json, time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *

torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(4)
Xtr, ytr, _, _ = load_official()
s = np.load(OUT / "split_indices.npz"); tr, va = s["train"], s["val"]
MEAN, STD = float(Xtr[tr].mean() / 255), float(Xtr[tr].std() / 255)   # fit on train only
T = lambda X: ((torch.tensor(X, dtype=torch.float32) / 255 - MEAN) / STD).unsqueeze(1)

class Net(nn.Module):
    def __init__(s, w=32, p=0.3):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        s.f = nn.Sequential(blk(1, w), blk(w, 2 * w), nn.Conv2d(2 * w, 4 * w, 3, padding=1), nn.BatchNorm2d(4 * w), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        s.c = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(4 * w, 10))
    def forward(s, x): return s.c(s.f(x))

def augment(x):  # small shifts + horizontal flip (flip preserves garment category); train only
    if torch.rand(1) < 0.0: pass
    flip = torch.rand(x.size(0)) < 0.5; x = torch.where(flip[:, None, None, None], x.flip(3), x)
    dx, dy = np.random.randint(-2, 3, 2); return torch.roll(x, (int(dy), int(dx)), (2, 3))

def run(w, p, lr, epochs, bs=128, aug=True):
    m = Net(w, p); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(tr) + bs - 1) // bs))
    Xt, yt = T(Xtr[tr]), torch.tensor(ytr[tr]).long(); Xv, yv = T(Xtr[va]), torch.tensor(ytr[va]).long()
    best, bstate, bad, log = 0, None, 0, []
    for ep in range(epochs):
        m.train(); t = time.time(); perm = torch.randperm(len(tr)); tl = 0
        for i in range(0, len(tr), bs):
            b = perm[i:i + bs]; x = augment(Xt[b]) if aug else Xt[b]
            loss = F.cross_entropy(m(x), yt[b], label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(b)
        m.eval()
        with torch.no_grad(): vl = F.cross_entropy(m(Xv), yv).item(); acc = (m(Xv).argmax(1) == yv).float().mean().item()
        log.append(dict(epoch=ep + 1, train_loss=tl / len(tr), val_loss=vl, val_acc=acc, sec=time.time() - t)); print(w, p, lr, log[-1], flush=True)
        if acc > best: best, bstate, bad = acc, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= 4: break
    return best, bstate, log

import sys
configs = [dict(w=16, p=0.2, lr=3e-3, epochs=8), dict(w=32, p=0.3, lr=3e-3, epochs=12)]
results = []; champ = None
for c in configs:
    t = time.time(); best, st, log = run(**c); results.append(dict(config=c, best_val_acc=best, total_sec=time.time() - t, log=log))
    if champ is None or best > champ[0]: champ = (best, st, c)
MODELS.mkdir(exist_ok=True)
torch.save(dict(state=champ[1], config=champ[2], mean=MEAN, std=STD, classes=CLASSES), MODELS / "cnn_champion.pt")
json.dump(results, open(OUT / "cnn_training.json", "w"), indent=2)
print("champion", champ[2], champ[0])
