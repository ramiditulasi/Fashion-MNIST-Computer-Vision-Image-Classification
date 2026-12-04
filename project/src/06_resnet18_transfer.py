"""ResNet18 transfer learning (ImageNet weights). Model selection on validation only; one test pass at the end (second test look, reported as such)."""
import json, time, copy, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from common import *
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(os.cpu_count())
SIZE, EPOCHS, BS, BUDGET_S = 64, 4, 128, 40 * 60
Xtr, ytr, Xte, yte = load_official()
s = np.load(OUT / "split_indices.npz"); tr, va = s["train"], s["val"]
IM_M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); IM_S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def prep(X):  # gray -> 3ch replicate, resize, ImageNet normalise
    x = torch.tensor(X, dtype=torch.float32).div(255).unsqueeze(1)
    x = F.interpolate(x, size=SIZE, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    return (x - IM_M) / IM_S
def build():
    m = torchvision.models.resnet18(); m.load_state_dict(torch.load(MODELS / "pretrained" / "resnet18-f37072fd.pth", weights_only=True))
    m.fc = nn.Linear(512, 10); return m
def evaluate(m, X, bs=500):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs): out.append(torch.softmax(m(prep(X[i:i + bs])), 1))
    return torch.cat(out).numpy()
m = build(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
steps = EPOCHS * ((len(tr) + BS - 1) // BS); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
yt = torch.tensor(ytr[tr]).long(); log, best, bstate, t0 = [], 0, None, time.time()
for ep in range(EPOCHS):
    m.train(); te = time.time(); perm = torch.randperm(len(tr)); tl = 0
    for i in range(0, len(tr), BS):
        b = perm[i:i + BS]; x = prep(Xtr[tr][b.numpy()])
        x = torch.where((torch.rand(len(b)) < .5)[:, None, None, None], x.flip(3), x)   # flip, train only
        loss = F.cross_entropy(m(x), yt[b], label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(b)
    pv = evaluate(m, Xtr[va]); acc = float((pv.argmax(1) == ytr[va]).mean())
    log.append(dict(epoch=ep + 1, train_loss=tl / len(tr), val_acc=acc, sec=time.time() - te)); print(log[-1], flush=True)
    if acc > best: best, bstate = acc, copy.deepcopy(m.state_dict())
    if time.time() - t0 > BUDGET_S: print("time budget reached, stopping"); break
train_sec = time.time() - t0; m.load_state_dict(bstate)
torch.save(dict(state=bstate, size=SIZE), MODELS / "resnet18_finetuned.pt")
probs = evaluate(m, Xte); mt, per, cmx = metrics(yte, probs.argmax(1), probs)
with torch.no_grad():
    one = []
    for i in range(100): x = prep(Xte[i:i + 1]); t = time.time(); m(x); one.append((time.time() - t) * 1000)   # includes preprocessing
mt.update(single_image_latency_p50_ms=float(np.percentile(one, 50)), single_image_latency_p95_ms=float(np.percentile(one, 95)),
          model_bytes=os.path.getsize(MODELS / "resnet18_finetuned.pt"), params=sum(p.numel() for p in m.parameters()),
          best_val_acc=best, train_seconds=train_sec, epochs_run=len(log), input_size=SIZE)
json.dump(dict(metrics=mt, log=log, note="Second look at the official test set; CNN champion was selected before this run."), open(OUT / "resnet18_results.json", "w"), indent=2)
per.to_csv(OUT / "resnet18_per_class.csv", index=False); print(json.dumps(mt, indent=1))
