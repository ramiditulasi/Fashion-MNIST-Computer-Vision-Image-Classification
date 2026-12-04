"""FastAPI service: GET /health, GET /model, POST /classify/image, plus a simple UI at /."""
import io, time, json, hashlib, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
sys.path.insert(0, str(Path(__file__).parent))
from cnn_model import Net

CKPT = Path(__file__).resolve().parents[1] / "models" / "cnn_champion.pt"
MAX_BYTES, MAX_PIXELS = 2_000_000, 4096 * 4096
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
ck = torch.load(CKPT, weights_only=False)           # trusted local artifact only
net = Net(ck["config"]["w"], ck["config"]["p"]); net.load_state_dict(ck["state"]); net.eval()
VERSION = "cnn-" + hashlib.sha256(CKPT.read_bytes()).hexdigest()[:10]
RCKPT = CKPT.parent / "resnet18_finetuned.pt"
rk = torch.load(RCKPT, weights_only=False)           # trusted local artifact only
resnet = torchvision.models.resnet18(); resnet.fc = nn.Linear(512, 10); resnet.load_state_dict(rk["state"]); resnet.eval()
RVERSION = "resnet18-" + hashlib.sha256(RCKPT.read_bytes()).hexdigest()[:10]
IM_M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); IM_S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MODELS = {"cnn": (net, VERSION), "resnet18": (resnet, RVERSION)}
app = FastAPI(title="Fashion-MNIST classifier", version=VERSION)
stats = dict(requests=0, errors=0, lat=[], pred_counts=[0] * 10)

def preprocess(img: Image.Image, invert: bool):
    g = ImageOps.exif_transpose(img).convert("L")
    if invert: g = ImageOps.invert(g)
    g = ImageOps.contain(g, (28, 28), Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0); canvas.paste(g, ((28 - g.width) // 2, (28 - g.height) // 2))
    a = np.asarray(canvas, dtype=np.float32) / 255
    return a, float(a.mean())

def to_input(a, which):
    if which == "cnn":
        return torch.tensor((a - ck["mean"]) / ck["std"]).view(1, 1, 28, 28)
    x = F.interpolate(torch.tensor(a).view(1, 1, 28, 28), size=rk["size"], mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    return (x - IM_M) / IM_S

@app.get("/health")
def health(): return dict(status="ok", model_loaded=True, version=VERSION)

@app.get("/model")
def model(): return dict(version=VERSION, default="cnn", available={"cnn": VERSION, "resnet18": RVERSION}, classes=ck["classes"], input="28x28 grayscale", config=ck["config"])

@app.get("/monitor")
def monitor():
    l = stats["lat"]
    return dict(requests=stats["requests"], errors=stats["errors"], prediction_distribution=dict(zip(ck["classes"], stats["pred_counts"])),
                latency_p50_ms=float(np.percentile(l, 50)) if l else None, latency_p95_ms=float(np.percentile(l, 95)) if l else None)

@app.post("/classify/image")
async def classify(file: UploadFile = File(...), invert: bool = False, review_threshold: float = 0.7, model: str = "cnn"):
    stats["requests"] += 1
    try:
        if model not in MODELS: raise HTTPException(422, "model must be 'cnn' or 'resnet18'.")
        net_, ver = MODELS[model]
        raw = await file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES: raise HTTPException(413, "File too large (max 2 MB).")
        try:
            img = Image.open(io.BytesIO(raw)); img.verify(); img = Image.open(io.BytesIO(raw))  # decode-based validation, not extension
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
            raise HTTPException(415, "Unsupported or corrupt image. Upload a PNG or JPEG.")
        if img.format not in ("PNG", "JPEG"): raise HTTPException(415, "Only PNG or JPEG accepted.")
        a, brightness = preprocess(img, invert); x = to_input(a, model)
        t = time.time()
        with torch.no_grad(): p = torch.softmax(net_(x), 1)[0].numpy()
        ms = (time.time() - t) * 1000
        top = np.argsort(p)[::-1][:3]
        stats["lat"].append(ms); stats["pred_counts"][int(top[0])] += 1
        return dict(label=ck["classes"][top[0]], confidence=float(p[top[0]]), needs_review=bool(p[top[0]] < review_threshold),
                    top3=[dict(label=ck["classes"][i], score=float(p[i])) for i in top], model=model, model_version=ver,
                    latency_ms=round(ms, 2), input_brightness=round(brightness, 3),
                    note="Trained on 28x28 benchmark thumbnails; real catalogue photos are out-of-distribution.")
    except HTTPException:
        stats["errors"] += 1; raise

UI = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Fashion classifier</title>
<style>body{font:16px system-ui;max-width:560px;margin:2rem auto;padding:0 1rem}button{padding:.5rem 1rem;margin-right:.5rem}
img{image-rendering:pixelated;width:140px;height:140px;border:1px solid #888;background:#000}.bar{background:#4a7;height:10px}#err{color:#b00}</style>
<h1>Fashion category classifier</h1><label>Choose an image (PNG/JPEG, light item on dark background works best)<br>
<input type=file id=f accept="image/png,image/jpeg"></label><p><label>Model <select id=mdl><option value=cnn>CNN (fast, 92.5%)</option><option value=resnet18>ResNet18 transfer (slower, 94.8%)</option></select></label></p><p><label><input type=checkbox id=inv> Invert (dark item on light background)</label></p>
<img id=pv alt="preview" hidden><p><button id=go>Classify</button><button id=clr>Clear</button></p><p id=err role=alert></p><div id=out aria-live=polite></div>
<script>const $=i=>document.getElementById(i);
$('f').onchange=e=>{const f=e.target.files[0];if(f){$('pv').src=URL.createObjectURL(f);$('pv').hidden=false}};
$('clr').onclick=()=>{$('f').value='';$('pv').hidden=true;$('out').innerHTML='';$('err').textContent=''};
$('go').onclick=async()=>{$('err').textContent='';const f=$('f').files[0];if(!f){$('err').textContent='Please choose an image first.';return}
const fd=new FormData();fd.append('file',f);const r=await fetch('/classify/image?model='+$('mdl').value+'&invert='+$('inv').checked,{method:'POST',body:fd});const j=await r.json();
if(!r.ok){$('err').textContent=j.detail||'Error';return}
$('out').innerHTML='<h2></h2>'+j.top3.map(t=>`<div>${t.label} ${(t.score*100).toFixed(1)}%<div class=bar style="width:${t.score*100}%"></div></div>`).join('')+
`<p>Model ${j.model_version} · ${j.latency_ms} ms</p>`+(j.needs_review?'<p><b>Low confidence: send to human review.</b></p>':'')+`<small>${j.note}</small>`;
$('out').querySelector('h2').textContent=j.label+' ('+(j.confidence*100).toFixed(1)+'%)'};</script>"""
@app.get("/", response_class=HTMLResponse)
def ui(): return UI
