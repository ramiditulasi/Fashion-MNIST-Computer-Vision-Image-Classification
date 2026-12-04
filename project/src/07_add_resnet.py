import json, warnings; warnings.filterwarnings("ignore")
import openpyxl, pandas as pd
from common import *
R = json.load(open(OUT/"resnet18_results.json"))["metrics"]; C = json.load(open(OUT/"final_test_results.json"))["metrics"]["cnn"]
pc = pd.read_csv(OUT/"resnet18_per_class.csv"); cn = pd.read_csv(OUT/"per_class_metrics.csv", index_col=[0,1]).loc["cnn"]
p = ROOT/"02_Fashion_MNIST_Project_Tracker_UPDATED.xlsx"; wb = openpyxl.load_workbook(p)
def add(sheet, row, r): [wb[sheet].cell(r, c, v) for c, v in enumerate(row, 1)]
add("Experiment Tracker", ["EXP-04", "ResNet18 transfer (ImageNet, 64x64, fine-tuned)", "train54k/val6k -> official test (2nd look)", round(R["accuracy"],4), round(R["macro_f1"],4), round(R["single_image_latency_p50_ms"],3), "Completed"], 5)
add("Model Evaluation", ["ResNet18 transfer", round(R["accuracy"],4), round(R["macro_f1"],4), round(R["weighted_f1"],4), "Second test look"], 5)
add("Model Comparison", ["ResNet18 transfer", round(R["macro_f1"],4), f'{R["single_image_latency_p50_ms"]:.2f} ms', "Higher accuracy, 14x slower, 78x larger"], 6)
add("Inference Benchmarks", ["resnet18", R["single_image_latency_p50_ms"], R["single_image_latency_p95_ms"], "CPU (single image, incl. preprocessing)"], 3)
add("Transfer Learning", ["ResNet18 (ImageNet)", f"Gray->3ch, 64x64, full fine-tune 4 epochs, AdamW 1e-3 OneCycle; val {R['best_val_acc']:.4f}", "Resize artifacts; CPU cost 10 min/epoch; not run on test until final"], 2)
add("Model Registry", ["resnet18-ft", "project/models/resnet18_finetuned.pt", sha256(MODELS/"resnet18_finetuned.pt"), "Not approved (champion remains CNN: size/latency)"], 3)
add("Training Performance", ["ResNet18 transfer", 597.5, "not measured", "Yes (seconds/epoch, avg)"], 4)
wb.save(p)
d = (pc.f1.values - cn.f1.values)
rows = "\n".join(f"| {n} | {a:.3f} | {b:.3f} |" for n, a, b in zip(CLASSES, cn.f1.values, pc.f1.values))
md = f"""

## 6. Transfer learning: ResNet18 vs CNN
ResNet18 with ImageNet weights (`resnet18-f37072fd.pth`, torchvision). Grayscale was replicated to 3 channels and resized 28→64 px, then all layers were fine-tuned for 4 epochs (AdamW, one-cycle LR 1e-3, horizontal flip, train only). Epoch choice used validation only. **Caveat:** the test set had already been used once for the CNN, so this is a second look at it; the CNN was chosen before this run and nothing was retuned afterwards.

| | CNN (champion) | ResNet18 transfer |
|---|---|---|
| Test accuracy | {C['accuracy']:.4f} | {R['accuracy']:.4f} |
| Macro F1 | {C['macro_f1']:.4f} | {R['macro_f1']:.4f} |
| Top-3 accuracy | {C['top3_accuracy']:.4f} | {R['top3_accuracy']:.4f} |
| Best validation accuracy | 0.9387 | {R['best_val_acc']:.4f} |
| Parameters | {C['params']:,} | {R['params']:,} |
| Checkpoint size | {C['model_bytes']/1e6:.2f} MB | {R['model_bytes']/1e6:.1f} MB |
| Single-image CPU latency p50 / p95 | {C['single_image_latency_p50_ms']:.2f} / {C['single_image_latency_p95_ms']:.2f} ms | {R['single_image_latency_p50_ms']:.2f} / {R['single_image_latency_p95_ms']:.2f} ms |
| Training time | about 15 min total (two configs, concurrent with other jobs) | {R['train_seconds']/60:.0f} min (4 epochs) |

Per-class F1 (CNN vs ResNet18):

| Class | CNN | ResNet18 |
|---|---|---|
{rows}

**Findings.** Transfer learning is about {100*(R['accuracy']-C['accuracy']):.1f} points more accurate than the small CNN (Shirt F1 {cn.f1.values[6]:.3f} → {pc.f1.values[6]:.3f}), at roughly {R['single_image_latency_p50_ms']/C['single_image_latency_p50_ms']:.0f}x the latency, {R['model_bytes']/C['model_bytes']:.0f}x the file size and much longer training. ResNet18 accuracy is likely still rising at epoch 4 (val 0.900→0.929→0.947→0.954); more epochs were not tried. Both runs are single-seed, so a gap of this size is suggestive but not confirmed against seed variance. The CNN remains the deployed model in the API: if accuracy matters more than size and latency, ResNet18 is the better choice, but it is not wired into the API. Upscaling to 64 px adds compute without adding information.
"""
open(ROOT/"project"/"REPORT.md", "a").write(md); print(md[:1800])
