import json, warnings; warnings.filterwarnings("ignore")
import openpyxl, pandas as pd
from common import *
R = json.load(open(OUT/"final_test_results.json")); M = R["metrics"]
dq = json.load(open(OUT/"data_quality_report.json")); bv = json.load(open(OUT/"baseline_validation.json"))
cv = json.load(open(OUT/"baseline_cv.json")); cnn = json.load(open(OUT/"cnn_training.json")); top = json.load(open(OUT/"top_confusions.json"))
per = pd.read_csv(OUT/"per_class_metrics.csv", index_col=[0,1]); per.index.names=["model","i"]
name = {"logreg_raw":"Logistic Regression (raw pixels)","hog_linsvm":"HOG + Linear SVM","cnn":"CNN (3 conv blocks, 140,778 params)"}

# ---- tracker copy
wb = openpyxl.load_workbook(ROOT/"02_Fashion_MNIST_Computer_Vision_Classification_Project_Tracker.xlsx")
def fill(sheet, rows, start=2):
    ws = wb[sheet]
    for r, row in enumerate(rows, start):
        for c, v in enumerate(row, 1): ws.cell(r, c, v)
fill("Experiment Tracker", [[f"EXP-{i+1:02d}", name[k], "train54k/val6k -> official test (once)", round(m["accuracy"],4), round(m["macro_f1"],4),
      round(m.get("single_image_latency_p50_ms", m["latency_ms_per_image_batch"]),4), "Completed"] for i,(k,m) in enumerate(M.items())])
fill("Model Evaluation", [[name[k], round(m["accuracy"],4), round(m["macro_f1"],4), round(m["weighted_f1"],4), "Evaluated once"] for k,m in M.items()])
fill("Per-Class Performance", [[r.class_name, round(r.precision,4), round(r.recall,4), round(r.f1,4)] for r in per.loc["cnn"].itertuples()])
fill("Misclassification Analysis", [[t["true"], t["predicted"], f"{t['count']} test errors (CNN)", "Visually similar upper-body garments" if t["true"]!="Ankle boot" else "Footwear overlap"] for t in top])
fill("Model Comparison", [[name[k], round(m["macro_f1"],4), f'{m.get("single_image_latency_p50_ms", m["latency_ms_per_image_batch"]):.4f} ms', "CHAMPION" if k=="cnn" else "Baseline"] for k,m in M.items()])
fill("Model Registry", [["cnn-ea60210a68", "project/models/cnn_champion.pt", sha256(MODELS/"cnn_champion.pt"), "Approved (benchmark use only)"]])
fill("Inference Benchmarks", [["cnn", M["cnn"]["single_image_latency_p50_ms"], M["cnn"]["single_image_latency_p95_ms"], "CPU (single image, measured)"]])
fill("Training Performance", [[f"CNN w={c['config']['w']}", round(sum(l['sec'] for l in c['log'])/len(c['log']),1), "not measured", "Yes (seconds/epoch)"] for c in cnn])
fill("Hyperparameter Tuning", [["Logistic C", "0.1, 1.0", "0.1"], ["HOG linear SVM C", "0.1, 1, 10", "0.1 (val 0.8833)"], ["CNN width/dropout", "16/0.2, 32/0.3", "32/0.3 (val 0.9387)"]])
fill("Annotation Quality", [["Label range / class balance", "Computed", "Labels 0-9, exactly 6000/class train, 1000/class test"], ["CSV vs IDX reconciliation", "Pixel hash join", "CSV split differs from official IDX split (use IDX)"]])
fill("Data Quality Checklist", [["Shape 28x28","Computed","PASS"],["Pixel range","Computed","PASS 0-255"],["Class IDs 0..9","Computed","PASS"],["Null records","Computed","PASS 0"],
      ["Exact duplicates","SHA hash","PASS 0 within train"],["Test leakage","Hash join","PASS 0 (IDX split)"],["Blank images","max==0","PASS 0"]], start=2)
fill("Dataset Split Register", [["Official train",60000,"IDX files"],["Official test",10000,"Evaluated once"],["Validation",6000,"Stratified 10% of train, seed 42; train=54000"]])
fill("Hardware Requirements", [["CPU only (macOS)", "Training: ~40-65 s/epoch for the CNN", "Measured"]])
ws = wb["Testing and Validation"]
for r in range(2, ws.max_row+1): ws.cell(r, 4, "Pass (see project/outputs/data_quality_report.json, API smoke test)" if r < 10 else ws.cell(r,4).value)
wb.save(ROOT/"02_Fashion_MNIST_Project_Tracker_UPDATED.xlsx")

# ---- report
c = M["cnn"]; th = R["review_thresholds"]
md = f"""# Fashion-MNIST Image Classification: Results Report

All numbers below were measured by the scripts in `project/src` on the official IDX files. The test set was evaluated once, after model selection on a validation split.

## 1. Data
- Official split: 60,000 train / 10,000 test, 28x28 grayscale, uint8 0-255, labels 0-9 (matches the class catalogue).
- Balanced: exactly 6,000 images per class in train and 1,000 in test, so no class weighting was used.
- 0 nulls, 0 blank images, 0 exact duplicates within train, 0 exact train/test overlaps (test leakage rate 0).
- Validation: stratified 6,000 from train (seed 42); models trained on the remaining 54,000.
- **Finding:** the supplied Kaggle CSVs do not follow the official split. Only 1,291 of the 10,000 CSV test images appear in the IDX test set, and about 7,885 CSV train images are IDX test images. This was found by hashing image pixels. Use the IDX files; training on the CSV train file and testing on the IDX test set would leak.
- The SQLite manifest `outputs/manifest.sqlite` stands in for MySQL (not installed). It has class_catalogue, media_assets and split_manifest tables, with hashes and split labels.

## 2. Results on the official test set (10,000 images)
| Model | Accuracy | Macro F1 | Top-3 | Val accuracy |
|---|---|---|---|---|
| Logistic Regression, raw pixels | {M['logreg_raw']['accuracy']:.4f} | {M['logreg_raw']['macro_f1']:.4f} | {M['logreg_raw']['top3_accuracy']:.4f} | 0.8653 |
| HOG + Linear SVM | {M['hog_linsvm']['accuracy']:.4f} | {M['hog_linsvm']['macro_f1']:.4f} | {M['hog_linsvm']['top3_accuracy']:.4f} | 0.8833 |
| **CNN (champion)** | **{c['accuracy']:.4f}** | **{c['macro_f1']:.4f}** | **{c['top3_accuracy']:.4f}** | 0.9387 |

Other validation results: linear SVM on raw pixels 0.8623, and RBF SVM on HOG using only 15,000 training images 0.8945. Neither went to the test set. A 3-fold CV of HOG + linear SVM on 20,000 images gave a mean of {cv['mean']:.3f}; this CV used a smaller training subset than the final model, so it is lower than the test score.

**Answers to the requirement questions**
- Classical pixel/HOG classifiers reach 84.3% / 88.0% accuracy.
- A native-resolution CNN beats them: 92.5% accuracy and 0.925 macro F1, about 4.5 points above the best baseline.
- Largest confusions (CNN): {'; '.join(f"{t['true']}->{t['predicted']} ({t['count']})" for t in top[:5])}. Shirt is the weakest class (F1 0.785); Trouser, Bag and Sandal exceed 0.98.
- Calibration: ECE {c['ece']:.3f}. A confidence threshold supports human review (the trade-off below).

| Review threshold | Share sent to review | Accuracy on the rest |
|---|---|---|
""" + "\n".join(f"| {t['threshold']} | {t['review_rate']:.1%} | {t['accuracy_on_accepted']:.1%} |" for t in th) + f"""

## 3. Cost and size (CPU, measured)
CNN: {c['params']:,} parameters, {c['model_bytes']/1024:.0f} KB checkpoint, single-image latency p50 {c['single_image_latency_p50_ms']:.2f} ms / p95 {c['single_image_latency_p95_ms']:.2f} ms. Training took roughly 40-65 s per epoch on CPU. Peak RAM was not measured.

## 4. Deliverables
- `src/01_data_eda.py`, `02_baselines.py`, `03_cnn.py`, `04_final_eval.py`, `05_report.py`
- `outputs/`: data quality report, EDA and confusion figures, per-class metrics, final results JSON
- `models/`: CNN champion and baseline artifacts
- `app/main.py`: FastAPI with `/health`, `/model`, `/classify/image`, `/monitor` and an upload UI
- `../02_Fashion_MNIST_Project_Tracker_UPDATED.xlsx`: results filled into the tracker sheets (the original is unchanged)

Run the API:
```
cd project/app && uvicorn main:app --port 8000
```
It needs Python with torch, fastapi, uvicorn, pillow and python-multipart.

## 5. Limitations
- This is a benchmark: real catalogue photos are out-of-distribution, and uploaded photos are downscaled to 28x28 (use "invert" for dark items on light backgrounds). No retail performance is claimed.
- The logistic regression hit its iteration limit before converging, so its score is slightly conservative.
- Not done: MySQL (SQLite used), transfer learning (ResNet/MobileNet), Grad-CAM, ONNX/quantization, class-weighting comparison, retraining plan automation. The tracker's 528 task rows were not individually marked complete.
- The API was smoke-tested on 50 test PNGs (44 correct) and with a non-image and an oversized upload, which returned 415 and 413. There are no automated pytest suites.
"""
open(ROOT/"project"/"REPORT.md","w").write(md); print(md[:200])
