# Fashion-MNIST Image Classification: Results Report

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
| Logistic Regression, raw pixels | 0.8431 | 0.8422 | 0.9810 | 0.8653 |
| HOG + Linear SVM | 0.8803 | 0.8797 | 0.9851 | 0.8833 |
| **CNN (champion)** | **0.9249** | **0.9250** | **0.9930** | 0.9387 |

Other validation results: linear SVM on raw pixels 0.8623, and RBF SVM on HOG using only 15,000 training images 0.8945. Neither went to the test set. A 3-fold CV of HOG + linear SVM on 20,000 images gave a mean of 0.848; this CV used a smaller training subset than the final model, so it is lower than the test score.

**Answers to the requirement questions**
- Classical pixel/HOG classifiers reach 84.3% / 88.0% accuracy.
- A native-resolution CNN beats them: 92.5% accuracy and 0.925 macro F1, about 4.5 points above the best baseline.
- Largest confusions (CNN): Shirt->T-shirt/top (86); T-shirt/top->Shirt (82); Shirt->Coat (59); Pullover->Shirt (47); Coat->Shirt (47). Shirt is the weakest class (F1 0.785); Trouser, Bag and Sandal exceed 0.98.
- Calibration: ECE 0.044. A confidence threshold supports human review (the trade-off below).

| Review threshold | Share sent to review | Accuracy on the rest |
|---|---|---|
| 0.5 | 4.3% | 94.4% |
| 0.6 | 8.9% | 95.9% |
| 0.7 | 13.7% | 97.4% |
| 0.8 | 20.2% | 98.4% |
| 0.9 | 32.5% | 99.6% |
| 0.95 | 47.6% | 99.8% |

## 3. Cost and size (CPU, measured)
CNN: 140,778 parameters, 565 KB checkpoint, single-image latency p50 0.43 ms / p95 0.46 ms. Training took roughly 40-65 s per epoch on CPU. Peak RAM was not measured.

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


## 6. Transfer learning: ResNet18 vs CNN
ResNet18 with ImageNet weights (`resnet18-f37072fd.pth`, torchvision). Grayscale was replicated to 3 channels and resized 28→64 px, then all layers were fine-tuned for 4 epochs (AdamW, one-cycle LR 1e-3, horizontal flip, train only). Epoch choice used validation only. **Caveat:** the test set had already been used once for the CNN, so this is a second look at it; the CNN was chosen before this run and nothing was retuned afterwards.

| | CNN (champion) | ResNet18 transfer |
|---|---|---|
| Test accuracy | 0.9249 | 0.9483 |
| Macro F1 | 0.9250 | 0.9481 |
| Top-3 accuracy | 0.9930 | 0.9966 |
| Best validation accuracy | 0.9387 | 0.9537 |
| Parameters | 140,778 | 11,181,642 |
| Checkpoint size | 0.58 MB | 44.8 MB |
| Single-image CPU latency p50 / p95 | 0.43 / 0.46 ms | 3.24 / 3.45 ms |
| Training time | 11.9 min (champion config, 12 epochs; ran alongside other jobs) | 40 min (4 epochs) |

Per-class F1 (CNN vs ResNet18):

| Class | CNN | ResNet18 |
|---|---|---|
| T-shirt/top | 0.881 | 0.904 |
| Trouser | 0.984 | 0.996 |
| Pullover | 0.897 | 0.927 |
| Dress | 0.917 | 0.953 |
| Coat | 0.890 | 0.927 |
| Sandal | 0.981 | 0.989 |
| Shirt | 0.785 | 0.839 |
| Sneaker | 0.962 | 0.975 |
| Bag | 0.987 | 0.995 |
| Ankle boot | 0.966 | 0.977 |

**Findings.** Transfer learning is about 2.3 points more accurate than the small CNN (Shirt F1 0.785 → 0.839), at roughly 8x the latency, 78x the file size and much longer training. ResNet18 accuracy is likely still rising at epoch 4 (val 0.900→0.929→0.947→0.954); more epochs were not tried. Both runs are single-seed, so a gap of this size is suggestive but not confirmed against seed variance. The CNN remains the deployed model in the API: if accuracy matters more than size and latency, ResNet18 is the better choice, but it is not wired into the API. Upscaling to 64 px adds compute without adding information.
