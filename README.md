# Fashion-MNIST Computer Vision Image Classification

Baselines (logistic regression, HOG + SVM), a small CNN and ResNet18 transfer learning on Fashion-MNIST, with a FastAPI + web UI.
Results and methodology: [project/REPORT.md](project/REPORT.md).

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Logistic regression (pixels) | 84.3% | 0.842 |
| HOG + linear SVM | 88.0% | 0.880 |
| CNN (default in API) | 92.5% | 0.925 |
| ResNet18 transfer | 94.8% | 0.948 |

## Setup
The dataset is not in this repo. Download it from <https://www.kaggle.com/datasets/zalando-research/fashionmnist> and unzip into `archive/` (the IDX files are the official split; the Kaggle CSVs are not, see the report).
The ImageNet ResNet18 weights (`resnet18-f37072fd.pth`) from download.pytorch.org must be placed in `project/models/pretrained/` to retrain ResNet18.

```
python3 -m venv .venv && .venv/bin/pip install -r project/requirements.txt
cd project/src && python 01_data_eda.py   # then 02, 03, 04, 06, 05/07
project/run_api.sh                         # UI at http://localhost:8765
```
Trained models are included, so the API runs without retraining. Sample test images are in `project/samples/`.
