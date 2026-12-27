# Machine Learning & Deep Learning Projects

End-to-end ML and deep learning projects, each in a single documented notebook: data exploration, baselines, models, evaluation and takeaways.
Every model is compared against a simple baseline, and all numbers below come from the saved notebook outputs.

| # | Project | Task | Key result |
|---|---|---|---|
| 01 | [California Housing Price Prediction](01_california_housing/california_housing.ipynb) | Regression | Random Forest R² = 0.805, RMSE 32% lower than Linear Regression |
| 02 | [CIFAR-10 Image Classifier (CNN)](02_cifar10_cnn/cifar10_cnn.ipynb) | Image classification | CNN 86.8% test accuracy vs 48.7% for a fully connected ANN, with 3× fewer parameters |
| 04 | [Real-Time Object Detection on Video (YOLOv8)](04_yolo_object_detection/yolo_object_detection.ipynb) | Object detection | Test mAP@0.5 = 0.965 on 4 wildlife classes, 42 FPS video processing |

More projects (an LSTM weather forecaster) will be added here.

---

## 01 · California Housing Price Prediction

Predicts the median house value of California census districts from 8 features, comparing a mean baseline, Linear Regression, a Random Forest and a feed-forward neural network (Keras).

| Model | RMSE ($100k) | MAE ($100k) | R² |
|---|---|---|---|
| Baseline (mean) | 1.145 | 0.905 | 0.000 |
| Linear Regression | 0.747 | 0.535 | 0.575 |
| **Random Forest** | **0.506** | **0.328** | **0.805** |
| ANN (Keras) | 0.532 | 0.359 | 0.784 |

The Random Forest wins because house prices depend on location and income in non-linear ways that a straight-line model can't capture.

**Stack:** Scikit-learn · TensorFlow/Keras · Pandas · Matplotlib

---

## 02 · CIFAR-10 Image Classifier (CNN)

Classifies 32×32 colour images into 10 classes (airplane, car, bird, cat, deer, dog, frog, horse, ship, truck), and shows why convolutions beat a plain fully connected network on images.

| Model | Test accuracy | Parameters |
|---|---|---|
| Fully connected ANN (baseline) | 48.7% | 1,707,274 |
| **CNN** | **86.8%** | **552,426** |

**CNN design:** three convolutional blocks (32 → 64 → 128 filters) with batch normalisation, max pooling and dropout, plus on-the-fly data augmentation (random flips, shifts and zooms). It reaches much higher accuracy with about a third of the ANN's parameters, because the same small filters are reused across the whole image.

**Where it goes wrong:** most mistakes are between look-alike animals, mainly dog ↔ cat (195 test images between them). The model also over-predicts *frog* (frog recall 0.96 but precision 0.76). Vehicles are rarely confused with animals.

| Training curves | Confusion matrix |
|---|---|
| ![curves](02_cifar10_cnn/figures/training_curves.png) | ![confusion](02_cifar10_cnn/figures/confusion_matrix.png) |

**Stack:** TensorFlow/Keras · Scikit-learn · NumPy · Matplotlib

---

## 04 · Real-Time Object Detection on Video (YOLOv8)

Fine-tunes a pretrained **YOLOv8n** detector on the African Wildlife dataset (buffalo, elephant, rhino, zebra), runs it frame by frame on video with **OpenCV** to draw boxes and count animals, then exports it to **ONNX** and benchmarks CPU speed.

**Why fine-tune?** The pretrained COCO model knows elephants and zebras, but has no class for buffalo or rhino, so it misses them or mislabels them.

| Before: pretrained COCO model | After: fine-tuned model |
|---|---|
| ![pretrained](04_yolo_object_detection/figures/pretrained_coco_predictions.png) | ![finetuned](04_yolo_object_detection/figures/finetuned_predictions.png) |

**Test results** (216 held-out images, 30 epochs on an Apple M4):

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| Buffalo | 0.955 | 0.917 | 0.954 | 0.834 |
| Elephant | 0.989 | 0.890 | 0.987 | 0.815 |
| Rhino | 0.984 | 0.986 | 0.997 | 0.889 |
| Zebra | 0.922 | 0.873 | 0.921 | 0.728 |
| **All** | **0.963** | **0.916** | **0.965** | **0.817** |

**Video pipeline:** 300 frames processed at **41.8 FPS** (Apple M4 GPU), with live per-class counts drawn on each frame and logged.

**ONNX export and CPU benchmark:**

| | CPU speed | Test mAP@0.5 |
|---|---|---|
| PyTorch | 13.1 FPS | 0.965 |
| ONNX Runtime | 8.6 FPS | 0.962 |

The ONNX model keeps the accuracy (0.962 vs 0.965) and runs without PyTorch installed, which is what makes it portable to other machines.
On this Apple M4 CPU, though, it was **slower** than PyTorch, which uses Apple's optimised math libraries. On x86 servers, or with INT8 quantisation, ONNX Runtime is usually the faster option, so speed has to be measured on the target hardware.

**Stack:** Ultralytics YOLOv8 · OpenCV · ONNX · ONNX Runtime · Pandas · Matplotlib

---

## Run a notebook

```bash
cd 04_yolo_object_detection        # or any other project folder
pip install -r requirements.txt
jupyter notebook
```

Datasets download automatically on the first run.
