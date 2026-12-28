# 🧠 My Machine Learning Journey

> This repository is not a polished project. It is a log — a record of every concept I picked up, every model I built, and every mistake I made while learning machine learning from scratch.

If you're here expecting clean, production-ready code, this isn't it. But if you're someone who's also learning, or someone curious about what a real learning path looks like — messy, incremental, and honest — then you're in the right place.

---

## 📖 What this repo is

Every folder and file here represents a step in my learning. Some notebooks are clean and complete. Some are half-finished. A few have bugs I didn't catch until later. I've left them as they are, because fixing them retroactively would erase the point — this is what learning actually looks like.

The topics roughly follow the order I learned them in, starting from basic statistics and visualization, moving through classical ML algorithms, and eventually reaching deep learning with PyTorch.

---

## 🗺️ The Path

### 📊 Statistics & Visualization
Where it all started — understanding data before trying to model it.

| File | What I learned |
|---|---|
| [Normal Distribution.py](Data%20Analysis/Normal%20Distribution.py) | Generating and visualizing normal distributions with NumPy and Seaborn |
| [HeatMap.py](Data%20Analysis/HeatMap.py) | First attempt at heatmaps using Matplotlib (has a bug — `imshow` expects 2D, not 1D) |
| [Blood Pressure Hypothesis.py](Regression/Blood%20Pressure%20Hypothesis.py) | Paired t-test for hypothesis testing; also manually computed the t-statistic to verify |

---

### 🔍 Exploratory Data Analysis
Learning to understand a dataset before touching any model.

| File | Dataset | What I practiced |
|---|---|---|
| [EDA.ipynb](Data%20Analysis/EDA.ipynb) | WineQT (1143 rows, 13 features) | `.info()`, `.describe()`, correlation heatmap |

---

### 📈 Regression
My first real models — predicting continuous values.

| File | Dataset | Algorithm | Notes |
|---|---|---|---|
| [Linear Regression.ipynb](Regression/Linear%20Regression.ipynb) | Test1.csv (Age → Salary) | Linear Regression | R² came out negative — learned why single-feature models fail |
| [Price Pridiction.ipynb](Regression/Price%20Pridiction.ipynb) | Book1.csv | Linear Regression | Multi-feature prediction with ₹ formatting on plots |
| [Rainfall Predictioln.ipynb](Logistic%20Reg/Rainfall%20Predictioln.ipynb) | Weather dataset (1664 rows) | Linear Regression | 4 features, MSE + R² evaluation, residual plot |
| [Box Office Revenue.ipynb](Project/Box%20Office%20Revenue.ipynb) | Box office dataset | XGBoost | Most complex regression project — full preprocessing, genre text encoding, train/val/test split |

**Regression diagnostics I explored:**

| File | What I learned |
|---|---|
| [Multicollinearity_Test.ipynb](Regression/Multicollinearity_Test.ipynb) | VIF analysis — found Height and Weight both exceed VIF > 10 |
| [Regularization Techniques.ipynb](Regression/Regularization%20Techniques.ipynb) | Lasso (L1), Ridge (L2), and Elastic Net to combat overfitting |

---

### 🏷️ Classification
The bulk of my classical ML work — binary and multi-class problems.

| File | Dataset | Algorithm | Accuracy |
|---|---|---|---|
| [Logistic Regressions.ipynb](Logistic%20Reg/Logistic%20Regressions.ipynb) | Breast Cancer (Binomial) | Logistic Regression | 95.61% |
| [Logistic Regressions.ipynb](Logistic%20Reg/Logistic%20Regressions.ipynb) | Digits (Multinomial) | Logistic Regression | 96.66% |
| [Gaussian NBC.ipynb](NBC/Gaussian%20NBC.ipynb) | Iris | Gaussian Naïve Bayes | 97.78% |
| [MNB.ipynb](NBC/MNB.ipynb) | Hand-crafted spam (10 samples) | Multinomial NB | 66.67% (tiny dataset, expected) |
| [Text Classisfication.ipynb](NBC/Text%20Classisfication.ipynb) | Synthetic text data | Multinomial NB | Topic classification (Technology, etc.) |
| [Random Forest.ipynb](Ensemble/Random%20Forest.ipynb) | Titanic | Random Forest (100 trees) | — |
| [Heart Disease Prediction.ipynb](Logistic%20Reg/Heart%20Disease%20Prediction.ipynb) | Framingham CHD dataset | Logistic Regression | — |
| [Heart Disease Prediction.ipynb](Project/Heart%20Disease%20Prediction.ipynb) | Heart prediction dataset | Random Forest | — |
| [POST and PRE Pruning DT.ipynb](Decision%20Tree/POST%20and%20PRE%20Pruning%20DT.ipynb) | Iris | Decision Tree | ❌ Not completed |
| [Credit Card Fraud Detection.ipynb](Project/Credit%20Card%20Fraud%20Detection.ipynb) | 284,807 transactions | Random Forest | ❌ Model too large to run to completion |
| [Customer Default Prediction.ipynb](Project/Customer%20Default%20Prediction.ipynb) | Loan dataset (32,586 rows) | AdaBoost | Best preprocessing pipeline I wrote |

**Model evaluation practice:**

| File | What I learned |
|---|---|
| [Confusion Matrix Implementation.ipynb](Regression/Confusion%20Matrix%20Implementation.ipynb) | Confusion matrix, classification report, `ConfusionMatrixDisplay` |

---

### ⏳ Time Series
A detour into sequential data.

| File | Dataset | What I practiced |
|---|---|---|
| [time_series_analysis.py](Data%20Analysis/time_series_analysis.py) | Stock price data | Line plots, ACF, ADF stationarity test, differencing, rolling moving average |

---

### 🤖 Deep Learning (PyTorch)
The most recent and ongoing part of the journey.

| File | What I built |
|---|---|
| [PyTorch.ipynb](DL/PyTorch.ipynb) | Tensor basics, autograd/backpropagation on 4 functions, full ANN for diabetes prediction |
| [ANN_model.pt](DL/ANN_model.pt) | Saved model from the ANN above (input: 8 → hidden: 20 → hidden: 20 → output: 2) |
| [MLP.ipynb](MLP/MLP.ipynb) | Full MLP pipeline on MNIST — data loading, custom model, training loop, evaluation, and loss/accuracy curves ✅ |
| [CNN.ipynb](DL/CNN.ipynb) | CNN on CIFAR-10 with convolution, pooling and a fully connected classifier |
| [Rnn.ipynb](DL/Rnn.ipynb) | Recurrent network for IMDb sentiment classification |
| [LSTM..ipynb](DL/LSTM..ipynb) | LSTM sequence forecasting on a synthetic sine wave |
| [Transfer_Learning.ipynb](DL/Transfer_Learning.ipynb) | MobileNetV2 transfer learning on resized MNIST images |
| [Fine-Tuning BERT Model for Sentiment Analysis using Transfer Learning.ipynb](DL/Fine-Tuning%20BERT%20Model%20for%20Sentiment%20Analysis%20using%20Transfer%20Learning.ipynb) | BERT sentiment-classification fine-tuning exercise with example texts |

---

#### MLP MNIST — details

Added in commit `323a642`. A complete feedforward network trained on MNIST running on GPU (CUDA).

Architecture — `MLP`:
```
Input: 1 × 28 × 28  →  Flatten: 784
→ Linear(784, 128) + ReLU
→ Linear(128, 64)  + ReLU
→ Linear(64, 10)
```

Training config: 10 epochs · batch size 64 · Adam (lr=0.001) · CrossEntropyLoss

Includes: training/test loss & accuracy tracking per epoch, sample prediction visualization (2×5 grid of MNIST digits with true vs predicted labels).

---

#### CNN MNIST — historical assignment notes

The original MNIST CNN assignment notebook is not in the current repository tree. The architecture and results below are retained as historical notes, not a runnable or independently verified result in this checkout. The linked `DL/CNN.ipynb` instead uses CIFAR-10.

Architecture — `MNISTCNN`:
```
Input: 1 × 28 × 28
→ Conv2d(1, 32, 3) + BatchNorm + ReLU + MaxPool   →  32 × 14 × 14
→ Conv2d(32, 64, 3) + BatchNorm + ReLU + MaxPool  →  64 × 7 × 7
→ Flatten → Linear(3136, 128) + ReLU + Dropout(0.3)
→ Linear(128, 10)
Total parameters: 421,834
```

Training config: 8 epochs · batch size 128 · Adam (lr=0.001) · CrossEntropyLoss · best-checkpoint saving

Results on 10,000 test images:

| Metric | Value |
|---|---|
| Overall test accuracy | **99.10%** |
| Overall error rate | 0.90% |
| Best validation accuracy | 98.98% |
| Hardest digit | 6 (2.19% error rate, 21 mistakes) |
| Most common confusion | 2 → 7 (7 images) |

Per-digit error rates:

| Digit | Test Images | Misclassified | Error Rate |
|---|---|---|---|
| 0 | 980 | 5 | 0.51% |
| 1 | 1135 | 2 | 0.18% |
| 2 | 1032 | 10 | 0.97% |
| 3 | 1010 | 5 | 0.50% |
| 4 | 982 | 3 | 0.31% |
| 5 | 892 | 4 | 0.45% |
| 6 | 958 | 21 | **2.19%** |
| 7 | 1028 | 6 | 0.58% |
| 8 | 974 | 14 | 1.44% |
| 9 | 1009 | 20 | 1.98% |

Also includes: training/validation loss & accuracy curves, confusion matrix heatmap, top-10 confusion pairs table, 3 misclassified image visualizations with written analysis, and saved outputs (`mnist_cnn_best.pt`, `mnist_per_digit_error_rates.csv`, `mnist_confusion_matrix.npy`).

---

## 📦 Datasets used

Most datasets are local and not included in this repo. The links above open the original learning files; inspect their imports and dataset loading cells before running. Several still use absolute local Windows paths, which need to point to your copy of the dataset. The current notebooks that use Torchvision can download their datasets; pretrained model exercises may need network access. They include:

- WineQT (wine quality)
- PIMA Indians Diabetes
- Titanic survival
- Framingham Heart Study (CHD risk)
- Breast Cancer Wisconsin
- Scikit-learn built-ins: Iris, Digits
- Stock price data
- Weather/rainfall data
- Box office revenue
- Credit card fraud (Kaggle)
- Loan default dataset
- BMI dataset
- MNIST handwritten digits and CIFAR-10 (downloaded via torchvision)
- IMDb sentiment data (local CSV for the RNN exercise)

---

## 🛠️ Stack

```
Python 3.11
NumPy · Pandas · Matplotlib · Seaborn
Scikit-learn · Statsmodels · SciPy · XGBoost
PyTorch 2.14 (CUDA)
Jupyter Notebook
```

---

## 🪲 Known bugs and incomplete files

I'm keeping these here on purpose — they're part of the learning record.

| File | Issue |
|---|---|
| [HeatMap.py](Data%20Analysis/HeatMap.py) | `plt.imshow()` on a 1D Series — should use `sns.heatmap()` |
| [Linear Regression.ipynb](Regression/Linear%20Regression.ipynb) | R² = -0.22 (Age is too weak a predictor for Salary alone) |
| [Regularization Techniques.ipynb](Regression/Regularization%20Techniques.ipynb) | Elastic Net code is in a Markdown cell — never executed |
| [Box Office Revenue.ipynb](Project/Box%20Office%20Revenue.ipynb) | `max_dapth=3` typo in XGBRegressor — `max_depth` was never set |
| [time_series_analysis.py](Data%20Analysis/time_series_analysis.py) | `from matplotlib.lines import lineStyles` — this doesn't exist |
| [POST and PRE Pruning DT.ipynb](Decision%20Tree/POST%20and%20PRE%20Pruning%20DT.ipynb) | Only loads Iris — pruning never implemented |
| [Heart Disease Prediction.ipynb](Project/Heart%20Disease%20Prediction.ipynb) (v2) | Uses `RandomForestRegressor` for a classification task |

---

## 💬 A note

Every file in this repo was written while I was still figuring things out. The progress isn't linear, the naming isn't consistent, and not everything works perfectly. That's intentional — this is a learning log, not a portfolio.

If something here helped you, or if you spot something I should fix or understand better, feel free to open an issue.

---

*Learning in public — one notebook at a time.*
