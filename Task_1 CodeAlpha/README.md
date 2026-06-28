# 🌸 Iris Flower Classification — Machine Learning Project

A complete end-to-end ML pipeline that classifies Iris flower species using four classical algorithms, rich visualisations, and a clean evaluation framework.

---

## 📊 Results at a Glance

| Model | Test Accuracy | 5-Fold CV |
|---|---|---|
| **SVM (RBF)** ✅ | **96.67%** | 96.67% ± 2.11% |
| Logistic Regression | 93.33% | 96.00% ± 3.89% |
| KNN (k=5) | 93.33% | 96.00% ± 2.49% |
| Random Forest | 90.00% | 96.00% ± 2.49% |

> 🏆 **Best model: SVM with RBF kernel** — 96.67% test accuracy, misclassifying only 1 out of 30 test samples.

---

## 🌿 Dataset

- **Source:** UCI Iris Dataset (also available as `iris_data.xlsx`)
- **150 samples** — perfectly balanced (50 per class)
- **4 features:** Sepal Length, Sepal Width, Petal Length, Petal Width (all in cm)
- **3 target classes:** *Iris-setosa*, *Iris-versicolor*, *Iris-virginica*

---

## 🧠 Models Trained

| Algorithm | Key Hyperparameters |
|---|---|
| Random Forest | `n_estimators=100`, `random_state=42` |
| SVM | `kernel='rbf'`, `probability=True` |
| Logistic Regression | `max_iter=200` |
| K-Nearest Neighbours | `n_neighbors=5` |

---

## 📈 Visualisations Generated

| File | Description |
|---|---|
| `eda_scatter.png` | 4 feature-pair scatter plots, colour-coded by species |
| `eda_boxplot.png` | Box plots showing per-feature distributions per species |
| `model_dashboard.png` | Full dashboard — accuracy bars, CV comparison, feature importance, top-3 confusion matrices |

---

## 🔍 Key Insights

- **Petal Width** (43.7%) and **Petal Length** (43.2%) together drive **~87%** of classification power.
- **Sepal Width** contributes almost nothing (~1.5%) — the least discriminative feature.
- *Iris-setosa* is perfectly linearly separable from the other two species.
- *Iris-versicolor* and *Iris-virginica* overlap slightly — the source of most misclassifications.

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/iris-classification.git
cd iris-classification
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the pipeline
```bash
python iris_classification.py
```

> The script auto-detects `iris_data.xlsx` (Excel) or falls back to `Iris.csv`.

---

## 📁 Project Structure

```
iris-classification/
│
├── iris_classification.py   # Main ML pipeline
├── iris_data.xlsx           # Dataset (Excel format)
├── requirements.txt         # Python dependencies
├── README.md                # This file
│
└── outputs/
    ├── eda_scatter.png
    ├── eda_boxplot.png
    └── model_dashboard.png
```

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
matplotlib
openpyxl
```

Install all at once:
```bash
pip install pandas numpy scikit-learn matplotlib openpyxl
```

---

## 🛠️ Pipeline Overview

```
Excel/CSV Input
     │
     ▼
Data Cleaning & EDA
     │
     ▼
Label Encoding + Train/Test Split (80/20, stratified)
     │
     ▼
StandardScaler (fit on train, transform all)
     │
     ▼
Train 4 Models ──► Test Accuracy + 5-Fold CV
     │
     ▼
Best Model Report (Classification Report)
     │
     ▼
3 Visualisation Charts Saved
```

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built with Python · scikit-learn · matplotlib · pandas*
