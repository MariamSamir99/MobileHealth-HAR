# 📱 MobileHealth HAR — Human Activity Recognition from Wearable Sensor Data

> A comparative machine learning study that classifies 13 human physical activities using body-worn sensor signals, benchmarking KNN, SVM, Logistic Regression, Linear Regression, and a Deep Neural Network.

---

## 📌 Overview

**MobileHealth HAR** uses the [MHEALTH Dataset](https://www.kaggle.com/datasets/gaurav2022/mobile-health/data) to build and compare multiple ML models for **Human Activity Recognition (HAR)**. Sensor readings from body-worn accelerometers and gyroscopes are used to classify what physical activity a subject is performing — from standing still to cycling.

The project serves as a comprehensive ML pipeline comparison, covering classical algorithms, hyperparameter tuning, and deep learning, all evaluated on the same dataset.

---

## 🗂️ Project Structure

```
mobilehealth-har/
│
├── ML_Project.ipynb          # Main Jupyter notebook (full pipeline)
├── mhealth_raw_data.csv      # Dataset (download from Kaggle)
├── requirements.txt          # Python dependencies
└── README.md
```

---

## 🗃️ Dataset

**Source:** [Kaggle — Mobile Health Dataset](https://www.kaggle.com/datasets/gaurav2022/mobile-health/data)

The dataset contains raw sensor readings collected from body-worn devices. Each record represents a time-windowed sensor reading labeled with the activity being performed.

| Property | Detail |
|----------|--------|
| Features | 12 sensor channels (accelerometer, gyroscope, magnetometer) |
| Target | `Activity` — integer label (0–12) |
| Classes | 13 activity types |
| Sampling | 8,000 rows per class (balanced subset) |
| Total rows | ~104,000 (after balancing & cleaning) |

**Activity Labels:**

| ID | Activity |
|----|----------|
| 0 | Standing still |
| 1 | Sitting and relaxing |
| 2 | Lying down |
| 3 | Walking |
| 4 | Climbing stairs |
| 5 | Waist bending forward |
| 6 | Frontal elevation of arms |
| 7 | Knees bending (crouching) |
| 8 | Cycling |
| 9 | Jogging |
| 10 | Running |
| 11 | Jump front & back |
| 12 | (additional activity) |

---

## 🧪 Models Compared

| Model | Tuning Method | Notes |
|-------|--------------|-------|
| **K-Nearest Neighbors (KNN)** | GridSearchCV (`n_neighbors`: 3–11) | Normalized input |
| **Support Vector Machine (SVM)** | GridSearchCV (`C`, `kernel`, `gamma`) | RBF & linear kernels |
| **Logistic Regression** | GridSearchCV (`C`, `penalty`: L1/L2) | Multi-class |
| **Linear Regression** | None | Baseline regression approach |
| **Neural Network (MLP)** | Manual architecture design | 4 hidden layers, LeakyReLU, Dropout |

---

## 🏗️ Neural Network Architecture

```
Input (12 features)
│
Dense(32)  → LeakyReLU
Dense(128) → LeakyReLU
Dense(128) → LeakyReLU
Dense(128) → LeakyReLU → Dropout(0.25)
│
Dense(13, activation='sigmoid')
```

- **Optimizer:** Adam (lr = 0.001)
- **Loss:** Sparse Categorical Crossentropy
- **Epochs:** 100

---

## 📊 Evaluation Metrics

Each model is evaluated using:

- **Accuracy** — overall correct predictions
- **Precision** — weighted average across classes
- **Recall** — weighted average across classes
- **F1 Score** — weighted harmonic mean of precision and recall
- **MSE** — mean squared error
- **Confusion Matrix** — per-class visual breakdown
- **Cross-Validation** — 5-fold CV score and standard deviation (where applicable)

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/mobilehealth-har.git
cd mobilehealth-har
pip install -r requirements.txt
```

### `requirements.txt`

```
numpy
pandas
scikit-learn
tensorflow>=2.10
keras
matplotlib
seaborn
mlxtend
```

---

## 🚀 Usage

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/gaurav2022/mobile-health/data) and place `mhealth_raw_data.csv` in the project root.

2. Open the notebook:

```bash
jupyter notebook ML_Project.ipynb
```

3. Run all cells top to bottom. The notebook will:
   - Load and balance the dataset (8,000 samples per class)
   - Clean duplicates and missing values
   - Visualize feature correlations via heatmap
   - Scale and split the data (70% train / 30% test)
   - Train and tune all five models
   - Print metrics and display confusion matrices for each

---

## 🔄 Pipeline Summary

```
Raw CSV
   │
   ▼
Balance classes (8000/class) → Remove duplicates & nulls
   │
   ▼
StandardScaler → Train/Test Split (70/30)
   │
   ├── KNN      (Normalizer + GridSearchCV)
   ├── SVM      (GridSearchCV)
   ├── Logistic Regression (GridSearchCV)
   ├── Linear Regression   (baseline)
   └── Neural Network      (Adam, 100 epochs)
   │
   ▼
Accuracy / Precision / Recall / F1 / MSE / Confusion Matrix
```

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- Dataset: [MHEALTH Dataset on Kaggle](https://www.kaggle.com/datasets/gaurav2022/mobile-health/data)
- Original MHEALTH benchmark by Banos et al., IEEE Transactions on Biomedical Engineering
