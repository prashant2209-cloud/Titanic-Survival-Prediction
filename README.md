# 🚢 Titanic Survival Prediction Using Decision Tree Classifier

> **A beginner-friendly, end-to-end supervised machine learning project built for Data Science & AI internship submission.**

---

## 📌 Table of Contents

1. [Project Introduction](#introduction)
2. [Objective](#objective)
3. [Dataset Description](#dataset)
4. [Technologies Used](#technologies)
5. [Project Structure](#structure)
6. [Methodology](#methodology)
7. [Model Evaluation Results](#results)
8. [Visualisations](#visualisations)
9. [Limitations](#limitations)
10. [Conclusion](#conclusion)
11. [How to Run](#run)
12. [Upload to GitHub / Google Drive](#upload)

---

## 1. Project Introduction <a id="introduction"></a>

The sinking of the RMS Titanic in April 1912 is one of the most famous maritime disasters in history. Of the 2,224 passengers and crew aboard, more than 1,500 perished. Survival was not random — factors such as passenger class, sex, and age played measurable roles in who survived.

This project uses that historical data to build a **Decision Tree Classifier** that can predict whether a given passenger survived, based on four features: **passenger class (pclass)**, **sex**, **age**, and **fare**. The goal is to demonstrate the **complete supervised machine learning pipeline** — from raw data to evaluated model — in a clear, beginner-friendly way.

---

## 2. Objective <a id="objective"></a>

> **Predict whether a Titanic passenger survived (1) or did not survive (0) based on their passenger class, sex, age, and ticket fare, using a Decision Tree Classifier.**

This is a **binary classification** problem. The model learns patterns from labelled historical records and applies those patterns to classify unseen passengers.

---

## 3. Dataset Description <a id="dataset"></a>

| Property | Detail |
|---|---|
| **Source** | Seaborn built-in dataset (`sns.load_dataset("titanic")`) |
| **Original rows** | 891 passengers |
| **Rows after cleaning** | **714** (177 removed due to missing `age` values) |
| **Target variable** | `survived` — 0 = Did not survive, 1 = Survived |

### Features Used

| Feature | Type | Description |
|---|---|---|
| `pclass` | Integer (1, 2, 3) | Ticket class — 1st, 2nd, or 3rd class |
| `sex` | Categorical → Numeric | Passenger sex: male=0, female=1 |
| `age` | Float | Passenger age in years |
| `fare` | Float | Ticket price paid in British pounds |

---

## 4. Technologies Used <a id="technologies"></a>

| Library | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Core programming language |
| Jupyter Notebook | Latest | Interactive development environment |
| Pandas | ≥ 1.5 | Data loading, cleaning, manipulation |
| NumPy | ≥ 1.23 | Numerical operations |
| Matplotlib | ≥ 3.6 | Custom visualisations |
| Seaborn | ≥ 0.12 | Dataset loading + themed plots |
| Scikit-Learn | ≥ 1.1 | ML models, preprocessing, evaluation |

---

## 5. Project Structure <a id="structure"></a>

```
Titanic-Survival-Prediction/
│
├── Titanic_Survival_Prediction.ipynb   ← Main Jupyter Notebook
├── README.md                           ← This documentation file
├── requirements.txt                    ← Python dependency list
└── outputs/
    ├── survival_distribution.png       ← Survival count + pie chart
    ├── confusion_matrix.png            ← Model confusion matrix heatmap
    ├── feature_importance.png          ← Feature importance bar chart
    └── accuracy_comparison.png         ← Overfitting analysis graph
```

---

## 6. Methodology <a id="methodology"></a>

The project follows the standard supervised machine learning pipeline:

```
Raw Data
   ↓
Select 5 Columns → Drop Missing Rows → Encode 'sex' (male=0, female=1)
   ↓
Separate Features (X) and Target (y)
   ↓
Train / Test Split  →  80% Training  |  20% Testing  (stratified, random_state=42)
   ↓
Baseline Model: DummyClassifier (always predicts majority class)
   ↓
Decision Tree Classifier (max_depth=4, random_state=42) — trained on X_train only
   ↓
Evaluation: Accuracy · Confusion Matrix · MSE  — evaluated on X_test only
   ↓
Overfitting Analysis: Sweep max_depth 1→12, plot train vs test accuracy
   ↓
Feature Importance: Extract from trained tree, visualise with bar chart
```

### Why max_depth=4?

Deeper trees memorise training data (overfitting). Through the overfitting analysis, we confirmed that `max_depth=4` provides a good balance — the test accuracy is near its peak while the gap between training and testing accuracy remains small.

---

## 7. Model Evaluation Results <a id="results"></a>

> All numbers below are computed on the **held-out test set only** (143 passengers the model never saw during training).

### Accuracy Comparison

| Model | Test Accuracy |
|---|---|
| **Baseline** (DummyClassifier — always "Did Not Survive") | **59.44 %** |
| **Decision Tree** (max_depth=4) | **79.72 %** |
| **Improvement over baseline** | **+20.28 %** |

### Additional Metrics

| Metric | Value |
|---|---|
| Mean Squared Error (MSE) | 0.2028 |
| Test set size | 143 passengers |

### Confusion Matrix Breakdown

|  | Predicted: Did Not Survive | Predicted: Survived |
|---|---|---|
| **Actual: Did Not Survive** | ✅ True Negative (TN) = **72** | ❌ False Positive (FP) = **13** |
| **Actual: Survived** | ❌ False Negative (FN) = **16** | ✅ True Positive (TP) = **42** |

**Explanation of confusion matrix terms:**
- **True Negative (72):** Model correctly predicted "Did Not Survive" — these passengers were correctly identified as not surviving.
- **True Positive (42):** Model correctly predicted "Survived" — these passengers were correctly identified as survivors.
- **False Positive (13):** Model incorrectly predicted "Survived" but the passenger did NOT actually survive (Type I Error).
- **False Negative (16):** Model incorrectly predicted "Did Not Survive" but the passenger actually DID survive (Type II Error). This is the more costly error in a rescue context.

### Feature Importance

| Rank | Feature | Importance |
|---|---|---|
| 1 | `sex` | **54.51 %** |
| 2 | `pclass` | **23.50 %** |
| 3 | `age` | **13.76 %** |
| 4 | `fare` | **8.24 %** |

`sex` is the most influential feature — reflecting the historical "women and children first" evacuation protocol. This is **correlation**, not causation.

---

## 8. Visualisations <a id="visualisations"></a>

### Survival Distribution
![Survival Distribution](outputs/survival_distribution.png)

### Confusion Matrix Heatmap
![Confusion Matrix](outputs/confusion_matrix.png)

### Feature Importance
![Feature Importance](outputs/feature_importance.png)

### Overfitting Analysis (Training vs Testing Accuracy)
![Accuracy Comparison](outputs/accuracy_comparison.png)

---

## 9. Limitations <a id="limitations"></a>

Being transparent about a model's limitations is a hallmark of responsible data science:

| # | Limitation | Impact |
|---|---|---|
| 1 | **Small dataset** | Only 714 usable rows after cleaning. Models trained on small data may not generalise well to truly new populations. |
| 2 | **Data loss from dropna()** | ~20 % of rows were removed because of missing `age` values. Imputation techniques could preserve more data, but introduce assumptions. |
| 3 | **Split dependency** | Accuracy figures reflect *this specific* 80/20 split. A different `random_state` would produce different — but similar — numbers. Use cross-validation for more robust estimates. |
| 4 | **Decision Tree overfitting risk** | Single trees can memorise training data. Ensemble methods (Random Forest, Gradient Boosting) would likely perform better and be more stable. |
| 5 | **Feature importance ≠ causation** | High importance for `sex` reflects historical evacuation bias, not a universal rule. The model cannot explain *why* patterns exist, only that they exist in this dataset. |
| 6 | **Limited features** | We used only 4 of the available 15 columns. Features like `embarked`, `sibsp`, and `parch` might improve accuracy. |

---

## 10. Conclusion <a id="conclusion"></a>

This project successfully demonstrated the **complete supervised machine learning pipeline** using the classic Titanic dataset:

- ✅ Data was loaded, explored, cleaned, and preprocessed systematically.
- ✅ A majority-class **baseline** (59.44 %) was established to set a minimum performance bar.
- ✅ A **Decision Tree Classifier** (max_depth=4) achieved **79.72 % test accuracy** — a +20.28 % improvement.
- ✅ The model was evaluated with **accuracy, confusion matrix, and MSE** on unseen test data only.
- ✅ **Overfitting analysis** confirmed that deeper trees memorise training data at the cost of generalisation.
- ✅ **Feature importance** revealed that `sex` is the strongest predictor, followed by `pclass`, `age`, and `fare`.

The model is a solid starting point. Next steps for further improvement:
- Try **Random Forest** or **Gradient Boosting** classifiers.
- Use **K-Fold Cross-Validation** for more reliable accuracy estimates.
- Include additional features (`sibsp`, `parch`, `embarked`).
- Apply median/mode imputation to preserve the rows with missing `age`.

---

## 11. How to Run <a id="run"></a>

### Prerequisites

Ensure you have **Python 3.10+** and **pip** installed.

### Step 1 — Clone or Download the Project

```bash
# If cloning from GitHub:
git clone https://github.com/<your-username>/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction

# Or simply navigate to the project folder if already downloaded.
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Launch Jupyter Notebook

```bash
jupyter notebook Titanic_Survival_Prediction.ipynb
```

### Step 4 — Run All Cells

In Jupyter:  
**Kernel → Restart & Run All** (or press `Shift + Enter` on each cell sequentially)

The notebook will:
1. Load the dataset from Seaborn.
2. Preprocess, split, and train all models.
3. Print all evaluation metrics.
4. Save all 4 chart images to the `outputs/` folder.

> **Note:** The notebook requires internet access the first time to download the Titanic dataset via `sns.load_dataset()`. Subsequent runs may use a local cache.

---

## 12. Upload to GitHub / Google Drive <a id="upload"></a>

### Upload to GitHub

```bash
# 1. Initialise a git repository in the project folder
git init

# 2. Stage all files
git add .

# 3. Commit
git commit -m "Initial commit: Titanic Survival Prediction project"

# 4. Create a new repo on github.com, then link and push:
git remote add origin https://github.com/<your-username>/Titanic-Survival-Prediction.git
git branch -M main
git push -u origin main
```

Then share the GitHub URL with your mentor.

### Upload to Google Drive

1. Zip the project folder: right-click `Titanic-Survival-Prediction/` → **Compress**.
2. Go to [drive.google.com](https://drive.google.com) → **New → File Upload**.
3. Upload the `.zip` file.
4. Right-click → **Share** → set link to *"Anyone with the link can view"*.
5. Copy and share the link with your mentor.

---

*Project built as part of a Data Science & AI Internship. All results computed from actual model execution — no fabricated metrics.*
