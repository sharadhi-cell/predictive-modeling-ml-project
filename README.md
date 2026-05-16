# Predictive Modeling System

A beginner-friendly Python machine learning project that automatically loads a dataset from the `data` folder, cleans and preprocesses it, trains multiple supervised models, evaluates performance, and saves results.

## Project Overview

This project builds an end-to-end **supervised learning** pipeline. It detects whether your target variable is **numeric (regression)** or **categorical (classification)** and trains the appropriate models automatically.

No hardcoded column names are required—the script inspects your data and selects a suitable target column (preferring the last column when appropriate).

## Dataset

Place **one** dataset file inside the `data/` folder:

- `.csv` (comma-separated)
- `.xlsx` / `.xls` (Excel; requires `openpyxl`)

If multiple files exist, the **first file** (sorted alphabetically) is used.

### Included Example Dataset

`Gaming_Academic_Performance.csv` contains student lifestyle and gaming behavior features with **grades** as the target (regression task).

| Column | Description |
|--------|-------------|
| student_id | Student identifier |
| age | Age in years |
| gender | Male / Female |
| gaming_hours | Daily gaming hours |
| study_hours | Daily study hours |
| sleep_hours | Daily sleep hours |
| attendance | Attendance percentage |
| gaming_genre | Game genre category |
| social_activity | Social activity score |
| device_usage | Device usage score |
| reaction_time_ms | Reaction time in milliseconds |
| addiction_score | Addiction score |
| stress_level | Low / Medium / High |
| grades | Academic grade (target) |

## Algorithms Used

### Regression (numeric target)

1. **Linear Regression**
2. **Decision Tree Regressor**
3. **Random Forest Regressor**

### Classification (categorical target)

1. **Logistic Regression** (linear classifier; used instead of Linear Regression for categorical targets)
2. **Decision Tree Classifier**
3. **Random Forest Classifier**

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your dataset

Put a `.csv` or `.xlsx` file in the `data/` folder.

### 3. Run the pipeline

```bash
python main.py
```

## Expected Outputs

### Terminal

- Dataset shape, columns, and dtypes
- Cleaning summary
- Target column and task type
- Metrics per model
- Final performance comparison table

### `outputs/` folder

**Regression:**

- Residual plots per model
- Model comparison chart (R²)
- Random Forest feature importance plot

**Classification:**

- Confusion matrix heatmaps (seaborn)
- ROC curve (binary classification only)
- Model comparison chart (accuracy)
- Random Forest feature importance plot

### `models/` folder

Trained pipelines saved as `.joblib` files (preprocessor + model).

## Folder Structure

```
Predictive_Model_Project/
├── data/                  # Input datasets (.csv, .xlsx)
├── outputs/               # Saved plots and visualizations
├── models/                # Saved trained models (.joblib)
├── main.py                # Main pipeline script
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Features

- Automatic CSV / Excel detection
- Missing values, duplicates, and empty row handling
- Categorical encoding (One-Hot) and numeric scaling
- Train-test split
- Model comparison
- Safe error handling with clear messages
- ROC curve skipped for multiclass or unsupported cases

## Requirements

- Python 3.9+
- See `requirements.txt` for package versions

## Notes

- ID-like columns (e.g. `student_id`) are automatically excluded from features.
- Ensure at least **30 rows** and **1 feature column** for stable training.
- For binary classification, ROC curves are generated when supported.
