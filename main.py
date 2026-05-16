"""
Predictive Modeling System
----------------------------
Supervised machine learning pipeline with automatic dataset detection,
cleaning, preprocessing, model training, evaluation, and visualization.
"""

import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")

# Minimum rows and features required for stable training
MIN_SAMPLES = 30
MIN_FEATURES = 1
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Supported dataset extensions (first match in data folder is used)
DATA_EXTENSIONS = (".csv", ".xlsx", ".xls")


def get_project_paths() -> Dict[str, str]:
    """Return absolute paths for project folders using the script location."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    paths = {
        "base": base_dir,
        "data": os.path.join(base_dir, "data"),
        "outputs": os.path.join(base_dir, "outputs"),
        "models": os.path.join(base_dir, "models"),
    }
    for folder_key in ("data", "outputs", "models"):
        os.makedirs(paths[folder_key], exist_ok=True)
    return paths


def find_dataset_file(data_dir: str) -> str:
    """
    Find the first dataset file in the data folder.
    Supports CSV and Excel formats.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data folder not found: {data_dir}")

    candidates: List[str] = []
    try:
        for filename in sorted(os.listdir(data_dir)):
            lower_name = filename.lower()
            if lower_name.endswith(DATA_EXTENSIONS):
                candidates.append(os.path.join(data_dir, filename))
    except OSError as exc:
        raise OSError(f"Unable to read data folder: {exc}") from exc

    if not candidates:
        raise FileNotFoundError(
            f"No dataset found in '{data_dir}'. "
            f"Place a .csv or .xlsx file in the data folder."
        )

    return candidates[0]


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load dataset from CSV or Excel based on file extension."""
    extension = os.path.splitext(file_path)[1].lower()

    try:
        if extension == ".csv":
            df = pd.read_csv(file_path)
        elif extension in (".xlsx", ".xls"):
            df = pd.read_excel(file_path, engine="openpyxl")
        else:
            raise ValueError(f"Unsupported file type: {extension}")
    except Exception as exc:
        raise RuntimeError(f"Failed to load dataset '{file_path}': {exc}") from exc

    if df.empty:
        raise ValueError("Dataset is empty after loading.")

    print(f"\n{'=' * 60}")
    print("DATASET LOADED SUCCESSFULLY")
    print(f"{'=' * 60}")
    print(f"File   : {os.path.basename(file_path)}")
    print(f"Shape  : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nFirst 3 rows:\n{df.head(3)}")
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean dataset safely:
    - Remove empty rows
    - Remove duplicate rows
    - Strip whitespace from string columns
    - Convert mixed-type object columns when possible
    """
    print(f"\n{'=' * 60}")
    print("DATA CLEANING")
    print(f"{'=' * 60}")

    original_shape = df.shape
    cleaned = df.copy()

    # Drop fully empty rows
    cleaned = cleaned.dropna(how="all")
    empty_rows_removed = original_shape[0] - cleaned.shape[0]

    # Drop duplicate rows
    before_dupes = cleaned.shape[0]
    cleaned = cleaned.drop_duplicates()
    duplicates_removed = before_dupes - cleaned.shape[0]

    # Normalize string columns and attempt numeric conversion for mixed types
    for col in cleaned.columns:
        if cleaned[col].dtype == object:
            cleaned[col] = cleaned[col].astype(str).str.strip()
            cleaned[col] = cleaned[col].replace({"": np.nan, "nan": np.nan, "None": np.nan})

            numeric_series = pd.to_numeric(cleaned[col], errors="coerce")
            non_null = cleaned[col].notna().sum()
            if non_null > 0:
                convertible_ratio = numeric_series.notna().sum() / non_null
                if convertible_ratio >= 0.9:
                    cleaned[col] = numeric_series

    # Fill remaining missing values
    for col in cleaned.columns:
        if cleaned[col].isna().any():
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())
            else:
                mode_vals = cleaned[col].mode(dropna=True)
                fill_value = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_value)

    print(f"Rows removed (empty)     : {empty_rows_removed}")
    print(f"Rows removed (duplicates): {duplicates_removed}")
    print(f"Final shape              : {cleaned.shape}")
    return cleaned


def is_likely_identifier(column_name: str, series: pd.Series) -> bool:
    """Detect ID-like columns that should not be used as features."""
    name = column_name.lower()
    if "id" in name or name.endswith("_id") or name.startswith("id_"):
        return True
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    unique_ratio = non_null.nunique() / len(non_null)
    return unique_ratio > 0.95 and pd.api.types.is_numeric_dtype(series)


def is_suitable_target(series: pd.Series) -> bool:
    """Check whether a column can serve as a target variable."""
    non_null = series.dropna()
    if len(non_null) < MIN_SAMPLES:
        return False

    if pd.api.types.is_numeric_dtype(series):
        return non_null.nunique() >= 2

    return non_null.nunique() >= 2 and non_null.nunique() <= max(50, int(0.5 * len(non_null)))


def detect_target_column(df: pd.DataFrame) -> str:
    """
    Select target column:
    1. Prefer last column if suitable
    2. Otherwise choose best candidate by heuristics
    """
    print(f"\n{'=' * 60}")
    print("TARGET COLUMN DETECTION")
    print(f"{'=' * 60}")

    columns = list(df.columns)
    last_col = columns[-1]

    if is_suitable_target(df[last_col]):
        print(f"Using last column as target: '{last_col}'")
        return last_col

    # Score each column as potential target
    preferred_names = (
        "target",
        "label",
        "class",
        "outcome",
        "grade",
        "grades",
        "price",
        "salary",
        "result",
        "y",
    )
    best_col = last_col
    best_score = -1

    for col in columns:
        if not is_suitable_target(df[col]):
            continue

        score = 0
        col_lower = col.lower()
        if col_lower in preferred_names or any(token in col_lower for token in preferred_names):
            score += 5
        if col == last_col:
            score += 2

        non_null = df[col].dropna()
        if pd.api.types.is_numeric_dtype(df[col]):
            score += 1
        else:
            n_unique = non_null.nunique()
            if 2 <= n_unique <= 20:
                score += 2

        if score > best_score:
            best_score = score
            best_col = col

    print(f"Selected target column: '{best_col}'")
    return best_col


def detect_task_type(y: pd.Series) -> str:
    """Return 'regression' for numeric targets, 'classification' otherwise."""
    if pd.api.types.is_numeric_dtype(y):
        unique_count = y.nunique()
        if unique_count <= 15 and not np.all(np.equal(np.mod(y.dropna(), 1), 0)):
            # Continuous numeric values -> regression
            return "regression"
        if unique_count <= 15 and np.all(np.equal(np.mod(y.dropna(), 1), 0)):
            # Small integer set could be classification; use regression if wide range
            if unique_count <= 10:
                return "classification"
        return "regression"
    return "classification"


def engineer_features(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build feature matrix X and target vector y.
    Drops identifier columns and separates target.
    """
    print(f"\n{'=' * 60}")
    print("FEATURE ENGINEERING")
    print(f"{'=' * 60}")

    work_df = df.copy()
    y = work_df[target_col]
    X = work_df.drop(columns=[target_col])

    dropped_ids = [col for col in X.columns if is_likely_identifier(col, X[col])]
    if dropped_ids:
        print(f"Dropping ID-like columns: {dropped_ids}")
        X = X.drop(columns=dropped_ids)

    # Remove constant columns (no predictive value)
    constant_cols = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]
    if constant_cols:
        print(f"Dropping constant columns: {constant_cols}")
        X = X.drop(columns=constant_cols)

    if X.shape[1] < MIN_FEATURES:
        raise ValueError("Not enough feature columns after preprocessing.")

    print(f"Features ({X.shape[1]}): {list(X.columns)}")
    print(f"Target : {target_col}")
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical columns."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    transformers = []

    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))

    if categorical_cols:
        # Use sparse_output for sklearn >= 1.2 compatibility
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

        transformers.append(("cat", encoder, categorical_cols))

    if not transformers:
        raise ValueError("No valid features found for preprocessing.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def encode_target(y: pd.Series, task_type: str) -> Tuple[np.ndarray, Optional[LabelEncoder]]:
    """Encode target for classification; keep numeric targets for regression."""
    if task_type == "regression":
        return y.astype(float).values, None

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(y.astype(str))
    return encoded, encoder


def get_models(task_type: str) -> Dict[str, Any]:
    """Return model dictionary based on task type."""
    if task_type == "regression":
        return {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(
                random_state=RANDOM_STATE, max_depth=12
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=120, random_state=RANDOM_STATE, max_depth=12
            ),
        }

    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE, max_depth=12
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, random_state=RANDOM_STATE, max_depth=12
        ),
    }


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Extract feature names after preprocessing."""
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return [f"feature_{i}" for i in range(preprocessor.transformers_[0][1].n_features_in_)]


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_labels: List[str],
    model_name: str,
    output_dir: str,
) -> None:
    """Save confusion matrix heatmap for classification models."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    safe_name = model_name.replace(" ", "_").lower()
    plt.savefig(os.path.join(output_dir, f"confusion_matrix_{safe_name}.png"))
    plt.close()


def plot_roc_curve_safe(
    model_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    label_encoder: Optional[LabelEncoder],
    model_name: str,
    output_dir: str,
) -> None:
    """
    Plot ROC curve only when supported:
    - Binary classification with probability estimates
    """
    try:
        classes = np.unique(y_test)
        if len(classes) != 2:
            print(f"  ROC skipped for {model_name}: requires binary classification.")
            return

        if not hasattr(model_pipeline[-1], "predict_proba"):
            print(f"  ROC skipped for {model_name}: model has no predict_proba.")
            return

        proba = model_pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba, pos_label=classes[1])
        auc = roc_auc_score(y_test, proba)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.title(f"ROC Curve - {model_name}")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.tight_layout()
        safe_name = model_name.replace(" ", "_").lower()
        plt.savefig(os.path.join(output_dir, f"roc_curve_{safe_name}.png"))
        plt.close()
        print(f"  ROC curve saved for {model_name} (AUC={auc:.4f})")
    except Exception as exc:
        print(f"  ROC skipped for {model_name}: {exc}")


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: str,
) -> None:
    """Save residual plot for regression models."""
    residuals = y_true - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.6, edgecolors="k", linewidth=0.2)
    plt.axhline(0, color="red", linestyle="--")
    plt.title(f"Residual Plot - {model_name}")
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.tight_layout()
    safe_name = model_name.replace(" ", "_").lower()
    plt.savefig(os.path.join(output_dir, f"residuals_{safe_name}.png"))
    plt.close()


def plot_feature_importance(
    model_pipeline: Pipeline,
    feature_names: List[str],
    model_name: str,
    output_dir: str,
) -> None:
    """Save Random Forest feature importance chart."""
    try:
        model = model_pipeline.named_steps["model"]
        if not hasattr(model, "feature_importances_"):
            return

        importances = model.feature_importances_
        if len(importances) != len(feature_names):
            feature_names = [f"feature_{i}" for i in range(len(importances))]

        indices = np.argsort(importances)[::-1][:15]
        top_names = [feature_names[i] for i in indices]
        top_values = importances[indices]

        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_values, y=top_names, palette="viridis")
        plt.title(f"Feature Importance - {model_name}")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "feature_importance_random_forest.png"))
        plt.close()
        print("  Feature importance plot saved.")
    except Exception as exc:
        print(f"  Feature importance plot skipped: {exc}")


def evaluate_regression(
    model_name: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute regression metrics."""
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n--- {model_name} (Regression) ---")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {np.sqrt(mse):.4f}")
    print(f"R2  : {r2:.4f}")
    return {"model": model_name, "mse": mse, "rmse": float(np.sqrt(mse)), "r2": r2}


def evaluate_classification(
    model_name: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str],
) -> Dict[str, float]:
    """Compute classification metrics."""
    acc = accuracy_score(y_test, y_pred)
    print(f"\n--- {model_name} (Classification) ---")
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
    return {"model": model_name, "accuracy": acc}


def save_comparison_plot(results: List[Dict[str, float]], task_type: str, output_dir: str) -> None:
    """Create bar chart comparing model performances."""
    plt.figure(figsize=(9, 6))

    if task_type == "regression":
        metric = "r2"
        values = [row[metric] for row in results]
        title = "Model Comparison (R2 Score)"
        ylabel = "R2 Score"
    else:
        metric = "accuracy"
        values = [row[metric] for row in results]
        title = "Model Comparison (Accuracy)"
        ylabel = "Accuracy"

    names = [row["model"] for row in results]
    sns.barplot(x=values, y=names, palette="mako")
    plt.title(title)
    plt.xlabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison.png"))
    plt.close()
    print("\nModel comparison plot saved.")


def run_pipeline() -> None:
    """Execute full machine learning workflow."""
    paths = get_project_paths()

    try:
        dataset_path = find_dataset_file(paths["data"])
        df = load_dataset(dataset_path)
        df = clean_dataset(df)

        if df.shape[0] < MIN_SAMPLES:
            raise ValueError(
                f"Not enough samples for training. Need at least {MIN_SAMPLES}, got {df.shape[0]}."
            )

        target_col = detect_target_column(df)
        X, y = engineer_features(df, target_col)

        task_type = detect_task_type(y)
        print(f"\nDetected task type: {task_type.upper()}")

        y_encoded, target_encoder = encode_target(y, task_type)

        # Train-test split (stratify only when class balance allows it)
        stratify_labels = None
        if task_type == "classification":
            _, class_counts = np.unique(y_encoded, return_counts=True)
            if len(class_counts) > 1 and class_counts.min() >= 2:
                stratify_labels = y_encoded

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_encoded,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=stratify_labels,
        )

        print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

        preprocessor = build_preprocessor(X_train)
        models = get_models(task_type)
        results: List[Dict[str, float]] = []

        class_labels: List[str] = []
        if task_type == "classification" and target_encoder is not None:
            class_labels = list(target_encoder.classes_)

        for model_name, estimator in models.items():
            print(f"\n{'=' * 60}")
            print(f"TRAINING: {model_name}")
            print(f"{'=' * 60}")

            try:
                pipeline = Pipeline(
                    steps=[
                        ("preprocessor", preprocessor),
                        ("model", estimator),
                    ]
                )
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)

                # Evaluation
                if task_type == "regression":
                    metrics = evaluate_regression(model_name, y_test, y_pred)
                    plot_residuals(y_test, y_pred, model_name, paths["outputs"])
                else:
                    metrics = evaluate_classification(
                        model_name, y_test, y_pred, class_labels
                    )
                    plot_confusion_matrix(
                        y_test, y_pred, class_labels, model_name, paths["outputs"]
                    )
                    plot_roc_curve_safe(
                        pipeline,
                        X_test,
                        y_test,
                        target_encoder,
                        model_name,
                        paths["outputs"],
                    )

                results.append(metrics)

                # Save trained model
                model_file = os.path.join(
                    paths["models"],
                    f"{model_name.replace(' ', '_').lower()}.joblib",
                )
                joblib.dump(
                    {
                        "pipeline": pipeline,
                        "task_type": task_type,
                        "target_column": target_col,
                        "target_encoder": target_encoder,
                    },
                    model_file,
                )
                print(f"Model saved: {model_file}")

                # Random Forest feature importance
                if model_name == "Random Forest":
                    fitted_preprocessor = pipeline.named_steps["preprocessor"]
                    feature_names = get_feature_names(fitted_preprocessor)
                    plot_feature_importance(
                        pipeline, feature_names, model_name, paths["outputs"]
                    )

            except Exception as exc:
                print(f"Training failed for {model_name}: {exc}")

        if not results:
            raise RuntimeError("No models were trained successfully.")

        save_comparison_plot(results, task_type, paths["outputs"])

        print(f"\n{'=' * 60}")
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print(f"{'=' * 60}")
        print(f"Plots saved in : {paths['outputs']}")
        print(f"Models saved in: {paths['models']}")

        # Final summary table
        summary_df = pd.DataFrame(results)
        print("\nPerformance Summary:")
        print(summary_df.to_string(index=False))

    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    run_pipeline()
