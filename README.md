# Titanic Data Cleaning and Exploratory Data Analysis

## Overview

This project prepares the Seaborn Titanic dataset for machine learning and explores the cleaned data using statistics and visualizations. It contains two tasks:

1. **Task 1:** Clean, encode, scale, normalize, and export the Titanic dataset.
2. **Task 2:** Explore the processed dataset and generate EDA reports and plots.

## Dataset

The source dataset is loaded from Seaborn when available, with a GitHub CSV fallback. The original data contains 891 rows and 15 columns.

After cleaning and preprocessing, `titanic_cleaned_preprocessed.csv` contains 469 rows and 16 columns.

## Task 1: Data Cleaning and Preprocessing

The notebook `Task_1_Data_Cleaning_Preprocessing.ipynb` performs the following steps:

- Inspects the dataset shape, data types, summary statistics, missing values, and duplicates
- Imputes missing numeric values with the median
- Imputes missing `embarked` values with the mode
- Removes the mostly empty `deck` column and duplicate `embark_town` information
- Removes duplicate rows
- Encodes categorical variables with one-hot encoding and `drop_first=True`
- Visualizes potential outliers with boxplots
- Removes IQR-based outliers from `age`, `sibsp`, `parch`, and `fare`
- Creates both standardized and normalized versions of the numeric features
- Exports the final cleaned dataset

The preprocessing step removed 107 duplicate rows and 306 IQR-outlier rows, leaving 469 rows for EDA.

## Task 2: Exploratory Data Analysis

The notebook `Task_2_EDA.ipynb` analyzes the processed Titanic dataset and includes the executed outputs. It generates:

- Descriptive statistics, medians, and skewness
- Missing-value counts
- Histograms
- Numeric and survival-comparison boxplots
- A correlation heatmap
- A pairplot
- IQR-based outlier bounds and counts

## Project Files

- `Task_1_Data_Cleaning_Preprocessing.ipynb` - cleaning and preprocessing notebook
- `Task_2_EDA.ipynb` - executed EDA notebook with embedded outputs
- `Task_2_EDA.py` - optional reproducible EDA script
- `titanic_cleaned_preprocessed.csv` - final processed dataset
- `eda_outputs/summary_statistics.csv` - descriptive statistics
- `eda_outputs/missing_values.csv` - missing-value counts
- `eda_outputs/outlier_summary.csv` - IQR outlier bounds and counts
- `eda_outputs/histograms.png` - numeric feature distributions
- `eda_outputs/boxplots.png` - numeric feature boxplots
- `eda_outputs/survival_boxplots.png` - feature comparisons by survival
- `eda_outputs/correlation_matrix.png` - feature correlation heatmap
- `eda_outputs/pairplot.png` - pairwise feature relationships

## Requirements

- Python 3
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn

Install the packages if needed:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Running the Project

Open and run the cleaning notebook:

```bash
jupyter notebook Task_1_Data_Cleaning_Preprocessing.ipynb
```

Open the executed EDA notebook:

```bash
jupyter notebook Task_2_EDA.ipynb
```

The notebook writes its CSV reports and plots into `eda_outputs/`.

## Initial Findings

- Fare is highly right-skewed and contains substantial variation.
- Passenger class and fare show notable relationships with survival.
- Age and family-size features contain both variation and IQR-detected potential outliers.
- Encoded identity features may introduce redundancy or multicollinearity.
- Cleaning and outlier removal significantly reduce the dataset size before modeling.

# Task 3: Linear Regression

## Overview

This project implements and compares simple and multiple linear regression models using the California housing dataset.

The notebook demonstrates:

- dataset loading and preprocessing
- simple linear regression using `median_income`
- multiple linear regression using numeric housing features
- train/test splitting
- MAE, MSE, RMSE, and R-squared evaluation
- regression plots and coefficient interpretation
- multicollinearity detection with a correlation matrix
- interview-question answers

## Project Files

- `Task_3_Linear_Regression.ipynb` - complete executed notebook
- `data/housing.csv` - California housing dataset
- `outputs/simple_regression.png` - actual vs. predicted simple-regression plot
- `outputs/multiple_regression_predictions.png` - actual vs. predicted multiple-regression plot
- `outputs/correlation_matrix.png` - numeric-feature correlation heatmap
- `outputs/model_metrics.csv` - test-set evaluation metrics
- `outputs/coefficients.csv` - multiple-regression coefficients

## Dataset

The dataset contains 20,640 California district records. The target variable is `median_house_value`. One source copy is stored in `data/housing.csv`; the notebook can also download it if the local file is missing.



## Requirements

- Python 3
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- statsmodels

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels jupyter
```

## Run the Notebook

```bash
cd "Task_3_Linear_Regression"
jupyter notebook Task_3_Linear_Regression.ipynb
```

Select **Kernel > Restart Kernel and Run All Cells** to reproduce the analysis and generated output files.

## Key Results

The notebook calculates results from the train/test split, exports the metrics to `outputs/model_metrics.csv`, and compares the simple and multiple models. The exact values can vary only if the random seed or preprocessing steps are changed.
# Task 4: Classification with Logistic Regression

This project builds a binary classifier using the Breast Cancer Wisconsin dataset. It demonstrates feature standardization, logistic regression training, probability predictions, threshold tuning, and model evaluation.

## Files

- `Task_4_Logistic_Regression.ipynb` - Complete analysis, code, visualizations, and interview answers
- `data/breast_cancer.csv` - Dataset export used by the notebook
- `outputs/` - Generated metrics and plots

## Tools

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## What the Notebook Does

1. Loads the Breast Cancer Wisconsin dataset.
2. Splits the data into training and test sets.
3. Standardizes features with `StandardScaler`.
4. Trains a logistic regression classifier.
5. Evaluates the model using:
   - Confusion matrix
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - ROC-AUC
6. Plots the sigmoid function and ROC curve.
7. Tunes the classification threshold.
8. Answers the task interview questions.

## Run Instructions

From the project directory:

```powershell
python -m pip install pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook Task_4_Logistic_Regression.ipynb
```

Run all cells from top to bottom. The notebook saves:

- `outputs/confusion_matrix.png`
- `outputs/roc_curve.png`
- `outputs/sigmoid_curve.png`
- `outputs/threshold_comparison.csv`
- `outputs/model_metrics.csv`

# Task 5: Decision Trees and Random Forests

This project demonstrates tree-based models for classification and regression with scikit-learn.

## Files

- `Task_5_Decision_Trees_Random_Forest.ipynb` - Complete notebook with code, visualizations, metrics, and interview answers
- `data/processed.cleveland.data` - Original UCI Cleveland Heart Disease data
- `data/heart_disease.csv` - Prepared binary-class heart disease dataset
- `outputs/` - Model comparison, feature importance, cross-validation, and visualization files

## Dataset

The primary dataset is the UCI Cleveland Heart Disease dataset. It contains patient clinical attributes and an original diagnosis target with values from 0 to 4. The notebook converts this target to binary:

- `0` - no heart disease
- `1` - heart disease

Missing `ca` and `thal` values are imputed with their median values.

For a regression demonstration, the notebook uses scikit-learn's built-in Diabetes dataset.

## What the Notebook Covers

1. Loads and prepares the Heart Disease dataset.
2. Creates a stratified training/test split.
3. Trains an unrestricted Decision Tree and compares training/test accuracy.
4. Tests several maximum depths to demonstrate overfitting.
5. Trains a controlled Decision Tree and visualizes it.
6. Trains a Random Forest and compares it with the Decision Tree.
7. Plots Random Forest feature importance.
8. Evaluates both classifiers with 5-fold stratified cross-validation.
9. Demonstrates Decision Tree and Random Forest regressors.
10. Answers the interview questions.

## Requirements

- Python 3
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook

Install the packages:

```powershell
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## Run Instructions

From the project directory:

```powershell
jupyter notebook Task_5_Decision_Trees_Random_Forest.ipynb
```

Run all cells from top to bottom. The notebook creates or updates files in `data/` and `outputs/`.

## Outputs

- `decision_tree_depth_comparison.png/.csv`
- `decision_tree.png`
- `decision_tree_confusion_matrix.png`
- `model_comparison.csv`
- `feature_importance.png/.csv`
- `cross_validation_scores.csv`
- `cross_validation_comparison.png`
- `regression_comparison.csv`



