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
