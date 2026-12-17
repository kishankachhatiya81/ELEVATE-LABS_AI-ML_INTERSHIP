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

Source: https://github.com/ageron/handson-ml/tree/master/datasets/housing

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
