# Regression Model Training Script

This repository contains a regression training script built in Python for loading a CSV dataset, automatically preprocessing features, training several regression models, and saving the best model.

## What it does

- Loads a dataset from a CSV file.
- Displays available columns and prompts for a target column.
- Automatically detects numeric and categorical features.
- Builds preprocessing pipelines for numeric and categorical data.
- Trains multiple regression models:
  - `LinearRegression`
  - `Ridge`
  - `Lasso`
  - `RandomForestRegressor`
  - `GradientBoostingRegressor`
- Evaluates each model with R², MAE, and RMSE.
- Saves the best-performing model to a pickle file.
- Loads the saved model and evaluates it again.
- Generates diagnostic plots in the `regression_plots/` folder:
  - actual vs predicted
  - residual distribution
  - residuals vs predictions
  - model comparison (R²)

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

Install dependencies with pip if needed:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Usage

1. Open a terminal in the repository folder.
2. Run the script:

```bash
python Regression.py
```

3. When prompted, enter the path to your CSV file.
4. Enter the target column name from the dataset.

The script will train models, save the best model as `best_regression_model_<ModelName>.pkl`, and create plot images in `regression_plots/`.

## Example with `Housing.csv`

If you have a `Housing.csv` dataset in the same folder, run:

```bash
python Regression.py
```

Then enter:

- CSV file path: `Housing.csv`
- target column name: for example, `Price` or whichever column represents the regression target in your dataset

The script will automatically detect numeric and categorical features, train the models, and save the best one.

## Output files

- `best_regression_model_<ModelName>.pkl` — saved best pipeline model
- `regression_plots/actual_vs_predicted.png`
- `regression_plots/residual_distribution.png`
- `regression_plots/residuals_vs_predictions.png`
- `regression_plots/model_comparison.png`

## Notes

- The script uses median imputation for numeric features and most frequent imputation for categorical features.
- One-hot encoding is applied to categorical columns.
- The training/test split is fixed with `random_state=42`.

If you want to change the target column or CSV path, update the input values at runtime or modify the script to use hard-coded file paths.