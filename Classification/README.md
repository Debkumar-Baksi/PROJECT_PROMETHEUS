# Classification Model Training Script

This repository contains a classification training script (`classification.py`) that loads a CSV dataset, automatically preprocesses features, trains several classification models, and saves the best model.

**What it does**

- Loads a dataset from a CSV file.
- Displays available columns and prompts for a target column.
- Automatically detects numeric and categorical features.
- Builds preprocessing pipelines for numeric and categorical data (median imputation + scaling for numeric; most-frequent imputation + one-hot encoding for categorical).
- Trains multiple classification models:
  - `LogisticRegression`
  - `RandomForestClassifier`
  - `GradientBoostingClassifier`
  - `SVC` (SVM)
- Evaluates each model with Accuracy, Precision, Recall, and F1-score.
- Saves the best-performing model to a pickle file.
- Loads the saved model and evaluates it again.
- Generates diagnostic plots in the `classification_plots/` folder:
  - `confusion_matrix.png`
  - `model_comparison.png` (F1 scores)
  - `accuracy_comparison.png`

**Requirements**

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

**Usage**

1. Open a terminal in the repository folder.
2. Run the script:

```bash
python classification.py
```

3. When prompted, enter the path to your CSV file.
4. Enter the target column name (the column you want to predict).

The script will train the models, save the best model as `best_classification_model_<ModelName>.pkl`, and create plot images in `classification_plots/`.

**Example with `Heart_Disease_Prediction.csv`**

If you have `Heart_Disease_Prediction.csv` in the same folder, run:

```bash
python classification.py
```

Then enter:

- CSV file path: `Heart_Disease_Prediction.csv`
- target column name: (e.g. `target` or the column name representing the diagnosis in your dataset)

The script will automatically detect numeric and categorical features, train models, and save the best one.

**Output files**

- `best_classification_model_<ModelName>.pkl` — saved best pipeline model
- `classification_plots/confusion_matrix.png`
- `classification_plots/model_comparison.png`
- `classification_plots/accuracy_comparison.png`

**Notes**

- Numeric features: median imputation + `StandardScaler`.
- Categorical features: most-frequent imputation + one-hot encoding (`OneHotEncoder(handle_unknown='ignore')`).
- Training/test split uses `random_state=42` and `stratify=y` to preserve class balance.
- Models use basic default/hyperparameters defined in `classification.py`; tune as needed for better performance.
- The script prints a sample of predictions for the first 5 rows and saves diagnostic plots to `classification_plots/`.

If you want to change the target column or CSV path permanently, modify the input calls in `classification.py` to use hard-coded values or arguments.
