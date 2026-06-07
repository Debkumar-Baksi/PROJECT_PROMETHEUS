import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# Load Data
# ==========================================
file_path = input("Enter CSV file path: ")

df = pd.read_csv(file_path)

print("\nAvailable Columns:")
for i, col in enumerate(df.columns):
    print(f"{i+1}. {col}")

target_column = input("\nEnter target column name: ")

if target_column not in df.columns:
    raise ValueError("Target column not found!")

# ==========================================
# Split Features & Target
# ==========================================
X = df.drop(columns=[target_column])
y = df[target_column]

# ==========================================
# Detect Column Types Automatically
# ==========================================
numeric_features = X.select_dtypes(
    include=['int64', 'float64', 'int32', 'float32']
).columns.tolist()

categorical_features = X.select_dtypes(
    include=['object', 'category', 'bool']
).columns.tolist()

print("\nDetected Numeric Features:")
print(numeric_features)

print("\nDetected Categorical Features:")
print(categorical_features)

# ==========================================
# Preprocessing
# ==========================================
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# ==========================================
# Train Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Candidate Models
# ==========================================
models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "RandomForest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),
    "GradientBoosting": GradientBoostingRegressor(
        random_state=42
    )
}

best_model = None
best_name = None
best_score = -999999

results = []

print("\nTraining models...\n")

for name, model in models.items():

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    results.append([name, r2, mae, rmse])

    print(f"{name}")
    print(f"R²   : {r2:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print("-" * 40)

    if r2 > best_score:
        best_score = r2
        best_model = pipeline
        best_name = name

# ==========================================
# Save Best Model
# ==========================================
model_filename = f"best_regression_model_{best_name}.pkl"

with open(model_filename, "wb") as f:
    pickle.dump(best_model, f)

print(f"\nBest Model: {best_name}")
print(f"Best R² Score: {best_score:.4f}")
print(f"Saved as: {model_filename}")

# ==========================================
# Load Model Back
# ==========================================
with open(model_filename, "rb") as f:
    loaded_model = pickle.load(f)

# ==========================================
# Predictions
# ==========================================
predictions = loaded_model.predict(X_test)

# ==========================================
# Metrics
# ==========================================
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\nLoaded Model Evaluation")
print(f"R² Score : {r2:.4f}")
print(f"MAE      : {mae:.4f}")
print(f"RMSE     : {rmse:.4f}")

# ==========================================
# Create Plot Folder
# ==========================================
plot_dir = "regression_plots"
os.makedirs(plot_dir, exist_ok=True)

# ==========================================
# Plot 1: Actual vs Predicted
# ==========================================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.6)

min_val = min(y_test.min(), predictions.min())
max_val = max(y_test.max(), predictions.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    'r--'
)

plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")

plt.tight_layout()
plt.savefig(
    os.path.join(plot_dir, "actual_vs_predicted.png")
)
plt.close()

# ==========================================
# Plot 2: Residual Distribution
# ==========================================
residuals = y_test - predictions

plt.figure(figsize=(8, 6))
sns.histplot(residuals, kde=True)

plt.title("Residual Distribution")
plt.xlabel("Residual")

plt.tight_layout()
plt.savefig(
    os.path.join(plot_dir, "residual_distribution.png")
)
plt.close()

# ==========================================
# Plot 3: Residuals vs Predictions
# ==========================================
plt.figure(figsize=(8, 6))

plt.scatter(
    predictions,
    residuals,
    alpha=0.6
)

plt.axhline(
    y=0,
    linestyle='--'
)

plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residuals vs Predictions")

plt.tight_layout()
plt.savefig(
    os.path.join(plot_dir, "residuals_vs_predictions.png")
)
plt.close()

# ==========================================
# Plot 4: Model Comparison
# ==========================================
results_df = pd.DataFrame(
    results,
    columns=["Model", "R2", "MAE", "RMSE"]
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="R2"
)

plt.title("Model Comparison (R²)")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig(
    os.path.join(plot_dir, "model_comparison.png")
)
plt.close()

print(f"\nPlots saved in folder: {plot_dir}")

# ==========================================
# Example Usage
# ==========================================
sample_prediction = loaded_model.predict(
    X.iloc[:5]
)

print("\nSample Predictions:")
print(sample_prediction)