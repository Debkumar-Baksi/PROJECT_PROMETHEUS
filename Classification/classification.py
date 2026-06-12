import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns


file_path = input("Enter CSV file path: ")

df = pd.read_csv(file_path)

print("\nAvailable Columns:")
for i, col in enumerate(df.columns):
    print(f"{i+1}. {col}")

target_column = input("\nEnter target column name: ")

if target_column not in df.columns:
    raise ValueError("Target column not found!")

X = df.drop(columns=[target_column])
y = df[target_column]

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


models = {
    "LogisticRegression": LogisticRegression(
        max_iter=5000
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "GradientBoosting": GradientBoostingClassifier(
        random_state=42
    ),
    "SVM": SVC(
        probability=True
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

    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(
        y_test,
        preds,
        average='weighted',
        zero_division=0
    )
    recall = recall_score(
        y_test,
        preds,
        average='weighted',
        zero_division=0
    )
    f1 = f1_score(
        y_test,
        preds,
        average='weighted',
        zero_division=0
    )

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1
    ])

    print(name)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print("-" * 40)

    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_name = name

model_filename = f"best_classification_model_{best_name}.pkl"

with open(model_filename, "wb") as f:
    pickle.dump(best_model, f)

print(f"\nBest Model: {best_name}")
print(f"Best F1 Score: {best_score:.4f}")
print(f"Saved as: {model_filename}")


with open(model_filename, "rb") as f:
    loaded_model = pickle.load(f)

predictions = loaded_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test,
    predictions,
    average='weighted',
    zero_division=0
)
recall = recall_score(
    y_test,
    predictions,
    average='weighted',
    zero_division=0
)
f1 = f1_score(
    y_test,
    predictions,
    average='weighted',
    zero_division=0
)

print("\nLoaded Model Evaluation")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report")
print(classification_report(y_test, predictions))


plot_dir = "classification_plots"
os.makedirs(plot_dir, exist_ok=True)

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig(
    os.path.join(plot_dir, "confusion_matrix.png")
)
plt.close()


results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ]
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="F1"
)

plt.title("Model Comparison (F1 Score)")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig(
    os.path.join(plot_dir, "model_comparison.png")
)
plt.close()


plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Model Comparison (Accuracy)")
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig(
    os.path.join(plot_dir, "accuracy_comparison.png")
)
plt.close()

print(f"\nPlots saved in folder: {plot_dir}")

sample_predictions = loaded_model.predict(
    X.iloc[:5]
)

print("\nSample Predictions:")
print(sample_predictions)