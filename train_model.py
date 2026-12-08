import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)

import matplotlib.pyplot as plt


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

print("Loading Dataset...")

df = pd.read_csv("dataset/ai4i2020.csv")

os.makedirs("models", exist_ok=True)

print("Dataset Loaded Successfully!")


# ==========================================
# STEP 2: DATA PREPROCESSING
# ==========================================

# Remove unnecessary columns
df = df.drop(columns=["UDI", "Product ID"])

# Convert categorical Type into numerical columns
df = pd.get_dummies(df, columns=["Type"], dtype=int)

# Define input features
X = df.drop(
    columns=[
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ]
)

# Define binary classification target
y = df["Machine failure"]

# Define failure type targets
failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]

y_failure = df[failure_types]

print("\nData Preprocessing Completed!")

print("Input Features:", X.columns.tolist())


# ==========================================
# STEP 3: TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Use the same split for failure type classification
y_failure_train = y_failure.loc[y_train.index]
y_failure_test = y_failure.loc[y_test.index]

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# ==========================================
# STEP 4: MACHINE FAILURE PREDICTION
# ==========================================

print("\nTraining Machine Failure Model...")

failure_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

failure_model.fit(X_train, y_train)

print("Machine Failure Model Trained!")


# ==========================================
# STEP 5: MODEL PREDICTION
# ==========================================

# Get failure probabilities
failure_probability = failure_model.predict_proba(X_test)[:, 1]

# Test different decision thresholds
thresholds = [0.50, 0.40, 0.30, 0.25, 0.20]

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in thresholds:

    predictions = (
        failure_probability >= threshold
    ).astype(int)

    print(f"\nThreshold: {threshold}")

    print("Accuracy:",
          accuracy_score(y_test, predictions))

    print("Precision:",
          precision_score(y_test, predictions, zero_division=0))

    print("Recall:",
          recall_score(y_test, predictions, zero_division=0))

    print("F1 Score:",
          f1_score(y_test, predictions, zero_division=0))


# Select threshold for final evaluation
best_threshold = 0.30

y_pred = (
    failure_probability >= best_threshold
).astype(int)

print("\nSelected Threshold:", best_threshold)


# ==========================================
# STEP 6: MODEL EVALUATION
# ==========================================

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

model_metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1_score": f1_score(y_test, y_pred, zero_division=0)
}

joblib.dump(
    model_metrics,
    "models/model_metrics.pkl"
)

joblib.dump(
    best_threshold,
    "models/decision_threshold.pkl"
)

print("Model metrics and threshold saved successfully!")
# ==========================================
# STEP 7: PROFESSIONAL CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 5))

fig.patch.set_facecolor("#0E1117")
ax.set_facecolor("#0E1117")

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Failure"]
)

display.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

ax.set_title(
    "Machine Failure Confusion Matrix",
    color="white",
    fontsize=15
)

ax.set_xlabel("Predicted Label", color="white")
ax.set_ylabel("Actual Label", color="white")

ax.tick_params(colors="white")

for text in ax.texts:
    text.set_color("black")

plt.tight_layout()

plt.savefig(
    "models/confusion_matrix.png",
    facecolor=fig.get_facecolor(),
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# STEP 8: FAILURE TYPE CLASSIFICATION
# ==========================================

print("\nTraining Failure Type Classification Model...")

failure_type_model = MultiOutputClassifier(
    RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
)

failure_type_model.fit(
    X_train,
    y_failure_train
)

print("Failure Type Model Trained!")


# ==========================================
# STEP 9: FAILURE TYPE EVALUATION
# ==========================================

failure_type_pred = failure_type_model.predict(X_test)

print("\n========== FAILURE TYPE RESULTS ==========")

for i, name in enumerate(failure_types):

    print(f"\n{name} Classification:")

    print(classification_report(
        y_failure_test.iloc[:, i],
        failure_type_pred[:, i],
        zero_division=0
    ))


print("\nOverall Multi-label Accuracy:",
      accuracy_score(y_failure_test, failure_type_pred))

print("Hamming Loss:",
      1 - np.mean(y_failure_test.values == failure_type_pred))



# ==========================================
# STEP 10: PROFESSIONAL FEATURE IMPORTANCE
# ==========================================

importance = pd.Series(
    failure_model.feature_importances_,
    index=X.columns
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))

fig.patch.set_facecolor("#0E1117")
ax.set_facecolor("#0E1117")

importance.plot(
    kind="barh",
    ax=ax
)

ax.set_title(
    "Machine Failure Feature Importance",
    color="white",
    fontsize=15
)

ax.set_xlabel("Importance", color="white")
ax.set_ylabel("Features", color="white")

ax.tick_params(colors="white")

for spine in ax.spines.values():
    spine.set_color("#64748B")

plt.tight_layout()

plt.savefig(
    "models/feature_importance.png",
    facecolor=fig.get_facecolor(),
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# STEP 11: SAVE TRAINED MODELS
# ==========================================

joblib.dump(failure_model, "models/failure_model.pkl")

joblib.dump(
    failure_type_model,
    "models/failure_type_model.pkl"
)

joblib.dump(
    list(X.columns),
    "models/feature_columns.pkl"
)

print("\n================================")
print("BOTH ML MODELS TRAINED SUCCESSFULLY!")
print("================================")

print("Models Saved in models Folder!")