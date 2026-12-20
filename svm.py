import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

df = pd.read_csv("water_potability.csv")

X = df.drop("Potability", axis=1)
y = df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
    ("classifier", SVC(probability=True, random_state=42)),
])

param_grid = [
    {
        "classifier__kernel": ["rbf"],
        "classifier__C": [0.1, 1, 10, 50],
        "classifier__gamma": ["scale", "auto", 0.01, 0.1],
    },
    {
        "classifier__kernel": ["linear"],
        "classifier__C": [0.1, 1, 10],
    },
]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

model = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=0,
)

model.fit(X_train, y_train)
best_svm = model.best_estimator_

y_pred = best_svm.predict(X_test)
y_proba = best_svm.predict_proba(X_test)[:, 1]
train_pred = best_svm.predict(X_train)

print("\n============ SVM EVALUATION ============")
print("Best Parameters:", model.best_params_)
print("Best Cross-Validation Accuracy:", round(model.best_score_ * 100, 2), "%")
print("Training Accuracy:", round(accuracy_score(y_train, train_pred) * 100, 2), "%")
print("Testing Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0) * 100, 2), "%")
print("Recall:", round(recall_score(y_test, y_pred, zero_division=0) * 100, 2), "%")
print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0) * 100, 2), "%")
print("ROC-AUC:", round(roc_auc_score(y_test, y_proba), 4))
print("========================================")

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Potable", "Potable"],
    yticklabels=["Not Potable", "Potable"],
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("SVM — Water Potability Confusion Matrix")
plt.tight_layout()
plt.show()