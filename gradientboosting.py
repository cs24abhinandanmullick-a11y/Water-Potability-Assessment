import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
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

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Gradient Boosting (histogram-based, native NaN support)
gb_model = HistGradientBoostingClassifier(random_state=42)

gb_grid = {
    "learning_rate": [0.03, 0.05, 0.1],
    "max_iter": [200, 300, 500],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [10, 20, 40],
    "l2_regularization": [0.0, 0.1, 1.0],
}

search = GridSearchCV(
    estimator=gb_model,
    param_grid=gb_grid,
    scoring="accuracy",  # Consider "roc_auc" or "f1" if classes are imbalanced
    cv=cv,
    n_jobs=-1,
)
search.fit(X_train, y_train)
best_model = search.best_estimator_

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]
train_pred = best_model.predict(X_train)

print("Best CV Accuracy:", round(search.best_score_ * 100, 2), "%")
print("Best Params:", search.best_params_)
print("Train Accuracy:", round(accuracy_score(y_train, train_pred) * 100, 2), "%")
print("Test Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0) * 100, 2), "%")
print("Recall:", round(recall_score(y_test, y_pred, zero_division=0) * 100, 2), "%")
print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0) * 100, 2), "%")
print("ROC-AUC:", round(roc_auc_score(y_test, y_proba), 4))

cm = confusion_matrix(y_test, y_pred)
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
plt.title("Water Potability Confusion Matrix (Gradient Boosting)")
plt.tight_layout()
plt.show()
