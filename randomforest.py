import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline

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

# Option A: Random Forest with median imputation + missingness indicator
rf_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("classifier", RandomForestClassifier(random_state=42, n_jobs=-1)),
])

rf_grid = {
    "classifier__n_estimators": [200, 400],
    "classifier__max_depth": [None, 10, 20],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_features": ["sqrt", "log2"],
}

search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
)
search.fit(X_train, y_train)
best_model = search.best_estimator_

# Option B: HistGradientBoosting (try swapping in if you want gradient boosting)
# hgb_model = HistGradientBoostingClassifier(
#     learning_rate=0.05,
#     max_iter=300,
#     max_leaf_nodes=31,
#     min_samples_leaf=20,
#     random_state=42,
# )
# hgb_model.fit(X_train, y_train)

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
plt.title("Water Potability Confusion Matrix")
plt.tight_layout()
plt.show()