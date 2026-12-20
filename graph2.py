import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    GradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# 1. Load data & split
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

# 2. Define all 7 models
models = {
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("classifier", DecisionTreeClassifier(
            max_depth=7,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
        )),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ]),
    "HistGradientBoosting": Pipeline([
        ("classifier", HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            random_state=42,
        )),
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("classifier", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=20,
            subsample=0.8,
            random_state=42,
        )),
    ]),
    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("classifier", XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )),
    ]),
    "SVC (RBF)": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            C=1.0,
            gamma="scale",
            kernel="rbf",
            probability=True,
            random_state=42,
        )),
    ]),
    "KNN": Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(
            n_neighbors=11,
            weights="distance",
        )),
    ]),
}

# 3. Evaluate all metrics on a 0–100 scale for uniform plotting
rows = []
for name, model in models.items():
    cv_acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1).mean()
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_proba = model.predict_proba(X_test)[:, 1]

    rows.append({
        "Model": name,
        "Train Acc": accuracy_score(y_train, train_pred) * 100,
        "5-Fold CV Acc": cv_acc * 100,
        "Test Acc": accuracy_score(y_test, test_pred) * 100,
        "Precision": precision_score(y_test, test_pred, zero_division=0) * 100,
        "Recall": recall_score(y_test, test_pred, zero_division=0) * 100,
        "F1": f1_score(y_test, test_pred, zero_division=0) * 100,
        "ROC-AUC": roc_auc_score(y_test, test_proba) * 100,
    })

metrics_df = pd.DataFrame(rows).set_index("Model")
print(metrics_df.round(2))

# 4. Plot 1: Accuracy comparison (Train vs 5-Fold CV vs Test)
ax1 = metrics_df[["Train Acc", "5-Fold CV Acc", "Test Acc"]].plot(
    kind="bar",
    figsize=(12, 5),
    rot=15,
)
ax1.set_title("Accuracy Comparison Across All 7 Models (%)")
ax1.set_ylabel("Percentage (%)")
ax1.set_ylim(0, 105)
ax1.grid(axis="y", linestyle="--", alpha=0.5)
ax1.legend(loc="upper right")
for container in ax1.containers:
    ax1.bar_label(container, fmt="%.1f", padding=2, fontsize=7)
plt.tight_layout()
plt.show()

# 5. Plot 2: Test evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC x100)
ax2 = metrics_df[["Test Acc", "Precision", "Recall", "F1", "ROC-AUC"]].plot(
    kind="bar",
    figsize=(13, 5.5),
    rot=15,
)
ax2.set_title("Test Metrics & ROC-AUC (Scaled 0–100) Across All 7 Models")
ax2.set_ylabel("Score (0–100)")
ax2.set_ylim(0, 105)
ax2.grid(axis="y", linestyle="--", alpha=0.5)
ax2.legend(loc="upper right")
for container in ax2.containers:
    ax2.bar_label(container, fmt="%.1f", padding=2, fontsize=7)
plt.tight_layout()
plt.show()
