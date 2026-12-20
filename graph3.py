import numpy as np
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

# Sort models from lowest performing to highest performing based on Test Acc
metrics_df = (
    pd.DataFrame(rows)
    .set_index("Model")
    .sort_values(by="Test Acc", ascending=True)
)
print(metrics_df.round(2))


def add_ogive_curve(ax, x_positions, y_values, label="Test Accuracy Ogive Curve"):
    """Draw a smooth ogive-like (S-shaped) curve connecting ordered accuracy points."""
    x_arr = np.asarray(x_positions, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)

    x_smooth = np.linspace(x_arr.min(), x_arr.max(), 300)
    try:
        from scipy.interpolate import PchipInterpolator
        y_smooth = PchipInterpolator(x_arr, y_arr)(x_smooth)
    except ImportError:
        # Smooth cosine-eased segment interpolation fallback (no external dependency)
        y_smooth = np.empty_like(x_smooth)
        for i in range(len(x_arr) - 1):
            mask = (x_smooth >= x_arr[i]) & (x_smooth <= x_arr[i + 1])
            t = (x_smooth[mask] - x_arr[i]) / (x_arr[i + 1] - x_arr[i])
            ease = 0.5 - 0.5 * np.cos(np.pi * t)
            y_smooth[mask] = y_arr[i] + (y_arr[i + 1] - y_arr[i]) * ease
        y_smooth[-1] = y_arr[-1]

    ax.plot(
        x_smooth,
        y_smooth,
        color="#C0392B",
        linewidth=2.5,
        linestyle="-",
        label=label,
        zorder=5,
    )
    ax.scatter(
        x_arr,
        y_arr,
        color="#C0392B",
        s=45,
        edgecolor="white",
        linewidth=1.0,
        zorder=6,
    )


# 4. Plot 1: Accuracy comparison (sorted Low -> High by Test Acc) + Ogive curve
acc_cols = ["Train Acc", "5-Fold CV Acc", "Test Acc"]
ax1 = metrics_df[acc_cols].plot(
    kind="bar",
    figsize=(12.5, 5.5),
    rot=15,
    width=0.72,
)
ax1.set_title("Accuracy Comparison (Low to High Test Accuracy) with Ogive Curve")
ax1.set_xlabel("Models (Ordered Low → High by Test Accuracy)")
ax1.set_ylabel("Percentage (%)")
ax1.set_ylim(0, 108)
ax1.grid(axis="y", linestyle="--", alpha=0.5)

for container in ax1.containers:
    ax1.bar_label(container, fmt="%.1f", padding=2, fontsize=7.5)

# Compute x-center of the "Test Acc" bar inside each grouped bar cluster
n_cols = len(acc_cols)
test_col_idx = acc_cols.index("Test Acc")
bar_width = ax1.containers[0][0].get_width()
group_centers = np.arange(len(metrics_df))
test_bar_centers = group_centers + (test_col_idx - (n_cols - 1) / 2.0) * bar_width

add_ogive_curve(ax1, test_bar_centers, metrics_df["Test Acc"].values)

handles, labels = ax1.get_legend_handles_labels()
ax1.legend(handles, labels, loc="upper left", ncol=2, frameon=True)
plt.tight_layout()
plt.show()

# 5. Plot 2: Test evaluation metrics (sorted Low -> High by Test Acc) + Ogive curve
test_cols = ["Test Acc", "Precision", "Recall", "F1", "ROC-AUC"]
ax2 = metrics_df[test_cols].plot(
    kind="bar",
    figsize=(13.5, 5.8),
    rot=15,
    width=0.76,
)
ax2.set_title("Test Metrics & ROC-AUC (Low to High Test Accuracy) with Ogive Curve")
ax2.set_xlabel("Models (Ordered Low → High by Test Accuracy)")
ax2.set_ylabel("Score (0–100)")
ax2.set_ylim(0, 108)
ax2.grid(axis="y", linestyle="--", alpha=0.5)

for container in ax2.containers:
    ax2.bar_label(container, fmt="%.1f", padding=2, fontsize=7.5)

n_test_cols = len(test_cols)
test_idx_2 = test_cols.index("Test Acc")
bar_width_2 = ax2.containers[0][0].get_width()
test_bar_centers_2 = group_centers + (test_idx_2 - (n_test_cols - 1) / 2.0) * bar_width_2

add_ogive_curve(ax2, test_bar_centers_2, metrics_df["Test Acc"].values)

handles2, labels2 = ax2.get_legend_handles_labels()
ax2.legend(handles2, labels2, loc="upper left", ncol=3, frameon=True)
plt.tight_layout()
plt.show()
