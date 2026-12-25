#  data were collected from Professor Kim Beom Soo's paper

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import inspect
from scipy.stats import gaussian_kde

from lazypredict.Supervised import REGRESSORS, LazyRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split

DATA = Path(__file__).parent
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")

FEATURES = ["time", "ecoli_gL", "yeast_gL", "nam_mM"]
TARGET = "nmn_mM"

# ---- Scatter plots coloured by point density: each feature vs the target -----------------------
GRAPH_OUT = Path(r"D:\R\graph")
GRAPH_OUT.mkdir(parents=True, exist_ok=True)
all_data = pd.concat([train, test], ignore_index=True)  # original rows, before oversampling


def point_density(x, y):
    """Point density from a 2D Gaussian KDE on standardised axes (0 if the KDE is singular)."""
    xy = np.vstack([(x - x.mean()) / (x.std() or 1), (y - y.mean()) / (y.std() or 1)])
    try:
        return gaussian_kde(xy)(xy)
    except np.linalg.LinAlgError:
        return np.zeros(len(x))


def density_scatter(ax, feat):
    x, y = all_data[feat].to_numpy(float), all_data[TARGET].to_numpy(float)
    d = point_density(x, y)
    order = d.argsort()  # densest points drawn last, on top
    sc = ax.scatter(x[order], y[order], c=d[order], cmap="Reds", s=22, edgecolor="none", alpha=0.9)
    ax.set_xlabel(feat)
    ax.set_ylabel(TARGET)
    ax.set_title(f"{TARGET} vs {feat}", fontweight="bold")
    ax.grid(alpha=0.2, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return sc


fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=150, layout="constrained")  # all features in one figure
for ax, feat in zip(axes.ravel(), FEATURES):
    sc = density_scatter(ax, feat)
fig.colorbar(sc, ax=axes, label="point density", shrink=0.8)
fig.savefig(GRAPH_OUT / "density_features_vs_target.png")
plt.close(fig)

# ---- Pearson correlation coefficient matrix (features + target) --------------------------------
corr = all_data[FEATURES + [TARGET]].corr(method="pearson")
corr.to_csv(GRAPH_OUT / "pearson_correlation.csv")

fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150, layout="constrained")
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)  # diverging: red = positive, blue = negative, white = 0
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.iloc[i, j]
        ax.text(j, i, f"{round(v, 2) + 0.0:.2f}", ha="center", va="center", fontsize=10,
                color="white" if abs(v) > 0.6 else "black")
ax.set_title("Pearson correlation coefficients", fontweight="bold")
fig.colorbar(im, ax=ax, label="Pearson r")
fig.savefig(GRAPH_OUT / "pearson_correlation_matrix.png")
plt.close(fig)

# ---- Exploratory plots before tuning ------------------------------------------------------------
EDA_OUT = GRAPH_OUT
RED, GREY = "#d62728", "#9e9e9e"


def eda_style(ax):
    ax.grid(alpha=0.2, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# 1. Distribution of the target (raw and log10 scale)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, layout="constrained")
axes[0].hist(all_data[TARGET], bins=40, color=RED, edgecolor="white")
axes[0].set_xlabel(TARGET)
axes[0].set_title(f"Distribution of {TARGET}", fontweight="bold")
axes[1].hist(np.log10(all_data[TARGET] + 1e-3), bins=40, color=RED, edgecolor="white")
axes[1].set_xlabel(f"log10({TARGET} + 0.001)")
axes[1].set_title(f"Distribution of {TARGET} (log scale)", fontweight="bold")
for ax in axes:
    ax.set_ylabel("count")
    eda_style(ax)
fig.savefig(EDA_OUT / "eda_target_distribution.png")
plt.close(fig)

# 2. nmn_mM over time for every condition (mean of replicates; train grey, test red)
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150, layout="constrained")
for df_, color, label in ((train, GREY, "Train conditions"), (test, RED, "Test conditions")):
    for k, (_, g) in enumerate(df_.groupby("condition_id")):
        m = g.groupby("time")[TARGET].mean()
        ax.plot(m.index, m.values, color=color, alpha=0.7 if color == RED else 0.5, linewidth=1.2,
                label=label if k == 0 else None)
ax.set_xlabel("time")
ax.set_ylabel(TARGET)
ax.set_title(f"{TARGET} over time, one line per condition", fontweight="bold")
ax.legend(frameon=False)
eda_style(ax)
fig.savefig(EDA_OUT / "eda_time_course.png")
plt.close(fig)

# 3. Train vs test distributions (does the small test set represent the train set?)
fig, axes = plt.subplots(2, 3, figsize=(13, 7), dpi=150, layout="constrained")
for ax, col in zip(axes.ravel(), FEATURES + [TARGET]):
    bins = np.histogram_bin_edges(all_data[col], bins=15)
    ax.hist(train[col], bins=bins, density=True, color=GREY, alpha=0.7, label="Train")
    ax.hist(test[col], bins=bins, density=True, color=RED, alpha=0.6, label="Test")
    ax.set_xlabel(col)
    ax.set_ylabel("density")
    ax.set_title(col, fontweight="bold")
    eda_style(ax)
axes.ravel()[0].legend(frameon=False)
axes.ravel()[-1].axis("off")
fig.savefig(EDA_OUT / "eda_train_vs_test.png")
plt.close(fig)

# 4. Missing values per column and outliers of the target at each time point
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150, layout="constrained")
miss = all_data.isna().mean().mul(100).sort_values()
axes[0].barh(miss.index, miss.values, color=RED)
axes[0].set_xlabel("missing values (%)")
axes[0].set_title("Missing values per column", fontweight="bold")
times = sorted(all_data["time"].unique())
axes[1].boxplot([all_data.loc[all_data["time"] == t, TARGET] for t in times], tick_labels=[f"{t:g}" for t in times],
                patch_artist=True, boxprops=dict(facecolor="#f4b6b6", color=RED), medianprops=dict(color="black"),
                flierprops=dict(marker="o", markerfacecolor=RED, markeredgecolor="none", markersize=4))
axes[1].set_xlabel("time")
axes[1].set_ylabel(TARGET)
axes[1].set_title(f"{TARGET} by time point (dots = outliers)", fontweight="bold")
for ax in axes:
    eda_style(ax)
fig.savefig(EDA_OUT / "eda_missing_outliers.png")
plt.close(fig)

# Split train / test first (before oversampling).
X_train, y_train = train[FEATURES], train[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]
groups_train = train["condition_id"]  # for GroupKFold so replicates stay in the same fold

# Oversample (with replacement) the conditions that have fewer rows, up to the size of the largest one.
# Only the training set is oversampled; the test set stays untouched.
max_n = groups_train.value_counts().max()
idx = np.concatenate([
    np.concatenate([g.index.to_numpy(),
                    g.sample(max_n - len(g), replace=True, random_state=42).index.to_numpy()])
    for _, g in groups_train.groupby(groups_train)
])
X_train, y_train, groups_train = X_train.loc[idx], y_train.loc[idx], groups_train.loc[idx]

# Standardisation of the numerical features.
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), FEATURES),
]).set_output(transform="pandas")

# Fit on the training set only, then apply the same transform to the test set (no leakage).
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# Load the saved LazyPredict result (D:\R\NMN_prediction\lazy_results.csv); it is sorted best first.
# To regenerate it, run LazyRegressor(...).fit(X_train, X_test, y_train, y_test) and save the table there.
LAZY_OUT = Path(r"D:\R\NMN_prediction")
LAZY_OUT.mkdir(parents=True, exist_ok=True)
lazy_models = pd.read_csv(LAZY_OUT / "lazy_results.csv", index_col=0)
print(lazy_models.head(5))

# ---- Train + tune the top 5 LazyPredict models -------------------------------------------------
GRIDS = {
    "ExtraTreesRegressor": {"n_estimators": [200, 500], "max_depth": [None, 8, 12],
                            "min_samples_leaf": [1, 2, 4], "max_features": [0.75, 1.0]},
    "RandomForestRegressor": {"n_estimators": [200, 500], "max_depth": [None, 8, 12],
                              "min_samples_leaf": [1, 2, 4], "max_features": [0.75, 1.0]},
    "BaggingRegressor": {"n_estimators": [50, 100, 200], "max_samples": [0.7, 1.0], "max_features": [0.75, 1.0]},
    "GradientBoostingRegressor": {"n_estimators": [200, 400], "max_depth": [3, 4, 5],
                                  "learning_rate": [0.03, 0.1], "min_samples_leaf": [5, 10], "subsample": [0.7, 1.0]},
    "HistGradientBoostingRegressor": {"max_depth": [3, 5, 8], "learning_rate": [0.03, 0.1, 0.2],
                                      "max_iter": [100, 200, 400], "min_samples_leaf": [5, 10, 20]},
    "XGBRegressor": {"n_estimators": [200, 400], "max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1],
                     "subsample": [0.7, 1.0]},
    "LGBMRegressor": {"n_estimators": [200, 400], "num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1],
                      "min_child_samples": [5, 10, 20]},
    "CatBoostRegressor": {"iterations": [300, 600], "depth": [4, 6, 8], "learning_rate": [0.03, 0.1]},
    "AdaBoostRegressor": {"n_estimators": [50, 100, 200], "learning_rate": [0.03, 0.1, 0.5, 1.0],
                          "loss": ["linear", "square"]},
    "ExtraTreeRegressor": {"max_depth": [None, 5, 8, 12], "min_samples_leaf": [1, 2, 5, 10],
                           "max_features": [0.75, 1.0]},
    "DecisionTreeRegressor": {"max_depth": [None, 5, 8, 12], "min_samples_leaf": [1, 2, 5, 10]},
    "KNeighborsRegressor": {"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]},
    "SVR": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.1, 1], "epsilon": [0.01, 0.1]},
    "NuSVR": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.1, 1], "nu": [0.25, 0.5, 0.75]},
    "MLPRegressor": {"hidden_layer_sizes": [(64,), (128, 64)], "alpha": [1e-4, 1e-2], "max_iter": [1000]},
}
ESTIMATORS = dict(REGRESSORS)

top5 = lazy_models.index[:5].tolist()  # LazyPredict sorts by adjusted R-squared, best first
cv = GroupKFold(n_splits=5)
tuned_rows, tuned_models, tuned_preds = [], {}, {}
for name in top5:
    est_cls = ESTIMATORS[name]
    est = est_cls(random_state=42) if "random_state" in inspect.signature(est_cls).parameters else est_cls()
    grid = GRIDS.get(name, {})
    if grid:
        gs = GridSearchCV(est, grid, cv=cv, scoring="r2", n_jobs=-1)
        gs.fit(X_train, y_train, groups=groups_train)
        model, cv_r2, params = gs.best_estimator_, gs.best_score_, gs.best_params_
    else:  # no grid defined for this model: train with default hyperparameters
        model = est.fit(X_train, y_train)
        cv_r2, params = np.nan, {}
    pred = model.predict(X_test)
    tuned_models[name], tuned_preds[name] = model, pred
    tuned_rows.append({
        "model": name, "CV_R2": cv_r2,
        "R2_test": r2_score(y_test, pred),
        "RMSE_test": mean_squared_error(y_test, pred) ** 0.5,
        "MAE_test": mean_absolute_error(y_test, pred),
        "best_params": params,
    })
    print(tuned_rows[-1])

tuned_results = pd.DataFrame(tuned_rows).sort_values("R2_test", ascending=False)
tuned_results.to_csv(LAZY_OUT / "top5_tuned_results.csv", index=False)
pd.DataFrame({"actual": y_test.to_numpy(), **tuned_preds}).to_csv(LAZY_OUT / "top5_test_predictions.csv", index=False)
for name, model in tuned_models.items():
    joblib.dump(model, LAZY_OUT / f"{name}.joblib")
joblib.dump(preprocessor, LAZY_OUT / "preprocessor.joblib")
print(tuned_results.drop(columns="best_params").round(4).to_string(index=False))

# ---- Prediction performance: predicted vs actual nmn_mM for the top-5 models -------------------
fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), dpi=150, layout="constrained")
lim = max(y_train.max(), y_test.max(), *[p.max() for p in tuned_preds.values()]) * 1.05
for ax, row in zip(axes.ravel(), tuned_results.itertuples()):
    model = tuned_models[row.model]
    r2_train = r2_score(y_train, model.predict(X_train))
    ax.scatter(y_train, model.predict(X_train), s=14, color="#2ca02c", alpha=0.5, edgecolor="none", label="Train")
    ax.scatter(y_test, tuned_preds[row.model], s=24, color="#d62728", alpha=0.8, edgecolor="none", label="Test")
    ax.plot([0, lim], [0, lim], color="black", linewidth=1, linestyle="--")  # perfect prediction
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(f"Actual {TARGET}")
    ax.set_ylabel(f"Predicted {TARGET}")
    ax.set_title(row.model, fontweight="bold")
    ax.text(0.04, 0.96, f"R² train = {r2_train:.3f}\nR² test = {row.R2_test:.3f}\nRMSE test = {row.RMSE_test:.3f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="#cccccc"))
    ax.grid(alpha=0.2, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
handles, labels = axes.ravel()[0].get_legend_handles_labels()
axes.ravel()[-1].axis("off")
axes.ravel()[-1].legend(handles, labels, loc="center", fontsize=12, markerscale=2, frameon=False)
fig.savefig(GRAPH_OUT / "prediction_performance_top5.png")
plt.close(fig)

# ---- Feature importance (permutation importance on the test set, drop in R² when a feature is shuffled)
# Permutation importance works for every model (HistGradientBoosting has no feature_importances_).
imp_rows = []
fig, axes = plt.subplots(2, 3, figsize=(14, 7), dpi=150, layout="constrained")
for ax, row in zip(axes.ravel(), tuned_results.itertuples()):
    pi = permutation_importance(tuned_models[row.model], X_test, y_test, scoring="r2",
                                n_repeats=30, random_state=42, n_jobs=-1)
    imp = pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean, "std": pi.importances_std})
    imp.insert(0, "model", row.model)
    imp_rows.append(imp)
    imp = imp.sort_values("importance")
    ax.barh(imp["feature"], imp["importance"], xerr=imp["std"], color="#d62728", ecolor="#555555", capsize=3)
    ax.set_title(row.model, fontweight="bold")
    ax.set_xlabel("Permutation importance (drop in R²)")
    ax.grid(axis="x", alpha=0.2, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes.ravel()[-1].axis("off")
fig.savefig(GRAPH_OUT / "feature_importance_top5.png")
plt.close(fig)
pd.concat(imp_rows).to_csv(GRAPH_OUT / "feature_importance_top5.csv", index=False)
