"""
CRM Data Imputation Pipeline
Filling in the Blanks: Using ML to Complete Missing CRM Data
Team: Raghav Paratkar (rp1326), Ruthvik Atte (ra1064)
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, mean_squared_error, mean_absolute_error
)
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from xgboost import XGBClassifier, XGBRegressor

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
RANDOM_STATE = 42
MASK_RATES = [0.10, 0.25, 0.40]

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — LOAD AND CLEAN DATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 1: LOAD AND CLEAN DATA")
print("=" * 70)

pipe = pd.read_csv("data/sales_pipeline.csv")
acct = pd.read_csv("data/accounts.csv")
teams = pd.read_csv("data/sales_teams.csv")
prods = pd.read_csv("data/products.csv")

# Merge supporting tables
df = pipe.merge(
    acct[["account", "sector", "office_location"]],
    on="account", how="left"
).merge(
    teams[["sales_agent", "regional_office"]],
    on="sales_agent", how="left"
).merge(
    prods[["product", "series"]],
    on="product", how="left"
)

# Drop ID / date columns — not useful for imputation modelling
df.drop(columns=["opportunity_id", "engage_date", "close_date"], inplace=True)

# Rename 'account' → 'account_name' to match proposal language
df.rename(columns={"account": "account_name"}, inplace=True)

# Standardise column types
CATEGORICAL_COLS = ["sales_agent", "product", "account_name", "deal_stage",
                    "sector", "office_location", "regional_office", "series"]
NUMERIC_COLS = ["close_value"]

for c in CATEGORICAL_COLS:
    df[c] = df[c].astype("category")

print("Final merged shape:", df.shape)
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nDtype summary:")
print(df.dtypes)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — FREQUENCY ENCODING (high-cardinality categoricals)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 2: FREQUENCY ENCODING")
print("=" * 70)

HIGH_CARD_THRESHOLD = 20
high_card_cols = [c for c in CATEGORICAL_COLS if df[c].nunique() > HIGH_CARD_THRESHOLD]
low_card_cols  = [c for c in CATEGORICAL_COLS if df[c].nunique() <= HIGH_CARD_THRESHOLD]

print(f"High-cardinality (freq encoded): {high_card_cols}")
print(f"Low-cardinality  (label encoded): {low_card_cols}")

# We build a fully numeric working copy for imputers
# Store frequency maps fitted on the full dataset (will be re-fitted on train later)
freq_maps_global = {}
for c in high_card_cols:
    freq_maps_global[c] = df[c].value_counts(normalize=True)

label_encoders_global = {}
for c in low_card_cols:
    le = LabelEncoder()
    non_null = df[c].dropna().astype(str)
    le.fit(non_null)
    label_encoders_global[c] = le

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — IDENTIFY STRUCTURAL MISSINGNESS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 3: STRUCTURAL MISSINGNESS")
print("=" * 70)

# close_value is structurally null for Engaging and Prospecting deals
structural_mask = (df["deal_stage"].isin(["Engaging", "Prospecting"])) & (df["close_value"].isnull())
print(f"Structurally missing close_value rows: {structural_mask.sum()}")
print("These rows will be excluded from imputation training for close_value.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — TRAIN / VALIDATION / TEST SPLIT (70 / 15 / 15)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 4: DATA SPLIT")
print("=" * 70)

df_train_val, df_test = train_test_split(df, test_size=0.15, random_state=RANDOM_STATE)
df_train, df_val    = train_test_split(df_train_val, test_size=0.15 / 0.85,
                                       random_state=RANDOM_STATE)

print(f"Train:      {len(df_train):5d} rows")
print(f"Validation: {len(df_val):5d} rows")
print(f"Test:       {len(df_test):5d} rows")

# Save a clean copy of test ground truth (original values before masking)
df_test_orig = df_test.copy()

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: build numeric feature matrix
# ─────────────────────────────────────────────────────────────────────────────

ALL_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def encode_df(data: pd.DataFrame, freq_maps: dict, label_encs: dict) -> pd.DataFrame:
    """Return a fully numeric DataFrame; preserves NaN positions."""
    out = pd.DataFrame(index=data.index)
    for c in NUMERIC_COLS:
        out[c] = pd.to_numeric(data[c], errors="coerce")
    for c in high_card_cols:
        fmap = freq_maps[c]
        out[c] = data[c].astype(str).map(fmap).where(data[c].notna(), other=np.nan)
    for c in low_card_cols:
        le = label_encs[c]
        known = set(le.classes_)
        def _enc(v):
            if pd.isna(v):
                return np.nan
            s = str(v)
            return le.transform([s])[0] if s in known else np.nan
        out[c] = data[c].apply(_enc)
    # Ensure all columns are float (required by imputers and MI functions)
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def decode_col(encoded_vals, col, freq_maps, label_encs, original_series):
    """Decode a single imputed column back to original dtype."""
    if col in NUMERIC_COLS:
        return encoded_vals  # already numeric

    if col in high_card_cols:
        # nearest-neighbour decode: find category whose freq is closest
        fmap = freq_maps[col]
        cats = list(fmap.index)
        freqs = np.array([fmap[c] for c in cats])
        def _decode_freq(v):
            if pd.isna(v):
                return np.nan
            idx = np.argmin(np.abs(freqs - v))
            return cats[idx]
        return pd.Series(encoded_vals, index=original_series.index).apply(_decode_freq)

    if col in low_card_cols:
        le = label_encs[col]
        def _decode_le(v):
            if pd.isna(v):
                return np.nan
            idx = int(round(v))
            idx = max(0, min(idx, len(le.classes_) - 1))
            return le.classes_[idx]
        return pd.Series(encoded_vals, index=original_series.index).apply(_decode_le)


# Fit encoders on train set only
freq_maps_train = {}
for c in high_card_cols:
    freq_maps_train[c] = df_train[c].value_counts(normalize=True)

label_encs_train = {}
for c in low_card_cols:
    le = LabelEncoder()
    non_null = df_train[c].dropna().astype(str)
    le.fit(non_null)
    label_encs_train[c] = le

X_train_enc = encode_df(df_train, freq_maps_train, label_encs_train)
X_test_enc  = encode_df(df_test,  freq_maps_train, label_encs_train)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — MISSINGNESS HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 5: MISSINGNESS HEATMAP")
print("=" * 70)

miss_mat = df[ALL_COLS].isnull().astype(int)
miss_corr = miss_mat.T.dot(miss_mat)  # co-occurrence matrix
# Normalise by diagonal (self-missingness)
diag = np.diag(miss_corr.values).astype(float)
diag[diag == 0] = 1
miss_corr_norm = miss_corr.values / diag[:, None]

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    pd.DataFrame(miss_corr_norm, index=ALL_COLS, columns=ALL_COLS),
    annot=True, fmt=".2f", cmap="YlOrRd", vmin=0, vmax=1,
    linewidths=0.5, ax=ax
)
ax.set_title("Missingness Co-occurrence Heatmap\n(fraction of col-A missing rows where col-B is also missing)")
plt.tight_layout()
fig.savefig(f"{RESULTS_DIR}/missingness_heatmap.png", dpi=150)
plt.close(fig)
print("Saved: results/missingness_heatmap.png")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — MUTUAL INFORMATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 6: MUTUAL INFORMATION SCORES")
print("=" * 70)

# Imputation targets we care about
IMPUTE_TARGETS_CAT = ["product", "deal_stage", "sector", "office_location"]
IMPUTE_TARGETS_NUM = ["close_value"]
IMPUTE_TARGETS = IMPUTE_TARGETS_CAT + IMPUTE_TARGETS_NUM

mi_results = {}
X_enc_full = encode_df(df, freq_maps_global, label_encoders_global)

for target in IMPUTE_TARGETS:
    feature_cols = [c for c in ALL_COLS if c != target]
    Xf = X_enc_full[feature_cols].copy()
    yt = X_enc_full[target].copy()

    # Only rows where both target and all features are non-null
    valid = yt.notna() & Xf.notna().all(axis=1)
    Xf_v = Xf[valid].fillna(Xf[valid].median())
    yt_v = yt[valid]

    if len(yt_v) < 10:
        mi_results[target] = pd.Series(0, index=feature_cols)
        continue

    if target in IMPUTE_TARGETS_CAT:
        mi = mutual_info_classif(Xf_v, yt_v, random_state=RANDOM_STATE)
    else:
        mi = mutual_info_regression(Xf_v, yt_v, random_state=RANDOM_STATE)

    mi_results[target] = pd.Series(mi, index=feature_cols).sort_values(ascending=False)
    print(f"\n  MI scores → {target}:")
    print(mi_results[target].to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    mi_results[target].plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title(f"Mutual Information: features → {target}")
    ax.set_ylabel("MI score")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/mi_{target}.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: results/mi_{target}.png")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — MASKING (TEST SET ONLY, MCAR)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 7: MCAR MASKING")
print("=" * 70)

# Columns eligible for masking (those that have any real values in test)
MASKABLE_COLS = [c for c in IMPUTE_TARGETS if df_test_orig[c].notna().any()]
print("Maskable target columns:", MASKABLE_COLS)

rng = np.random.default_rng(RANDOM_STATE)

def apply_mcar_mask(df_in: pd.DataFrame, rate: float, cols: list, rng) -> pd.DataFrame:
    """Return a copy of df_in with MCAR masking at `rate` on eligible positions."""
    df_m = df_in.copy()
    for col in cols:
        # Only mask positions that are NOT structurally missing
        if col == "close_value":
            eligible_idx = df_m.index[
                ~(df_m["deal_stage"].isin(["Engaging", "Prospecting"]) & df_m[col].isnull())
                & df_m[col].notna()
            ]
        else:
            eligible_idx = df_m.index[df_m[col].notna()]

        n_mask = int(len(eligible_idx) * rate)
        chosen = rng.choice(eligible_idx, size=n_mask, replace=False)
        df_m.loc[chosen, col] = np.nan
    return df_m

masked_test = {}
for rate in MASK_RATES:
    masked_test[rate] = apply_mcar_mask(df_test_orig, rate, MASKABLE_COLS, rng)
    print(f"  Rate {int(rate*100):3d}%: masked counts per col →",
          {c: int(masked_test[rate][c].isnull().sum()) for c in MASKABLE_COLS})

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — IMPUTATION METHODS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 8: IMPUTATION METHODS")
print("=" * 70)

# ── Shared: exclude structurally-missing rows from train for close_value ──
struct_rows = X_train_enc.index[
    df_train["deal_stage"].isin(["Engaging", "Prospecting"]) &
    df_train["close_value"].isnull()
]
X_train_no_struct = X_train_enc.drop(index=struct_rows)


def run_imputation(method_name: str, df_masked: pd.DataFrame) -> pd.DataFrame:
    """
    Given a masked test DataFrame, apply the specified imputation method and
    return a DataFrame with imputed values (same shape, same index).
    """
    X_masked_enc = encode_df(df_masked, freq_maps_train, label_encs_train)
    result = df_masked.copy()

    # ── METHOD 1: Baseline (mean/mode) ──────────────────────────────────────
    if method_name == "Baseline":
        for col in IMPUTE_TARGETS_NUM:
            fill_val = X_train_no_struct[col].mean()
            missing_idx = result.index[result[col].isnull() & ~(
                result["deal_stage"].isin(["Engaging", "Prospecting"]))]
            result.loc[missing_idx, col] = fill_val

        for col in IMPUTE_TARGETS_CAT:
            fill_val = df_train[col].mode()[0]
            missing_idx = result.index[result[col].isnull()]
            result.loc[missing_idx, col] = fill_val

        return result

    # ── METHOD 2: MICE (IterativeImputer + BayesianRidge) ───────────────────
    if method_name == "MICE":
        imp = IterativeImputer(
            estimator=BayesianRidge(),
            max_iter=10,
            random_state=RANDOM_STATE,
            tol=1e-3
        )
        imp.fit(X_train_no_struct)
        X_imp = imp.transform(X_masked_enc)
        X_imp_df = pd.DataFrame(X_imp, index=X_masked_enc.index, columns=X_masked_enc.columns)

        for col in IMPUTE_TARGETS_NUM:
            missing_idx = result.index[result[col].isnull() & ~(
                result["deal_stage"].isin(["Engaging", "Prospecting"]))]
            result.loc[missing_idx, col] = X_imp_df.loc[missing_idx, col]

        for col in IMPUTE_TARGETS_CAT:
            missing_idx = result.index[result[col].isnull()]
            decoded = decode_col(X_imp_df.loc[missing_idx, col].values, col,
                                 freq_maps_train, label_encs_train, result.loc[missing_idx, col])
            result.loc[missing_idx, col] = decoded.values

        return result

    # ── METHOD 3: MissForest (RF per column) ────────────────────────────────
    if method_name == "MissForest":
        result_enc = X_masked_enc.copy()
        # Start with median/mode fill for initial pass
        for col in X_train_no_struct.columns:
            med = X_train_no_struct[col].median()
            result_enc[col] = result_enc[col].fillna(med)

        MAX_ITER = 5
        for iteration in range(MAX_ITER):
            prev = result_enc.copy()
            for col in IMPUTE_TARGETS:
                feature_cols_mf = [c for c in X_masked_enc.columns if c != col]
                # Determine original missing positions
                orig_missing = X_masked_enc[col].isnull()
                if not orig_missing.any():
                    continue

                # Train on non-missing train rows (for this column)
                if col == "close_value":
                    train_valid = X_train_no_struct[col].notna()
                    Xtr = X_train_no_struct.loc[train_valid, feature_cols_mf].fillna(
                        X_train_no_struct.loc[train_valid, feature_cols_mf].median())
                    ytr = X_train_no_struct.loc[train_valid, col]
                    model = RandomForestRegressor(n_estimators=50, random_state=RANDOM_STATE, n_jobs=-1)
                else:
                    train_valid = X_train_no_struct[col].notna()
                    Xtr = X_train_no_struct.loc[train_valid, feature_cols_mf].fillna(
                        X_train_no_struct.loc[train_valid, feature_cols_mf].median())
                    ytr = X_train_no_struct.loc[train_valid, col]
                    model = RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE, n_jobs=-1)

                if len(ytr) < 5:
                    continue

                model.fit(Xtr, ytr)
                X_pred_rows = result_enc.loc[orig_missing, feature_cols_mf].fillna(
                    result_enc.loc[orig_missing, feature_cols_mf].median())
                result_enc.loc[orig_missing, col] = model.predict(X_pred_rows)

            # Check convergence
            diff = (result_enc - prev).abs().sum().sum()
            if diff < 1e-3:
                break

        # Decode back into result
        for col in IMPUTE_TARGETS_NUM:
            missing_idx = result.index[result[col].isnull() & ~(
                result["deal_stage"].isin(["Engaging", "Prospecting"]))]
            result.loc[missing_idx, col] = result_enc.loc[missing_idx, col]

        for col in IMPUTE_TARGETS_CAT:
            missing_idx = result.index[result[col].isnull()]
            decoded = decode_col(result_enc.loc[missing_idx, col].values, col,
                                 freq_maps_train, label_encs_train, result.loc[missing_idx, col])
            result.loc[missing_idx, col] = decoded.values

        return result

    # ── METHOD 4: XGBoost (one model per target column) ─────────────────────
    if method_name == "XGBoost":
        for col in IMPUTE_TARGETS:
            feature_cols_xgb = [c for c in X_train_no_struct.columns if c != col]
            missing_test_idx = result.index[result[col].isnull()]
            if col == "close_value":
                missing_test_idx = missing_test_idx[
                    ~result.loc[missing_test_idx, "deal_stage"].isin(["Engaging", "Prospecting"])
                ]

            if len(missing_test_idx) == 0:
                continue

            # Train (use the correct base frame to avoid index misalignment)
            if col == "close_value":
                train_base  = X_train_no_struct
            else:
                train_base  = X_train_enc

            train_valid = train_base[col].notna()
            Xtr = train_base.loc[train_valid, feature_cols_xgb]
            ytr = train_base.loc[train_valid, col]

            if len(ytr) < 5:
                continue

            if col in IMPUTE_TARGETS_NUM:
                model = XGBRegressor(
                    n_estimators=100, max_depth=5, learning_rate=0.1,
                    random_state=RANDOM_STATE, n_jobs=-1,
                    tree_method="hist", verbosity=0
                )
            else:
                n_classes = int(ytr.nunique())
                model = XGBClassifier(
                    n_estimators=100, max_depth=5, learning_rate=0.1,
                    random_state=RANDOM_STATE, n_jobs=-1,
                    tree_method="hist", verbosity=0,
                    num_class=n_classes if n_classes > 2 else None,
                    objective="multi:softmax" if n_classes > 2 else "binary:logistic",
                    use_label_encoder=False, eval_metric="mlogloss" if n_classes > 2 else "logloss"
                )

            model.fit(Xtr, ytr)

            X_pred_rows = X_masked_enc.loc[missing_test_idx, feature_cols_xgb]
            preds = model.predict(X_pred_rows)

            if col in IMPUTE_TARGETS_NUM:
                result.loc[missing_test_idx, col] = preds
            else:
                decoded = decode_col(preds, col, freq_maps_train, label_encs_train,
                                     result.loc[missing_test_idx, col])
                result.loc[missing_test_idx, col] = decoded.values

        return result

    raise ValueError(f"Unknown method: {method_name}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 (EXEC) — Run all method × rate combinations
# ─────────────────────────────────────────────────────────────────────────────
METHODS = ["Baseline", "MICE", "MissForest", "XGBoost"]

imputed_results = {}  # (method, rate) → imputed DataFrame
for method in METHODS:
    print(f"\n  Running: {method}")
    for rate in MASK_RATES:
        print(f"    mask rate {int(rate*100)}% ...", end=" ", flush=True)
        imputed_results[(method, rate)] = run_imputation(method, masked_test[rate])
        print("done")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — IMPUTATION EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 9: IMPUTATION EVALUATION (RMSE, MAE, Accuracy, F1)")
print("=" * 70)

eval_records = []

for method in METHODS:
    for rate in MASK_RATES:
        imp_df   = imputed_results[(method, rate)]
        mask_df  = masked_test[rate]
        orig_df  = df_test_orig

        for col in IMPUTE_TARGETS:
            # Positions that were artificially masked (originally observed, now null)
            was_masked = mask_df[col].isnull() & orig_df[col].notna()
            if col == "close_value":
                was_masked = was_masked & ~(
                    orig_df["deal_stage"].isin(["Engaging", "Prospecting"])
                )

            if was_masked.sum() == 0:
                continue

            y_true = orig_df.loc[was_masked, col]
            y_pred = imp_df.loc[was_masked, col]

            # Drop any positions where imputation also produced NaN
            valid = y_pred.notna()
            y_true = y_true[valid]
            y_pred = y_pred[valid]

            if len(y_true) == 0:
                continue

            row = {"method": method, "mask_rate": int(rate * 100), "column": col}

            if col in NUMERIC_COLS:
                row["RMSE"]     = np.sqrt(mean_squared_error(y_true, y_pred))
                row["MAE"]      = mean_absolute_error(y_true, y_pred)
                row["Accuracy"] = np.nan
                row["F1"]       = np.nan
            else:
                y_true_s = y_true.astype(str)
                y_pred_s = y_pred.astype(str)
                row["RMSE"]     = np.nan
                row["MAE"]      = np.nan
                row["Accuracy"] = accuracy_score(y_true_s, y_pred_s)
                row["F1"]       = f1_score(y_true_s, y_pred_s, average="macro", zero_division=0)

            eval_records.append(row)

eval_df = pd.DataFrame(eval_records)

# ── Print results table ──────────────────────────────────────────────────────
for col in IMPUTE_TARGETS:
    sub = eval_df[eval_df["column"] == col].pivot_table(
        index="method",
        columns="mask_rate",
        values=["RMSE", "MAE", "Accuracy", "F1"]
    )
    print(f"\n{'─'*60}")
    print(f"  Column: {col}")
    print(f"{'─'*60}")
    print(sub.to_string())

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9b — LINE PLOTS: metric vs missingness rate
# ─────────────────────────────────────────────────────────────────────────────
RATE_LABELS = [10, 25, 40]
PALETTE = {"Baseline": "#e07b39", "MICE": "#4c78a8", "MissForest": "#54a24b", "XGBoost": "#b279a2"}

for col in IMPUTE_TARGETS_CAT:
    sub = eval_df[eval_df["column"] == col]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["Accuracy", "F1"]):
        for method in METHODS:
            vals = sub[sub["method"] == method].sort_values("mask_rate")[metric].values
            ax.plot(RATE_LABELS[:len(vals)], vals, marker="o",
                    label=method, color=PALETTE[method])
        ax.set_title(f"{col} — {metric} vs Missingness Rate")
        ax.set_xlabel("Mask Rate (%)")
        ax.set_ylabel(metric)
        ax.legend()
        ax.set_xticks(RATE_LABELS)
    plt.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/lineplot_cat_{col}.png", dpi=150)
    plt.close(fig)
    print(f"Saved: results/lineplot_cat_{col}.png")

for col in IMPUTE_TARGETS_NUM:
    sub = eval_df[eval_df["column"] == col]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["RMSE", "MAE"]):
        for method in METHODS:
            vals = sub[sub["method"] == method].sort_values("mask_rate")[metric].values
            ax.plot(RATE_LABELS[:len(vals)], vals, marker="o",
                    label=method, color=PALETTE[method])
        ax.set_title(f"{col} — {metric} vs Missingness Rate")
        ax.set_xlabel("Mask Rate (%)")
        ax.set_ylabel(metric)
        ax.legend()
        ax.set_xticks(RATE_LABELS)
    plt.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/lineplot_num_{col}.png", dpi=150)
    plt.close(fig)
    print(f"Saved: results/lineplot_num_{col}.png")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — DOWNSTREAM EVALUATION (predict deal_stage)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 10: DOWNSTREAM EVALUATION — predict deal_stage")
print("=" * 70)

DOWNSTREAM_TARGET = "deal_stage"
DOWNSTREAM_FEATURES = [c for c in ALL_COLS if c != DOWNSTREAM_TARGET]


def build_downstream_Xy(data: pd.DataFrame, freq_maps, label_encs):
    """Encode data and return (X, y) dropping rows where target is null."""
    enc = encode_df(data, freq_maps, label_encs)
    valid = enc[DOWNSTREAM_TARGET].notna()
    X = enc.loc[valid, DOWNSTREAM_FEATURES].fillna(enc.loc[valid, DOWNSTREAM_FEATURES].median())
    y = enc.loc[valid, DOWNSTREAM_TARGET]
    return X, y


# Fit label encoder for deal_stage on train
le_ds = label_encs_train[DOWNSTREAM_TARGET]

X_train_ds, y_train_ds = build_downstream_Xy(df_train, freq_maps_train, label_encs_train)

downstream_records = []

# a) Fully complete data (upper bound) — train and test on complete-only rows
complete_test  = df_test_orig.dropna(subset=ALL_COLS)
complete_train = df_train.dropna(subset=ALL_COLS)

rf_complete = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
Xtr_c, ytr_c = build_downstream_Xy(complete_train, freq_maps_train, label_encs_train)
Xte_c, yte_c = build_downstream_Xy(complete_test,  freq_maps_train, label_encs_train)
if len(Xtr_c) > 0 and len(Xte_c) > 0:
    rf_complete.fit(Xtr_c, ytr_c)
    pred_c = rf_complete.predict(Xte_c)
    downstream_records.append({
        "condition": "Complete Data (upper bound)",
        "mask_rate": "-",
        "Accuracy": accuracy_score(yte_c, pred_c),
        "F1": f1_score(yte_c, pred_c, average="macro", zero_division=0)
    })

# b) Drop missing rows
rf_drop = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
rf_drop.fit(X_train_ds, y_train_ds)

for rate in MASK_RATES:
    test_drop = masked_test[rate].dropna(subset=DOWNSTREAM_FEATURES)
    Xte_d, yte_d = build_downstream_Xy(test_drop, freq_maps_train, label_encs_train)
    if len(Xte_d) == 0:
        continue
    pred_d = rf_drop.predict(Xte_d)
    downstream_records.append({
        "condition": "Drop Missing",
        "mask_rate": int(rate * 100),
        "Accuracy": accuracy_score(yte_d, pred_d),
        "F1": f1_score(yte_d, pred_d, average="macro", zero_division=0)
    })

# c) Imputed by each method
for method in METHODS:
    for rate in MASK_RATES:
        imp_df = imputed_results[(method, rate)]
        Xte_i, yte_i = build_downstream_Xy(imp_df, freq_maps_train, label_encs_train)
        if len(Xte_i) == 0:
            continue
        pred_i = rf_drop.predict(Xte_i)
        downstream_records.append({
            "condition": f"Imputed: {method}",
            "mask_rate": int(rate * 100),
            "Accuracy": accuracy_score(yte_i, pred_i),
            "F1": f1_score(yte_i, pred_i, average="macro", zero_division=0)
        })

ds_df = pd.DataFrame(downstream_records)

print("\nDownstream deal_stage prediction results:")
print(ds_df.to_string(index=False))

# ── Bar chart ────────────────────────────────────────────────────────────────
# For bar chart, show one bar per (condition, rate); group by condition
fig, axes = plt.subplots(1, 2, figsize=(18, 6))

for ax, metric in zip(axes, ["Accuracy", "F1"]):
    labels = []
    vals   = []
    colors = []
    cmap = plt.cm.get_cmap("tab20", len(ds_df))

    for i, row in ds_df.iterrows():
        rate_str = f"@{row['mask_rate']}%" if row["mask_rate"] != "-" else ""
        labels.append(f"{row['condition']}{rate_str}")
        vals.append(row[metric])
        colors.append(cmap(i))

    bars = ax.barh(labels, vals, color=colors)
    ax.set_title(f"Downstream deal_stage — {metric}")
    ax.set_xlabel(metric)
    ax.axvline(x=ds_df[ds_df["condition"] == "Complete Data (upper bound)"][metric].values[0],
               color="red", linestyle="--", linewidth=1.2, label="Upper bound")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 1.05)

plt.tight_layout()
fig.savefig(f"{RESULTS_DIR}/downstream_deal_stage.png", dpi=150)
plt.close(fig)
print("\nSaved: results/downstream_deal_stage.png")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — SUMMARY TABLE (rows=methods, cols=rate×metric)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 11: FULL RESULTS TABLE")
print("=" * 70)

for col in IMPUTE_TARGETS:
    sub = eval_df[eval_df["column"] == col].copy()
    if col in NUMERIC_COLS:
        metrics = ["RMSE", "MAE"]
    else:
        metrics = ["Accuracy", "F1"]

    pivot = sub.pivot_table(index="method", columns="mask_rate", values=metrics)
    pivot.columns = [f"{m}@{r}%" for m, r in pivot.columns]
    pivot = pivot.round(4)

    print(f"\n{'═'*60}")
    print(f"  IMPUTATION TARGET: {col.upper()}")
    print(f"{'═'*60}")
    print(pivot.to_string())

print("\n" + "=" * 70)
print("ALL DONE — plots saved to results/")
print("=" * 70)
