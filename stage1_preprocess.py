"""
Stage 1 preprocessing — Indigenous Voters Survey Q21 analysis.

Purpose: produce two preprocessed datasets, one for the classification track
(Decision Tree + XGBoost) and one for the clustering track (K-means), with
per-method preprocessing decisions justified in the accompanying plan v8.

Outputs saved to ./preprocessed/:
  - X_classification_train.csv, X_classification_test.csv  (DT version — imputed)
  - X_xgboost_train.csv, X_xgboost_test.csv                (XGBoost version — NaN preserved)
  - y_train.csv, y_test.csv
  - X_clustering.csv                                       (K-means version — one-hot + standardised)
  - clustering_feature_meta.csv                            (records what each clustering column represents)
  - preprocessing_report.txt                               (audit log for the report)

Random seed is fixed at the top so train/test splits and any stochastic
preprocessing are reproducible.
"""

from __future__ import annotations
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RANDOM_SEED = 42
TEST_SIZE = 0.2

DATA_PATH = "2_IndigenousVoters_2025_CSV_100297_GENERAL.csv"
OUT_DIR = "preprocessed"
os.makedirs(OUT_DIR, exist_ok=True)

audit_log = []
def log(msg: str):
    """Print and store a step in the preprocessing report."""
    print(msg)
    audit_log.append(msg)

log(f"Stage 1 preprocessing run at {datetime.now().isoformat(timespec='seconds')}")
log(f"Random seed: {RANDOM_SEED}")
log("=" * 78)


# ---------------------------------------------------------------------------
# Step 1 — Load raw data with sentinel-aware parsing
# ---------------------------------------------------------------------------

df_raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
log(f"\n[1] Loaded raw data: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")


# ---------------------------------------------------------------------------
# Step 2 — Universal cleaning (drop columns; restrict rows for classification)
# ---------------------------------------------------------------------------
# These steps apply BEFORE the classification/clustering split. They remove
# columns that have no analytic value regardless of method, and restrict
# the rows for classification (clustering keeps all rows).

# Identify column categories
restricted_cols = [c for c in df_raw.columns
                   if c.endswith("RES") or
                   (df_raw[c] == "9999").sum() == len(df_raw)]
free_text_cols = [c for c in df_raw.columns if c.endswith("_Oth")]
identifier_cols = ["Serial", "wave"]
design_weight_cols = ["W1"]
duplicate_cols = ["StateMap"]   # equivalent to state_sdc modulo missing-coding

drop_universal = (set(restricted_cols) | set(free_text_cols) |
                  set(identifier_cols) | set(design_weight_cols) |
                  set(duplicate_cols))
drop_universal = [c for c in drop_universal if c in df_raw.columns]

df = df_raw.drop(columns=drop_universal).copy()
log(f"\n[2] Universal column drops: {len(drop_universal)} columns dropped")
log(f"    - {len(restricted_cols)} restricted (*RES, all 9999)")
log(f"    - {len(free_text_cols)} free-text (*_Oth)")
log(f"    - {len(identifier_cols)} identifier ({identifier_cols})")
log(f"    - {len(design_weight_cols)} design weight ({design_weight_cols})")
log(f"    - {len(duplicate_cols)} duplicate ({duplicate_cols})")
log(f"    Remaining: {df.shape[1]} columns")


# ---------------------------------------------------------------------------
# Step 3 — Convert string codes to numeric, preserving structural missingness
# ---------------------------------------------------------------------------
# Sentinel codes encode meaning that we want to preserve at this stage:
#   '' (blank)  → np.nan, true/structural missing
#   '-97'       → np.nan, confidentialised
#   '9999'      → np.nan, restricted (won't survive the column drops above
#                 but keep handling for safety)
# Sentinel values 96, 97, 98 within ordinal scales remain as integers; they
# encode meaningful 'Other'/'didn't vote'/'don't know' answers and are
# treated separately downstream.

def to_float_with_nan(v: str) -> float:
    s = str(v).strip()
    if s in ("", "-97", "9999"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan

df_num = df.apply(lambda col: col.map(to_float_with_nan))
log(f"\n[3] Coerced cells to numeric; '' / '-97' / '9999' → NaN.")
log(f"    Total NaN cells after coercion: {df_num.isna().sum().sum()}")


# ---------------------------------------------------------------------------
# Step 4 — Recode structural skip patterns as informative
# ---------------------------------------------------------------------------
# The Q6 series (Q6_1..Q6_4, Q6_96) was only asked of respondents who said
# yes to Q5. The 396 blanks therefore encode 'this respondent was not
# contacted by parties' — a meaningful state, not a measurement error.
# Recoding to 0 preserves the signal that they were not contacted while
# converting NaN into a value the algorithms can use directly.

q6_cols = [c for c in df_num.columns if c.startswith("Q6_")]
n_q6_recoded = df_num[q6_cols].isna().sum().sum()
df_num[q6_cols] = df_num[q6_cols].fillna(0)
log(f"\n[4] Q6 series structural skip recoded as 0 ('not contacted'): "
    f"{int(n_q6_recoded)} cells across {len(q6_cols)} columns "
    f"({q6_cols}).")


# ---------------------------------------------------------------------------
# Step 5 — Feature engineering: six composite scores
# ---------------------------------------------------------------------------
# Domain-informed composite scores. These are added as new columns alongside
# their constituent items; we let downstream methods decide which level of
# aggregation works best (single-item or composite). All composites are
# computed from the ordinal Likert values; we use mean across items because
# all items in each battery share the same scale.
#
# Reverse-coding logic: for original Likert items where 1 = high engagement
# and 4 = low engagement, we flip the polarity so the composite reads as
# "higher = more engaged" (the more substantively intuitive direction).

def reverse_code(s: pd.Series, scale_max: int) -> pd.Series:
    """Reverse-code a Likert item so high values become low and vice versa."""
    return scale_max + 1 - s


def safe_mean(df: pd.DataFrame, cols: list) -> pd.Series:
    """Row-wise mean across given columns, ignoring NaN cells."""
    cols = [c for c in cols if c in df.columns]
    return df[cols].mean(axis=1, skipna=True)


composites = pd.DataFrame(index=df_num.index)

# 1. Political engagement index (high = engaged)
# Q1, Q3 are 1=high to 4=low → reverse code
# Q4 series varies by item; Q4_1..Q4_4 are 1=often to 4=never → reverse code
engage_cols = ["Q1", "Q3", "Q4_1", "Q4_2", "Q4_3", "Q4_4"]
engage_reversed = pd.DataFrame({
    c: reverse_code(df_num[c], 4) for c in engage_cols if c in df_num.columns
})
composites["engagement_index"] = engage_reversed.mean(axis=1, skipna=True)

# 2. Civic knowledge score (high = more correct answers)
# Q47_1..Q47_6 — true/false items. Answer key extracted from the published
# Ipsos technical report (Appendix 1, questionnaire) and verified against
# constitutional facts:
#   Q47_1: "Australia became a federation in 1901"           → TRUE  (1)
#   Q47_2: "There are 75 members of the House of Reps"       → FALSE (2) [actually 151]
#   Q47_3: "The Constitution can only be changed by HC"      → FALSE (2) [referendum required]
#   Q47_4: "Senate election is proportional representation"  → TRUE  (1)
#   Q47_5: "All candidates must pay a deposit"               → TRUE  (1)
#   Q47_6: "Max 4 years between Federal elections (HoR)"     → FALSE (2) [maximum is 3]
# Coding: 1=True, 2=False, 98=Don't know. We score 'Don't know' as wrong.
q47_answer_key = {
    "Q47_1": 1, "Q47_2": 2, "Q47_3": 2,
    "Q47_4": 1, "Q47_5": 1, "Q47_6": 2,
}
q47_correct_cols = []
for col, correct_val in q47_answer_key.items():
    if col in df_num.columns:
        # Mark each item as 1 if correct, 0 if wrong/don't-know
        is_correct = (df_num[col] == correct_val).astype(int)
        q47_correct_cols.append(is_correct)
if q47_correct_cols:
    composites["civic_knowledge_score"] = pd.concat(
        q47_correct_cols, axis=1).sum(axis=1)

# 3. Democratic trust composite (high = more trusting)
# Q23 (1=do care to 5=don't care) → reverse code (out of 5)
# Q27 (1=very satisfied to 4=not at all) → reverse code (out of 4)
# Q28 (1=lot of time to 5=hardly any) → reverse code (out of 5)
trust_items = []
if "Q23" in df_num.columns:
    trust_items.append(reverse_code(df_num["Q23"], 5).rename("Q23_rev"))
if "Q27" in df_num.columns:
    trust_items.append(reverse_code(df_num["Q27"], 4).rename("Q27_rev"))
if "Q28" in df_num.columns:
    trust_items.append(reverse_code(df_num["Q28"], 5).rename("Q28_rev"))
if trust_items:
    composites["democratic_trust"] = pd.concat(trust_items, axis=1).mean(
        axis=1, skipna=True)

# 4. Indigenous-issue salience (high = sees Indigenous issues as important)
# Q40 series — scale 1=very important to 4=not important; reverse so
# higher = more important.
# Q40_4 ("welfare dependence") is excluded after correlation audit:
# unlike the other Q40 items which frame Indigenous-policy goals
# positively (land rights, recognition, self-determination, social
# disadvantage), Q40_4 is framed as a problem (welfare dependence is a
# conservative critique frame). Including it weakens the composite by
# ~0.06 in mean inter-item ρ; excluding it produces a coherent
# "Indigenous policy salience" measure.
q40_cols = [c for c in df_num.columns
            if c.startswith("Q40_") and c != "Q40_4"]
if q40_cols:
    q40_rev = pd.DataFrame({c: reverse_code(df_num[c], 4) for c in q40_cols})
    composites["indigenous_issue_salience"] = q40_rev.mean(axis=1, skipna=True)

# 5. Social conservatism score (high = more conservative)
# Q44_1 (death penalty), Q44_3 (sentencing), Q44_5 (refugees) — scale
# 1=strongly agree to 5=strongly disagree, where AGREEMENT = conservative.
# Therefore reverse-code so high = agree = conservative.
conservative_items = ["Q44_1", "Q44_3", "Q44_5"]
conservative_rev = pd.DataFrame({
    c: reverse_code(df_num[c], 5) for c in conservative_items
    if c in df_num.columns
})
if not conservative_rev.empty:
    composites["social_conservatism"] = conservative_rev.mean(axis=1, skipna=True)

# Note: a "social_progressivism" composite was considered (Q44_2, Q44_4,
# Q44_6, Q44_7, Q44_8) but rejected after correlation audit. The items
# do not cohere as a single construct: Q44_4 (women's preferential
# treatment) correlates near zero with Q44_2 (marijuana, ρ=0.07),
# Q44_6 (assisted dying, ρ=-0.02), and Q44_8 (pill testing, ρ=-0.03).
# Mean inter-item ρ is only 0.20 — too weak to justify combining.
# These items are retained individually instead so the model can find
# their structure directly.

df_num = pd.concat([df_num, composites], axis=1)
log(f"\n[5] Feature engineering: added {composites.shape[1]} composite scores: "
    f"{list(composites.columns)}")


# ---------------------------------------------------------------------------
# Step 5b — Composite audit (Spearman ρ + Cronbach's α)
# ---------------------------------------------------------------------------
# For each composite, compute the diagnostic statistics that justify the
# combination. This output goes to the appendix of the report as evidence
# that composite construction was empirically defensible.
#
# Cronbach's α is the standard reliability statistic for a multi-item
# scale. With k items at mean inter-item correlation r̄:
#   α = (k * r̄) / (1 + (k - 1) * r̄)
# Conventional acceptability: α ≥ 0.7. Note α scales with the number of
# items, so a 6-item scale at r̄=0.32 (civic_knowledge_score) has higher
# α than a 3-item scale at r̄=0.40 (democratic_trust).

def cronbach_alpha(mean_corr: float, k: int) -> float:
    """Cronbach's α from mean inter-item correlation and item count."""
    if k < 2 or mean_corr <= 0:
        return float("nan")
    return (k * mean_corr) / (1 + (k - 1) * mean_corr)


# Map each composite to the items that went into it, before reverse-coding
composite_definitions = {
    "engagement_index": ["Q1", "Q3", "Q4_1", "Q4_2", "Q4_3", "Q4_4"],
    "civic_knowledge_score": ["Q47_1", "Q47_2", "Q47_3", "Q47_4",
                              "Q47_5", "Q47_6"],
    "democratic_trust": ["Q23", "Q27", "Q28"],
    "indigenous_issue_salience": [c for c in q40_cols],
    "social_conservatism": ["Q44_1", "Q44_3", "Q44_5"],
}

audit_rows = []
for comp_name, items in composite_definitions.items():
    items_present = [c for c in items if c in df_num.columns]
    if len(items_present) < 2:
        continue
    sub = df_num[items_present]
    corr = sub.corr(method="spearman").abs()
    n_items = len(items_present)
    off_diag = corr.values[~np.eye(n_items, dtype=bool)]
    mean_r = float(np.mean(off_diag))
    min_r = float(np.min(off_diag))
    max_r = float(np.max(off_diag))
    alpha = cronbach_alpha(mean_r, n_items)
    audit_rows.append({
        "composite": comp_name,
        "n_items": n_items,
        "items": "; ".join(items_present),
        "mean_inter_item_rho": round(mean_r, 3),
        "min_rho": round(min_r, 3),
        "max_rho": round(max_r, 3),
        "cronbach_alpha": round(alpha, 3),
        "interpretation": (
            "strong" if alpha >= 0.85 else
            "good" if alpha >= 0.70 else
            "acceptable" if alpha >= 0.60 else
            "questionable"
        ),
    })

import numpy as np  # already imported at top; safe re-import
audit_df = pd.DataFrame(audit_rows)
audit_path = os.path.join(OUT_DIR, "composite_audit.csv")
audit_df.to_csv(audit_path, index=False)
log(f"\n[5b] Composite audit (saved to {audit_path}):")
log(audit_df.to_string(index=False))


# ---------------------------------------------------------------------------
# Step 6 — Drop near-zero-variance features (universal)
# ---------------------------------------------------------------------------
# A column where >98% of respondents give the same value cannot help
# distinguish Yes from No or define meaningful clusters. Apply this once
# universally on the full sample (clustering and classification differ on
# rows but not on which features are universally informative).

variance_threshold_frac = 0.98
nzv_cols = []
for c in df_num.columns:
    counts = df_num[c].dropna().value_counts(normalize=True)
    if not counts.empty and counts.iloc[0] >= variance_threshold_frac:
        nzv_cols.append(c)

df_num = df_num.drop(columns=nzv_cols)
log(f"\n[6] Near-zero-variance drop (>{variance_threshold_frac*100:.0f}% "
    f"single-value): {len(nzv_cols)} columns dropped → {nzv_cols}")
log(f"    Remaining: {df_num.shape[1]} columns")


# ===========================================================================
# Diverge into two preprocessing tracks
# ===========================================================================

log(f"\n{'=' * 78}\nDIVERGING INTO TWO TRACKS\n{'=' * 78}")


# ---------------------------------------------------------------------------
# Track A: Classification dataset (DT + XGBoost)
# ---------------------------------------------------------------------------
# Restrict rows: keep only respondents with Q21 ∈ {1=Yes, 2=No}
# Drop voting-block columns (Q15..Q22*) from features to prevent leakage —
# we cannot use other voting answers to predict the Voice vote because they
# would let the model trivially recover the answer.

q21_mask = df_num["Q21"].isin([1, 2])
n_dropped = (~q21_mask).sum()
df_clf = df_num.loc[q21_mask].copy()
log(f"\n[A.1] Classification target restriction: kept {q21_mask.sum()} rows; "
    f"dropped {n_dropped} (informal/non-voted/ineligible/missing).")

# Build target (1=Yes, 0=No to follow sklearn convention of 1=positive class)
y = (df_clf["Q21"] == 1).astype(int)
log(f"      Target distribution: {y.value_counts().to_dict()} "
    f"(1=Yes, 0=No)")

# Feature set: drop voting block (Q15..Q22*) including the target itself
voting_block_prefixes = ("Q15", "Q16", "Q17", "Q18", "Q19", "Q20",
                         "Q21", "Q22")
voting_cols = [c for c in df_clf.columns
               if any(c.startswith(p) for p in voting_block_prefixes)]
X_clf = df_clf.drop(columns=voting_cols)
log(f"      Dropped {len(voting_cols)} voting-block columns from features "
    f"(prevents target leakage).")
log(f"      Classification feature set: {X_clf.shape[1]} columns")


# Train/test split FIRST, before any imputation/scaling (prevents leakage).
X_train, X_test, y_train, y_test = train_test_split(
    X_clf, y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_SEED,
)
log(f"\n[A.2] Stratified 80/20 split: "
    f"train={len(y_train)} ({y_train.mean():.3f} positive), "
    f"test={len(y_test)} ({y_test.mean():.3f} positive)")


# ---------------------------------------------------------------------------
# Track A.3: Decision Tree variant — fully imputed, no scaling
# ---------------------------------------------------------------------------
# DT in scikit-learn does not handle NaN natively (unlike XGBoost), so we
# must impute. Strategy:
#   - Mode-impute each column (preserves the most common ordinal/nominal
#     value rather than introducing fractional means)
#   - Add a binary missing-indicator column for confidentialised
#     demographics (where the *fact* of missingness may be predictive)
# No standardisation: trees split on thresholds and are scale-invariant.

X_train_dt = X_train.copy()
X_test_dt = X_test.copy()

# Add missing-indicators for confidentialised demographic columns
sdc_cols = [c for c in X_train_dt.columns if c.endswith("_sdc")]
for c in sdc_cols:
    indicator_name = f"{c}_was_missing"
    X_train_dt[indicator_name] = X_train_dt[c].isna().astype(int)
    X_test_dt[indicator_name] = X_test_dt[c].isna().astype(int)

# Mode-impute on training data only; apply the same mode to test data
imputation_modes = {}
for c in X_train_dt.columns:
    if X_train_dt[c].isna().any():
        mode = X_train_dt[c].mode(dropna=True)
        if len(mode) > 0:
            imputation_modes[c] = mode.iloc[0]

X_train_dt = X_train_dt.fillna(imputation_modes)
X_test_dt = X_test_dt.fillna(imputation_modes)

# Final NaN check — anything left would be a column with no non-NaN values
# in training data; safest is to fill 0 and log
remaining_nan_cols_train = X_train_dt.columns[X_train_dt.isna().any()].tolist()
remaining_nan_cols_test = X_test_dt.columns[X_test_dt.isna().any()].tolist()
if remaining_nan_cols_train or remaining_nan_cols_test:
    X_train_dt = X_train_dt.fillna(0)
    X_test_dt = X_test_dt.fillna(0)
    log(f"      Residual-NaN columns filled with 0: "
        f"train={remaining_nan_cols_train}, test={remaining_nan_cols_test}")

log(f"\n[A.3] Decision Tree preprocessing complete:")
log(f"      Mode-imputed {len(imputation_modes)} columns; "
    f"added {len(sdc_cols)} missing-indicator columns")
log(f"      Final shape: train {X_train_dt.shape}, test {X_test_dt.shape}")


# ---------------------------------------------------------------------------
# Track A.4: XGBoost variant — NaN preserved
# ---------------------------------------------------------------------------
# XGBoost has built-in handling of NaN: at each split, it learns whether
# missing values should go left or right based on which direction reduces
# loss more. This means upstream imputation actively destroys information
# in the XGBoost case (it removes the ability for the model to use the
# missingness signal).
#
# We therefore keep NaN values as-is. We still add the missing-indicator
# columns for consistency with the DT pipeline (XGBoost can ignore them
# if they are uninformative; including them does not hurt).

X_train_xgb = X_train.copy()
X_test_xgb = X_test.copy()
for c in sdc_cols:
    indicator_name = f"{c}_was_missing"
    X_train_xgb[indicator_name] = X_train_xgb[c].isna().astype(int)
    X_test_xgb[indicator_name] = X_test_xgb[c].isna().astype(int)

log(f"\n[A.4] XGBoost preprocessing complete (NaN values preserved):")
log(f"      Final shape: train {X_train_xgb.shape}, test {X_test_xgb.shape}")
log(f"      NaN cells preserved: train {X_train_xgb.isna().sum().sum()}, "
    f"test {X_test_xgb.isna().sum().sum()}")


# ---------------------------------------------------------------------------
# Save classification datasets
# ---------------------------------------------------------------------------
X_train_dt.to_csv(os.path.join(OUT_DIR, "X_dt_train.csv"), index=False)
X_test_dt.to_csv(os.path.join(OUT_DIR, "X_dt_test.csv"), index=False)
X_train_xgb.to_csv(os.path.join(OUT_DIR, "X_xgb_train.csv"), index=False)
X_test_xgb.to_csv(os.path.join(OUT_DIR, "X_xgb_test.csv"), index=False)
y_train.to_csv(os.path.join(OUT_DIR, "y_train.csv"), index=False, header=True)
y_test.to_csv(os.path.join(OUT_DIR, "y_test.csv"), index=False, header=True)


# ---------------------------------------------------------------------------
# Track B: Clustering dataset (K-means)
# ---------------------------------------------------------------------------
# Use ALL respondents (no target restriction) so cluster discovery has the
# largest sample. Drop voting block from features so clusters reflect
# attitudinal/demographic structure independent of voting outcome — we
# will later cross-tabulate cluster membership with Q21 outcome, and that
# cross-tabulation must be valid (i.e., clusters must not have been built
# using Q21 information).

# All rows; drop voting columns the same way as classification
df_clu = df_num.drop(columns=voting_cols)
log(f"\n[B.1] Clustering dataset: {df_clu.shape[0]} rows, "
    f"{df_clu.shape[1]} columns (all respondents; voting block excluded).")


# ---------------------------------------------------------------------------
# Track B.2: K-means preprocessing — one-hot nominals + standardise
# ---------------------------------------------------------------------------
# K-means uses Euclidean distance. This requires:
#   - All features as numbers (no NaN)
#   - One-hot encoding of nominal categoricals (so the 'distance' between
#     party choices is symmetric, not artificially ordered)
#   - Standardisation (so a feature with range 0-1 doesn't get dominated
#     by one with range 1-10)
#
# We also one-hot encode the sentinel codes 96, 97, 98 within ordinal
# scales because their integer values would otherwise dominate distance
# calculations (a respondent answering 96 = "Other" would appear extremely
# distant from one answering 4, even though the codes mean different things,
# not "very different positions on a continuum").

# Nominal columns and sentinel-bearing ordinal columns
nominal_cols = ["Q8", "state_sdc"]
nominal_cols = [c for c in nominal_cols if c in df_clu.columns]

# Find ordinal columns that contain sentinel codes (96, 97, 98)
sentinel_cols = []
for c in df_clu.columns:
    if c in nominal_cols or c.endswith("_sdc"):
        continue
    vals = df_clu[c].dropna().unique()
    if any(v in (96, 97, 98) for v in vals):
        sentinel_cols.append(c)


def one_hot_with_sentinels(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """One-hot encode the listed columns with NaN-safe handling.
    Each column becomes col_value_X for each unique non-NaN value.
    """
    out = df.drop(columns=columns).copy()
    for c in columns:
        # Cast to int where possible so column names look clean
        s = df[c]
        unique_vals = sorted(s.dropna().unique())
        for v in unique_vals:
            v_int = int(v) if v == int(v) else v
            new_col = f"{c}_v{v_int}"
            out[new_col] = (s == v).astype(int)
    return out


df_clu_oh = one_hot_with_sentinels(df_clu, nominal_cols + sentinel_cols)
log(f"\n[B.2] K-means preprocessing: one-hot encoded "
    f"{len(nominal_cols + sentinel_cols)} columns "
    f"(nominals: {nominal_cols}; sentinel-bearing ordinals: {sentinel_cols}).")
log(f"      Result: {df_clu_oh.shape[1]} columns after one-hot.")

# Add binary missing-indicator columns for confidentialised demographics
# BEFORE imputation so the indicators preserve the missingness signal
# (per v8 plan: "mean-impute -97 + missing-indicator").
# Confidentialised cells (-97 → NaN earlier) may cluster non-randomly;
# the indicator gives K-means access to that pattern.
clu_sdc_cols = [c for c in df_clu_oh.columns if c.endswith("_sdc")]
n_indicators_added = 0
for c in clu_sdc_cols:
    if df_clu_oh[c].isna().any():
        indicator_name = f"{c}_was_missing"
        df_clu_oh[indicator_name] = df_clu_oh[c].isna().astype(int)
        n_indicators_added += 1
log(f"      Added {n_indicators_added} missing-indicator columns for "
    f"confidentialised demographics.")

# Mean-impute remaining NaN cells (mostly -97 confidentialised demographics
# that survived the one-hot since they're ordinals not in sentinel_cols).
# K-means cannot handle NaN at all.
clu_imputation_means = df_clu_oh.mean(skipna=True)
n_nan_before_impute = int(df_clu_oh.isna().sum().sum())
df_clu_oh = df_clu_oh.fillna(clu_imputation_means)
log(f"      Mean-imputed {n_nan_before_impute} NaN cells before clustering.")

# Z-score standardise EVERY column. K-means' Euclidean distance is sensitive
# to feature scale; standardising puts all features on equal footing so the
# clustering is driven by patterns of variation rather than absolute ranges.
scaler = StandardScaler()
X_clu = scaler.fit_transform(df_clu_oh)
X_clu_df = pd.DataFrame(X_clu, columns=df_clu_oh.columns,
                        index=df_clu_oh.index)
log(f"      Z-score standardised all {X_clu_df.shape[1]} features.")
log(f"      Final shape: {X_clu_df.shape}")


# Save clustering dataset and the row-aligned target (so we can later
# cross-tabulate cluster membership with Q21 for the 625 Yes/No respondents)
X_clu_df.to_csv(os.path.join(OUT_DIR, "X_clustering.csv"), index=False)

# Save Q21 alignment for cross-tabulation later
q21_aligned = df_num.loc[X_clu_df.index, "Q21"].rename("Q21_raw").to_frame()
q21_aligned["Q21_label"] = q21_aligned["Q21_raw"].map(
    {1.0: "Yes", 2.0: "No", 3.0: "Informal", 4.0: "Ineligible"}
).fillna("Missing")
q21_aligned.to_csv(os.path.join(OUT_DIR, "clustering_q21_alignment.csv"),
                   index=False)


# ---------------------------------------------------------------------------
# Save audit log
# ---------------------------------------------------------------------------
with open(os.path.join(OUT_DIR, "preprocessing_report.txt"), "w") as f:
    f.write("\n".join(audit_log))

log(f"\n{'=' * 78}\nPreprocessing complete. Files written to {OUT_DIR}/")
log("Run stage2_modeling.py next.")