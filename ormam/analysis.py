"""Step 5 helpers: pattern detection and analysis on ABAM outputs.

The functions here turn the tabular argument-mining output (one row per
text unit with stance, value presence flags, and metadata) into the three
analysis types demonstrated in the paper:

1. **Descriptive time series** of stance shares (Figure 3),
2. **Logistic regression** of stances on value references across debate
   phases (Figure 4),
3. **Organization-environment interaction**: typing replies as support
   or attack relative to their parent and contrasting value repertoires
   (Figure 5).

Plus utilities for the validation practices the paper insists on:
close-reading samples per label combination and frequent span inspection.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import EXCLUDED_FROM_ANALYSIS, RANDOM_SEED, VALUE_CATEGORIES


# ---------------------------------------------------------------------------
# 1. Longitudinal stance shares
# ---------------------------------------------------------------------------
def monthly_stance_shares(df: pd.DataFrame, stance_col: str = "stance",
                          date_col: str = "created_at") -> pd.DataFrame:
    """Monthly relative stance shares plus absolute frequency.

    Returns a tidy frame with columns ``month, stance, share, n_total``,
    ready for plotting. Months are calendar months; shares within a month
    sum to 1 across stance labels.
    """
    d = df.dropna(subset=[date_col]).copy()
    d["month"] = (pd.to_datetime(d[date_col], utc=True)
                  .dt.tz_localize(None).dt.to_period("M"))
    counts = (d.groupby(["month", stance_col]).size()
              .rename("n").reset_index())
    totals = counts.groupby("month")["n"].sum().rename("n_total")
    counts = counts.merge(totals, on="month")
    counts["share"] = counts["n"] / counts["n_total"]
    counts["month"] = counts["month"].dt.to_timestamp()
    return counts


def lowess_smooth(x: Sequence[float], y: Sequence[float],
                  frac: float = 0.3) -> np.ndarray:
    """LOESS smoothing of a share series (as in Figure 3 of the paper)."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    fitted = lowess(y, x, frac=frac, return_sorted=False)
    return np.asarray(fitted)


# ---------------------------------------------------------------------------
# 2. Values -> stance regression
# ---------------------------------------------------------------------------
def stance_value_design_matrix(
    df: pd.DataFrame, stance_col: str = "stance",
    value_cols: Optional[List[str]] = None,
    drop_excluded: bool = True,
) -> pd.DataFrame:
    """Binary design matrix for logistic regression of stance on values.

    Keeps only argumentative units (pro/con), encodes the outcome as
    ``y = 1`` for pro and ``0`` for con, and retains the binary value
    presence columns as predictors. Unreliable categories (e.g.,
    ``public_opinion`` in the original study) are dropped by default.
    """
    value_cols = value_cols or [f"val_{c}" for c in VALUE_CATEGORIES]
    if drop_excluded:
        value_cols = [c for c in value_cols
                      if c.replace("val_", "") not in EXCLUDED_FROM_ANALYSIS]
    d = df[df[stance_col].isin(["pro", "con"])].copy()
    d["y"] = (d[stance_col] == "pro").astype(int)
    cols = ["y"] + [c for c in value_cols if c in d.columns]
    return d[cols + ([c for c in ("period", "created_at") if c in d.columns])]


def fit_stance_logit(design: pd.DataFrame,
                     period: Optional[str] = None) -> "pd.DataFrame":
    """Fit ``stance ~ value references`` per period; tidy coefficient table.

    Returns coefficients with 95% CIs, mirroring the coefficient plot of
    Figure 4. Interpretation note for the notebooks: coefficients express
    *association* between a value reference and taking a pro (positive)
    or contra (negative) stance -- not causal effects, and conditional on
    the unit being argumentative at all.
    """
    import statsmodels.api as sm

    d = design if period is None else design[design["period"] == period]
    X = d[[c for c in d.columns if c.startswith("val_")]].astype(float)
    X = X.loc[:, X.sum() > 0]  # drop empty predictors in small samples
    X = sm.add_constant(X)
    model = sm.Logit(d["y"].astype(float), X)
    res = model.fit(disp=0, maxiter=200)
    ci = res.conf_int()
    out = pd.DataFrame({
        "term": res.params.index,
        "coef": res.params.values,
        "ci_low": ci[0].values,
        "ci_high": ci[1].values,
        "p": res.pvalues.values,
    })
    out["period"] = period or "all"
    return out


def assign_periods(df: pd.DataFrame, date_col: str = "created_at",
                   breaks: Dict[str, tuple] = None) -> pd.Series:
    """Assign debate phases; defaults follow the paper's periodization."""
    breaks = breaks or {
        "2011-2016": ("2011-01-01", "2016-12-31"),
        "2017-2020": ("2017-01-01", "2020-12-31"),
        "2021-2022": ("2021-01-01", "2022-12-31"),
    }
    dt = pd.to_datetime(df[date_col], utc=True)
    period = pd.Series(pd.NA, index=df.index, dtype="object")
    for name, (lo, hi) in breaks.items():
        mask = (dt >= pd.Timestamp(lo, tz="UTC")) & \
               (dt <= pd.Timestamp(hi, tz="UTC"))
        period[mask] = name
    return period


# ---------------------------------------------------------------------------
# 3. Organization-environment interaction
# ---------------------------------------------------------------------------
def type_replies(df: pd.DataFrame, id_col: str = "id",
                 reply_col: str = "reply_to_id",
                 stance_col: str = "stance") -> pd.DataFrame:
    """Label replies as *support* or *attack* of their parent argument.

    Following Ruckdeschel et al. (2024): a reply supports its parent if
    both take the same (argumentative) stance, and attacks it if they
    take opposing stances. Replies involving non-argumentative units get
    ``NA`` -- silence about the issue is neither agreement nor dissent.
    """
    parent = df.set_index(id_col)[stance_col]
    out = df.copy()
    out["parent_stance"] = out[reply_col].map(parent)

    def _rel(row):
        s, p = row[stance_col], row["parent_stance"]
        if s in ("pro", "con") and p in ("pro", "con"):
            return "support" if s == p else "attack"
        return pd.NA

    out["reply_type"] = out.apply(_rel, axis=1)
    return out


def org_environment_flows(df: pd.DataFrame, org_group: str = "gruene",
                          group_col: str = "author_group") -> pd.DataFrame:
    """Aggregate org-tweet -> reply flows for a Sankey-style summary.

    Returns counts of (org stance, reply stance, reply type) for all
    replies whose parent was authored by the organization.
    """
    org_ids = set(df.loc[df[group_col] == org_group, "id"])
    replies = df[df["reply_to_id"].isin(org_ids)].copy()
    parent_stance = df.set_index("id")["stance"]
    replies["org_stance"] = replies["reply_to_id"].map(parent_stance)
    flows = (replies.groupby(["org_stance", "stance", "reply_type"],
                             dropna=False)
             .size().rename("n").reset_index())
    return flows


# ---------------------------------------------------------------------------
# Validation utilities
# ---------------------------------------------------------------------------
def close_reading_sample(df: pd.DataFrame, by: Sequence[str],
                         n_per_cell: int = 5,
                         seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Draw a stratified close-reading sample per label combination.

    Face-validity checks by close reading are a mandatory part of Step 5:
    the machine only replicates the codebook's interpretations, and this
    is where the researcher verifies it did.
    """
    return (df.groupby(list(by), dropna=False, group_keys=False)
            .apply(lambda g: g.sample(min(n_per_cell, len(g)),
                                      random_state=seed))
            .reset_index(drop=True))


def frequent_value_spans(span_df: pd.DataFrame, value_col: str = "value",
                         span_col: str = "span_text",
                         top_n: int = 15) -> pd.DataFrame:
    """Most frequent predicted text spans per value category.

    Reading the most frequent spans per category is a cheap and highly
    effective discriminant-validity check (e.g., spotting a 'costs'
    tagger that fires on any number).
    """
    return (span_df.groupby([value_col, span_col]).size()
            .rename("n").reset_index()
            .sort_values([value_col, "n"], ascending=[True, False])
            .groupby(value_col).head(top_n).reset_index(drop=True))
