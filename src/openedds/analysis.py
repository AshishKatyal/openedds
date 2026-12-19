"""Small, readable functions used in the talktorials. Each one is short enough to read in class.

Sections: privacy (T001), item analysis (T002), learning gains (T003), predictive-model fairness (T004).
"""
from __future__ import annotations

import hashlib
import hmac
import math

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================ T001 privacy
def pseudonymise(values: pd.Series, secret: str, length: int = 10) -> pd.Series:
    """Replace identifiers with a keyed hash (HMAC-SHA256). The same ID always maps to the same code, so records
    can still be linked, but without the secret the code cannot be reversed or recomputed from a guessed roll number."""
    def code(v):
        return "P" + hmac.new(secret.encode(), str(v).encode(), hashlib.sha256).hexdigest()[:length]
    return values.map(code)


def equivalence_classes(df: pd.DataFrame, quasi_identifiers: list[str]) -> pd.Series:
    """Size of the group of records sharing each record's quasi-identifier values."""
    return df.groupby(quasi_identifiers, dropna=False)[quasi_identifiers[0]].transform("size")


def k_anonymity(df: pd.DataFrame, quasi_identifiers: list[str]) -> int:
    """The dataset is k-anonymous if every combination of quasi-identifiers is shared by at least k records."""
    return int(equivalence_classes(df, quasi_identifiers).min())


def suppress_small_cells(table: pd.DataFrame, min_count: int = 5, count_col: str = "count") -> pd.DataFrame:
    """Hide counts below `min_count` in a published summary table (small cells can identify individuals)."""
    out = table.copy()
    out[count_col] = out[count_col].astype(object).where(out[count_col] >= min_count, f"<{min_count}")
    return out


# ============================================================ T002 item analysis
def score_responses(responses: pd.DataFrame, key: pd.Series) -> pd.DataFrame:
    """1 if the answer matches the key, else 0 (blank = 0). Columns not in the key are dropped."""
    items = [c for c in responses.columns if c in key.index]
    return pd.DataFrame({it: (responses[it] == key[it]).astype(int) for it in items}, index=responses.index)


def cronbach_alpha(scores: pd.DataFrame) -> float:
    """alpha = k/(k-1) * (1 - sum of item variances / variance of total score). For 0/1 items this equals KR-20."""
    k = scores.shape[1]
    item_var = scores.var(axis=0, ddof=1).sum()
    total_var = scores.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def item_analysis(scores: pd.DataFrame, group_fraction: float = 0.27) -> pd.DataFrame:
    """Classical item statistics for 0/1 scored items.

    p            difficulty index: proportion correct (higher = easier)
    D            discrimination index: p(upper group) - p(lower group), groups = top and bottom 27% by total
    r_pbis       corrected point-biserial: correlation of the item with the total of the OTHER items
    alpha_if_del reliability of the test if this item were removed
    """
    total = scores.sum(axis=1)
    n = len(scores)
    g = max(1, int(round(group_fraction * n)))
    order = total.sort_values(kind="mergesort").index
    lower, upper = order[:g], order[-g:]
    rows = []
    for it in scores.columns:
        rest = total - scores[it]
        r = scores[it].corr(rest) if scores[it].std() > 0 else np.nan
        rows.append({"item": it, "p": scores[it].mean(), "D": scores.loc[upper, it].mean() - scores.loc[lower, it].mean(),
                     "r_pbis": r, "alpha_if_deleted": cronbach_alpha(scores.drop(columns=it))})
    out = pd.DataFrame(rows).set_index("item").round(3)
    out["flag"] = out.apply(_item_flag, axis=1)
    return out


def _item_flag(r) -> str:
    flags = []
    if r["D"] < -0.05 or r["r_pbis"] < -0.05:
        flags.append("negative discrimination: check the key")
    elif r["D"] < 0.2:
        flags.append("poor discrimination")
    if r["p"] > 0.9:
        flags.append("very easy")
    elif r["p"] < 0.25:
        flags.append("very hard")
    return "; ".join(flags) or "OK"


def distractor_analysis(responses: pd.DataFrame, key: pd.Series, group_fraction: float = 0.27,
                        options: str = "ABCD") -> pd.DataFrame:
    """For every item and option: share of upper and lower groups choosing it. A good distractor attracts more
    of the lower group; a 'non-functioning' distractor is chosen by fewer than 5% of all students."""
    scores = score_responses(responses, key)
    total = scores.sum(axis=1)
    g = max(1, int(round(group_fraction * len(scores))))
    order = total.sort_values(kind="mergesort").index
    lower, upper = order[:g], order[-g:]
    rows = []
    for it in scores.columns:
        for opt in options:
            chose = responses[it] == opt
            rows.append({"item": it, "option": opt, "is_key": opt == key[it], "all": chose.mean(),
                         "upper": chose[upper].mean(), "lower": chose[lower].mean()})
    out = pd.DataFrame(rows).round(3)
    out["note"] = np.select(
        [out["is_key"] & (out["upper"] < out["lower"]),
         ~out["is_key"] & (out["upper"] > out["lower"]) & (out["upper"] >= 0.25),
         ~out["is_key"] & (out["all"] < 0.05)],
        ["key chosen more by the lower group", "attracts strong students: possibly correct or ambiguous",
         "non-functioning distractor"], default="")
    return out


# ============================================================ T003 learning gains
def normalised_gain(pre, post, max_score: float) -> np.ndarray:
    """Individual normalised gain g = (post - pre) / (max - pre). Undefined (NaN) when pre = max."""
    pre, post = np.asarray(pre, float), np.asarray(post, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pre < max_score, (post - pre) / (max_score - pre), np.nan)


def hake_gain(pre, post, max_score: float) -> float:
    """Hake's class-average normalised gain <g> = (mean post - mean pre) / (max - mean pre), on matched students."""
    pre, post = np.asarray(pre, float), np.asarray(post, float)
    return float((post.mean() - pre.mean()) / (max_score - pre.mean()))


def normalised_change(pre, post, max_score: float) -> np.ndarray:
    """Marx & Cummings' normalised change c: gain / (max - pre) if post > pre, loss / pre if post < pre,
    0 if equal; students at 0 or max on both tests are dropped (NaN)."""
    pre, post = np.asarray(pre, float), np.asarray(post, float)
    c = np.full(pre.shape, np.nan)
    up, down, same = post > pre, post < pre, post == pre
    c[up] = (post[up] - pre[up]) / (max_score - pre[up])
    c[down] = (post[down] - pre[down]) / pre[down]
    keep_same = same & (pre > 0) & (pre < max_score)
    c[keep_same] = 0.0
    return c


def hedges_g(a, b) -> dict:
    """Standardised mean difference (b - a) with small-sample correction, and an approximate 95% CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (b.mean() - a.mean()) / sp
    j = 1 - 3 / (4 * (na + nb) - 9)
    g = d * j
    se = math.sqrt((na + nb) / (na * nb) + g ** 2 / (2 * (na + nb)))
    return {"d": d, "g": g, "ci_low": g - 1.96 * se, "ci_high": g + 1.96 * se}


def ancova(df: pd.DataFrame, outcome: str, group: str, covariate: str) -> pd.DataFrame:
    """Ordinary least squares: outcome ~ intercept + group dummies + covariate. Returns coefficients with
    standard errors, t and p. The group coefficient is the difference adjusted for the covariate."""
    d = df[[outcome, group, covariate]].dropna()
    dummies = pd.get_dummies(d[group], drop_first=True, dtype=float)
    X = pd.concat([pd.Series(1.0, index=d.index, name="intercept"), dummies, d[[covariate]]], axis=1)
    y = d[outcome].to_numpy(float)
    Xv = X.to_numpy(float)
    beta, *_ = np.linalg.lstsq(Xv, y, rcond=None)
    resid = y - Xv @ beta
    dof = len(y) - Xv.shape[1]
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.inv(Xv.T @ Xv)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    out = pd.DataFrame({"coef": beta, "se": se, "t": t}, index=X.columns).round(4)
    out["p"] = p
    return out


# ============================================================ T004 fairness of predictive models
def group_metrics(y_true, y_score, groups, threshold: float = 0.5) -> pd.DataFrame:
    """Per-group performance of a binary 'at risk' model. Positive class = at risk (1).

    flagged_rate  share of the group the model flags
    TPR           at-risk students correctly flagged (recall)
    FPR           students who would have passed but were flagged anyway
    precision     flagged students who really were at risk
    AUC           ranking quality inside the group
    """
    from sklearn.metrics import roc_auc_score

    df = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(y_score), "g": np.asarray(groups)})
    rows = []
    for g, d in df.groupby("g"):
        pred = d["s"] >= threshold
        pos, neg = d["y"] == 1, d["y"] == 0
        rows.append({"group": g, "n": len(d), "base_rate": d["y"].mean(), "flagged_rate": pred.mean(),
                     "TPR": (pred & pos).sum() / max(pos.sum(), 1), "FPR": (pred & neg).sum() / max(neg.sum(), 1),
                     "precision": (pred & pos).sum() / max(pred.sum(), 1),
                     "AUC": roc_auc_score(d["y"], d["s"]) if d["y"].nunique() == 2 else np.nan})
    return pd.DataFrame(rows).set_index("group").round(3)


def abroca(y_true, y_score, groups, majority, minority, grid: int = 1001) -> float:
    """Absolute Between-ROC Area (Gardner, Brooks & Baker, 2019): the area between two groups' ROC curves.
    0 means the model ranks students equally well in both groups, whatever the threshold."""
    from sklearn.metrics import roc_curve

    y, s, g = np.asarray(y_true), np.asarray(y_score), np.asarray(groups)
    fpr_grid = np.linspace(0, 1, grid)
    curves = []
    for name in (majority, minority):
        m = g == name
        fpr, tpr, _ = roc_curve(y[m], s[m])
        curves.append(np.interp(fpr_grid, fpr, tpr))
    return float(np.trapezoid(np.abs(curves[0] - curves[1]), fpr_grid))
