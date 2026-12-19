import numpy as np
import pandas as pd
import pytest

from openedds import analysis as oa
from openedds import datasets as ds


# ---------------------------------------------------------------- T001
def test_pseudonymise_is_keyed_and_stable():
    s = pd.Series(["23CS001", "23CS002", "23CS001"])
    a, b = oa.pseudonymise(s, "k1"), oa.pseudonymise(s, "k2")
    assert a[0] == a[2] and a[0] != a[1] and a[0] != b[0]


def test_k_anonymity_and_suppression():
    df = pd.DataFrame({"g": list("FFFMM"), "d": ["x", "x", "y", "x", "x"]})
    assert oa.k_anonymity(df, ["g", "d"]) == 1
    assert oa.k_anonymity(df, ["g"]) == 2
    t = pd.DataFrame({"cell": ["a", "b"], "count": [7, 3]})
    assert list(oa.suppress_small_cells(t)["count"]) == [7, "<5"]


def test_t001_story():
    r = ds.student_records()
    assert oa.k_anonymity(r, ["date_of_birth", "gender", "pin_code"]) == 1


# ---------------------------------------------------------------- T002
def test_alpha_hand_calculation():
    scores = pd.DataFrame({"a": [1, 1, 0, 0], "b": [1, 0, 1, 0], "c": [1, 1, 1, 0]})
    k, iv = 3, scores.var(ddof=1).sum()
    tv = scores.sum(axis=1).var(ddof=1)
    assert oa.cronbach_alpha(scores) == pytest.approx(k / (k - 1) * (1 - iv / tv))


def test_item_analysis_finds_the_planted_flaws():
    resp, key = ds.exam_responses()
    items = oa.item_analysis(oa.score_responses(resp, key))
    assert "negative discrimination" in items.loc["Q09", "flag"]
    assert "very easy" in items.loc["Q04", "flag"]
    assert "very hard" in items.loc["Q13", "flag"]
    assert items.loc["Q19", "D"] < 0.2
    dist = oa.distractor_analysis(resp, key)
    q16 = dist[(dist["item"] == "Q16") & (dist["option"] == "D")]
    assert q16["note"].iloc[0] == "non-functioning distractor"
    q09c = dist[(dist["item"] == "Q09") & (dist["option"] == "C")]
    assert "strong students" in q09c["note"].iloc[0]


def test_rekeying_raises_alpha():
    resp, key = ds.exam_responses()
    fixed = key.copy()
    fixed["Q09"] = "C"
    assert oa.cronbach_alpha(oa.score_responses(resp, fixed)) > oa.cronbach_alpha(oa.score_responses(resp, key))


# ---------------------------------------------------------------- T003
def test_gain_measures():
    assert oa.hake_gain([20], [25], 30) == pytest.approx(0.5)
    g = oa.normalised_gain([30, 10], [30, 18], 30)
    assert np.isnan(g[0]) and g[1] == pytest.approx(0.4)
    c = oa.normalised_change([10, 20, 15, 0], [18, 15, 15, 0], 30)
    assert c[0] == pytest.approx(0.4) and c[1] == pytest.approx(-0.25) and c[2] == 0 and np.isnan(c[3])


def test_hedges_g_and_ancova():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 4000), rng.normal(0.5, 1, 4000)
    assert oa.hedges_g(a, b)["g"] == pytest.approx(0.5, abs=0.05)
    df = pd.DataFrame({"pre": rng.normal(10, 3, 500), "grp": np.repeat(["a", "b"], 250)})
    df["post"] = 2 + 0.8 * df["pre"] + 3 * (df["grp"] == "b") + rng.normal(0, 1, 500)
    res = oa.ancova(df, "post", "grp", "pre")
    assert res.loc["b", "coef"] == pytest.approx(3, abs=0.3) and res.loc["pre", "coef"] == pytest.approx(0.8, abs=0.05)


def test_t003_story():
    d = ds.pre_post().dropna()
    gains = d.groupby("section").apply(lambda x: oa.hake_gain(x["pre"], x["post"], 30), include_groups=False)
    assert gains.iloc[0] < 0.3 <= gains.iloc[1]


# ---------------------------------------------------------------- T004
def test_group_metrics_and_abroca():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.9, 0.2, 0.8, 0.1])
    g = np.array(list("AAAABBBB"))
    m = oa.group_metrics(y, s, g)
    assert (m["TPR"] == 1).all() and (m["FPR"] == 0).all()
    assert oa.abroca(y, s, g, "A", "B") == pytest.approx(0, abs=1e-9)


def test_t004_story_clicks_flag_marathi_medium_more():
    from sklearn.linear_model import LogisticRegression
    df = ds.engagement()
    df["clicks"] = df[[f"clicks_w{w}" for w in range(1, 5)]].sum(axis=1)
    y = (df["result"] == "Fail").astype(int)
    rates = df.groupby("medium")["result"].apply(lambda s: (s == "Fail").mean())
    assert abs(rates["English"] - rates["Marathi"]) < 0.05
    risk = LogisticRegression().fit(df[["clicks"]], y).predict_proba(df[["clicks"]])[:, 1]
    m = oa.group_metrics(y, risk, df["medium"], threshold=np.quantile(risk, 0.7))
    assert m.loc["Marathi", "FPR"] > 3 * m.loc["English", "FPR"]


def test_cli_list(capsys):
    from openedds.cli import main
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "T001" in out and "T004" in out and "T000" not in out
