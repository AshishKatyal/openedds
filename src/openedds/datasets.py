"""Synthetic educational datasets for the talktorials.

All data here is generated from fixed random seeds. No real student is in it, so it can be shared, printed and
published freely, and every learner gets the same numbers. Each generator documents the "story" built into the
data (for example, which exam items are flawed) so teachers know what the talktorial should uncover.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FIRST_F = ["Aditi", "Ananya", "Diya", "Isha", "Kavya", "Meera", "Neha", "Pooja", "Riya", "Sakshi", "Shruti", "Tanvi",
           "Zoya", "Komal", "Sneha"]
FIRST_M = ["Aarav", "Akash", "Arjun", "Gaurav", "Kabir", "Manav", "Nikhil", "Omkar", "Pranav", "Rohan", "Sanket",
           "Varun", "Vedant", "Yash", "Harsh"]
LAST = ["Patil", "Deshmukh", "Kulkarni", "Joshi", "Shinde", "Pawar", "Sharma", "Verma", "Yadav", "Gupta", "Jadhav",
        "More", "Kale", "Bhosale", "Chavan", "Singh", "Iyer", "Nair", "Khan", "Shaikh"]
DISTRICTS = {"Ahilyanagar": "414", "Nashik": "422", "Pune": "411", "Chh. Sambhajinagar": "431", "Mumbai": "400",
             "Solapur": "413", "Jalgaon": "425", "Kolhapur": "416"}


# ---------------------------------------------------------------- T001: a raw student record export
def student_records(n: int = 240, seed: int = 1) -> pd.DataFrame:
    """A raw export of the kind a college ERP produces: direct identifiers, quasi-identifiers and sensitive fields.

    Built-in story: date of birth + gender + PIN code makes many students unique (re-identifiable); a few
    students have rare combinations (small districts), and one column ('counselling_visits') is sensitive.
    """
    rng = np.random.default_rng(seed)
    gender = rng.choice(["F", "M"], n, p=[0.45, 0.55])
    first = np.where(gender == "F", rng.choice(FIRST_F, n), rng.choice(FIRST_M, n))
    last = rng.choice(LAST, n)
    dist_names = list(DISTRICTS)
    p = np.array([0.30, 0.18, 0.16, 0.12, 0.08, 0.07, 0.06, 0.03])
    district = rng.choice(dist_names, n, p=p / p.sum())
    pin = [DISTRICTS[d] + f"{rng.integers(1, 40):03d}" for d in district]
    dob = pd.to_datetime("2005-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365, n), unit="D")
    hostel = rng.choice(["Yes", "No"], n, p=[0.4, 0.6])
    cgpa = np.round(np.clip(rng.normal(7.2, 1.0, n), 4.5, 10), 2)
    attendance = np.round(np.clip(rng.normal(82, 9, n), 40, 100), 0)
    counselling = rng.poisson(0.3, n)
    roll = [f"23CS{i:03d}" for i in range(1, n + 1)]
    return pd.DataFrame({
        "roll_no": roll,
        "name": [f"{a} {b}" for a, b in zip(first, last)],
        "email": [f"{a.lower()}.{b.lower()}{i % 97}@student.example.edu" for i, (a, b) in enumerate(zip(first, last))],
        "phone": [f"9{rng.integers(100000000, 999999999)}" for _ in range(n)],
        "date_of_birth": dob.date.astype(str),
        "gender": gender,
        "pin_code": pin,
        "district": district,
        "hostel": hostel,
        "cgpa": cgpa,
        "attendance_pct": attendance,
        "counselling_visits": counselling,
    })


# ---------------------------------------------------------------- T002: MCQ responses
ITEM_STORY = {
    "Q04": "too easy: almost everyone answers correctly",
    "Q09": "mis-keyed: the official key is B but the intended correct answer is C",
    "Q13": "too hard and poorly discriminating: guessing level",
    "Q16": "distractor D is non-functioning: almost nobody chooses it",
    "Q19": "ambiguous: strong students split between B and D",
}


def exam_responses(n_students: int = 150, n_items: int = 20, seed: int = 2):
    """MCQ answers (A-D) of `n_students` to `n_items` questions, plus the answer key.

    Generated with a two-parameter logistic IRT model plus deliberate flaws (see ITEM_STORY), so item analysis
    has real problems to find. Returns (responses, key) where responses has one row per student.
    """
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 1, n_students)
    items = [f"Q{i:02d}" for i in range(1, n_items + 1)]
    b = rng.uniform(-1.2, 1.2, n_items)          # difficulty
    a = rng.uniform(0.8, 1.8, n_items)           # discrimination
    letters = np.array(list("ABCD"))
    key = {it: letters[rng.integers(0, 4)] for it in items}
    # flaws
    idx = {it: i for i, it in enumerate(items)}
    b[idx["Q04"]], a[idx["Q04"]] = -3.2, 1.0
    key["Q09"] = "B"                              # printed key; intended answer is C
    key["Q16"], key["Q19"] = "A", "B"
    resp = {}
    for it in items:
        i = idx[it]
        p_correct = 0.2 + 0.8 / (1 + np.exp(-a[i] * (theta - b[i])))     # 3PL-like with guessing 0.2
        if it == "Q13":                          # beyond everyone: answers are guesses
            p_correct = np.full(n_students, 0.21)
        correct = rng.random(n_students) < p_correct
        right = "C" if it == "Q09" else key[it]
        wrong_opts = [x for x in "ABCD" if x != right]
        if it == "Q09":                          # weak students are drawn to B, the option printed as the key
            wrong = rng.choice(wrong_opts, n_students, p=[0.2, 0.6, 0.2])
        elif it == "Q16":
            wrong_p = [0.5, 0.48, 0.02] if wrong_opts[-1] == "D" else None
            wrong = rng.choice(wrong_opts, n_students, p=wrong_p)
        else:
            wrong = rng.choice(wrong_opts, n_students)
        ans = np.where(correct, right, wrong)
        if it == "Q19":                          # strong students split between B (key) and D
            strong = theta > 0.3
            flip = strong & (rng.random(n_students) < 0.55)
            ans = np.where(flip, "D", ans)
        blank = rng.random(n_students) < 0.01    # a few omitted answers
        resp[it] = np.where(blank, "", ans)
    df = pd.DataFrame(resp)
    df.insert(0, "student", [f"S{i:03d}" for i in range(1, n_students + 1)])
    return df, pd.Series(key, name="key")


# ---------------------------------------------------------------- T003: pre/post test
def pre_post(seed: int = 3) -> pd.DataFrame:
    """Pre- and post-test scores (out of 30) for two sections of one course.

    Built-in story: Section B used active learning (think-pair-share, TBL) and gains more; Section A started
    higher (non-random allocation); a few students near the ceiling; some students missed the post-test
    (attrition), and they were weaker on the pre-test.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for section, n, pre_mu, gain_g in (("A (lecture)", 62, 13.5, 0.22), ("B (active learning)", 58, 11.5, 0.42)):
        pre = np.clip(np.round(rng.normal(pre_mu, 4.2, n)), 2, 29)
        g = np.clip(rng.normal(gain_g, 0.18, n), -0.3, 0.95)
        post = np.clip(np.round(pre + g * (30 - pre) + rng.normal(0, 1.5, n)), 0, 30)
        p_missing = 1 / (1 + np.exp(0.45 * (pre - 9)))           # weaker students more likely to miss
        missing = rng.random(n) < p_missing * 0.5
        post = np.where(missing, np.nan, post)
        for i in range(n):
            rows.append({"student": f"{section[0]}{i + 1:02d}", "section": section, "pre": pre[i], "post": post[i]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- T004: engagement and outcomes
def engagement(n: int = 900, seed: int = 4) -> pd.DataFrame:
    """Weekly online-learning engagement for the first 4 weeks of a semester, background and final outcome.

    Built-in story: early engagement predicts failure, but students schooled in a regional-language medium
    use the online platform less for reasons unrelated to their effort (language of the material), so a
    model that leans on clicks flags them more often than it should.
    """
    rng = np.random.default_rng(seed)
    medium = rng.choice(["English", "Marathi"], n, p=[0.62, 0.38])
    first_gen = rng.random(n) < np.where(medium == "Marathi", 0.55, 0.25)
    hostel = rng.random(n) < 0.42
    gender = rng.choice(["F", "M"], n, p=[0.44, 0.56])
    prior = np.clip(rng.normal(np.where(medium == "Marathi", 70, 73), 9, n), 40, 99)   # 12th-grade %
    motivation = rng.normal(0, 1, n)                                                      # unobserved
    base_clicks = np.exp(3.4 + 0.45 * motivation + 0.01 * (prior - 72) - 0.45 * (medium == "Marathi"))
    weeks = {}
    for w in range(1, 5):
        decay = 1 - 0.06 * w * (motivation < -0.5)
        weeks[f"clicks_w{w}"] = rng.poisson(base_clicks * decay * rng.uniform(0.7, 1.3, n))
    submitted = np.clip(np.round(2 + 1.1 * motivation + 0.03 * (prior - 72) + rng.normal(0, 0.8, n)), 0, 4)
    attendance = np.clip(np.round(80 + 7 * motivation + rng.normal(0, 7, n)), 30, 100)
    z = (-1.0 + 1.3 * motivation + 0.06 * (prior - 72) + 0.35 * (submitted - 2) + 0.03 * (attendance - 80)
         + 0.2 * hostel - 0.15 * first_gen + rng.normal(0, 0.6, n))
    passed = 1 / (1 + np.exp(-(z + 2.0))) > rng.random(n)
    df = pd.DataFrame({"student": [f"U{i:04d}" for i in range(1, n + 1)], "gender": gender, "medium": medium,
                       "first_generation": np.where(first_gen, "Yes", "No"), "hostel": np.where(hostel, "Yes", "No"),
                       "prior_percent": np.round(prior, 1), **weeks, "assignments_submitted": submitted.astype(int),
                       "attendance_pct": attendance, "result": np.where(passed, "Pass", "Fail")})
    return df
