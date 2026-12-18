import time
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent
SEED = 42
FEATURES = ["weekly_hours", "pass_rate", "avg_grade", "assignments"]   # workload + outcomes
HOURS_CAPACITY = 45      # realistic weekly study hours a student can sustain
COURSES_PER_SEMESTER = 5


# ------------------------------------------------------------ 1. DATA
def make_synthetic(n=40, seed=SEED):
    rng = np.random.default_rng(seed)
    depts = ["CS", "Math", "Physics", "Business", "Languages", "Engineering"]
    base = {"CS": 9, "Math": 10, "Physics": 10, "Business": 6, "Languages": 5, "Engineering": 11}
    rows = []
    for i in range(n):
        d = rng.choice(depts)
        hours = np.clip(rng.normal(base[d], 1.8), 3, 16)
        lab = int(rng.random() < (0.6 if d in ("Physics", "Engineering", "CS") else 0.1))
        hours += 1.5 * lab
        pass_rate = np.clip(96 - 2.8 * hours + rng.normal(0, 4), 45, 99)
        rows.append({
            "course": f"{d[:3].upper()}{100 + i}",
            "dept": d,
            "credits": int(rng.choice([3, 4, 5], p=[.45, .4, .15])),
            "weekly_hours": round(hours, 1),
            "pass_rate": round(pass_rate, 1),
            "avg_grade": round(np.clip(pass_rate * 0.55 + 25 + rng.normal(0, 3), 40, 95), 1),
            "assignments": int(np.clip(rng.normal(hours * 0.9, 2), 2, 16)),
            "exam_weight": int(rng.choice([30, 40, 50, 60, 70])),
            "has_lab": lab,
            "exam_week": int(rng.integers(14, 17)),   # finals in weeks 14-16
        })
    return pd.DataFrame(rows)


def load_data():
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1])
        print(f"Loaded {len(df)} courses from {sys.argv[1]}")
        return df, "real"
    df = make_synthetic()
    df.to_csv(OUT / "courses_synthetic.csv", index=False)
    print(f"Generated {len(df)} synthetic courses")
    return df, "synthetic"


# ------------------------------------------------------- 2. CLUSTERING
def cluster_courses(df):
    X = StandardScaler().fit_transform(df[FEATURES])
    scores = {}
    for k in range(3, 4):   # three groups: easy / intermediate / hard
        labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
        scores[k] = silhouette_score(X, labels)
    best_k = max(scores, key=scores.get)
    print("Silhouette by k:", {k: round(v, 3) for k, v in scores.items()}, "-> k =", best_k)

    km = KMeans(best_k, n_init=10, random_state=SEED).fit(X)
    df = df.copy()
    df["cluster"] = km.labels_

    # Name clusters by difficulty: high workload + low pass rate = harder
    z = pd.DataFrame(X, columns=FEATURES)
    z["cluster"] = km.labels_
    diff = z.groupby("cluster").apply(
        lambda g: g["weekly_hours"].mean() - g["pass_rate"].mean(), include_groups=False)
    order = diff.sort_values().index.tolist()
    names_by_k = {3: ["Easy", "Intermediate", "Hard"],
                  4: ["Light", "Moderate", "Demanding", "Very demanding"],
                  5: ["Light", "Moderate", "Demanding", "Very demanding", "Extreme"],
                  6: ["Light", "Easy-moderate", "Moderate", "Demanding", "Very demanding", "Extreme"]}
    names = names_by_k[best_k]
    label_map = {c: names[i] for i, c in enumerate(order)}
    df["level"] = df["cluster"].map(label_map)
    df["difficulty_rank"] = df["cluster"].map({c: i for i, c in enumerate(order)})
    return df, X, scores


# ---------------------------------------------------------- 3. RISK SCORE
def semester_risk(courses):
    """Higher = riskier. courses is a DataFrame slice of the catalogue."""
    load = courses["weekly_hours"].sum() / HOURS_CAPACITY
    hard = (courses["difficulty_rank"] >= 2).sum()   # Demanding or harder
    clashes = courses["exam_week"].value_counts().clip(lower=1).sub(1).sum()
    labs = courses["has_lab"].sum()
    fail_prob = (100 - courses["pass_rate"]).mean() / 100
    return round(2.0 * load + 0.8 * hard + 0.6 * clashes + 0.3 * labs + 3.0 * fail_prob, 2)


def explore_combinations(df, n_samples=30000):
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(df))
    seen, rows = set(), []
    while len(rows) < n_samples:
        combo = tuple(sorted(rng.choice(idx, COURSES_PER_SEMESTER, replace=False)))
        if combo in seen:
            continue
        seen.add(combo)
        sel = df.iloc[list(combo)]
        rows.append({"courses": ", ".join(sel["course"]),
                     "hours": round(sel["weekly_hours"].sum(), 1),
                     "risk": semester_risk(sel)})
    return pd.DataFrame(rows).sort_values("risk").reset_index(drop=True)


# -------------------------------------------------------------- 4. PLOTS
def make_plots(df, X, combos, scores):
    pcs = PCA(2, random_state=SEED).fit_transform(X)
    plt.figure(figsize=(8, 6))
    for lvl in df.sort_values("difficulty_rank")["level"].unique():
        m = df["level"] == lvl
        plt.scatter(pcs[m, 0], pcs[m, 1], s=df.loc[m, "credits"] * 40, alpha=.75, label=lvl)
    for i, c in enumerate(df["course"]):
        plt.annotate(c, pcs[i], fontsize=6, alpha=.7)
    plt.title("Course difficulty map (PCA view of clusters)")
    plt.xlabel("Component 1"); plt.ylabel("Component 2"); plt.legend(title="Cluster")
    plt.tight_layout(); plt.savefig(OUT / "01_difficulty_map.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4.5))
    for lvl in df.sort_values("difficulty_rank")["level"].unique():
        m = df["level"] == lvl
        plt.scatter(df.loc[m, "weekly_hours"], df.loc[m, "pass_rate"], label=lvl, alpha=.8)
    plt.xlabel("Weekly workload (hours)"); plt.ylabel("Pass rate (%)")
    plt.title("Workload vs pass rate"); plt.legend()
    plt.tight_layout(); plt.savefig(OUT / "02_workload_vs_pass_rate.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(combos["risk"], bins=40, color="#4C72B0")
    for q, col in ((0.1, "green"), (0.9, "red")):
        plt.axvline(combos["risk"].quantile(q), color=col, ls="--",
                    label=f"{int(q*100)}th percentile")
    plt.xlabel("Semester risk score"); plt.ylabel("Number of timetables")
    plt.title("Risk across 30,000 possible 5-course semesters"); plt.legend()
    plt.tight_layout(); plt.savefig(OUT / "03_risk_distribution.png", dpi=150); plt.close()

    plt.figure(figsize=(5.5, 3.5))
    plt.plot(list(scores), list(scores.values()), "o-")
    plt.xlabel("Number of clusters (k)"); plt.ylabel("Silhouette score")
    plt.title("Choosing k"); plt.tight_layout()
    plt.savefig(OUT / "04_choose_k.png", dpi=150); plt.close()


def recommend(df, n=COURSES_PER_SEMESTER, tries=20000):
    """Lowest-risk semester that still mixes easy, intermediate and hard courses."""
    rng = np.random.default_rng(SEED)
    best, best_risk = None, 1e9
    for _ in range(tries):
        idx = rng.choice(len(df), n, replace=False)
        sel = df.iloc[idx]
        if sel["level"].nunique() < df["level"].nunique():
            continue
        r = semester_risk(sel)
        if r < best_risk:
            best, best_risk = sel, r
    return best.sort_values(["difficulty_rank", "weekly_hours"]), best_risk


def print_lists(df):
    for lvl in df.sort_values("difficulty_rank")["level"].unique():
        g = df[df["level"] == lvl].sort_values("weekly_hours")
        print(f"\n{lvl.upper()} COURSES ({len(g)})  avg {g.weekly_hours.mean():.1f} h/week, {g.pass_rate.mean():.0f}% pass")
        for _, r in g.iterrows():
            print(f"  - {r.course:8s} {r.weekly_hours:5.1f} h/week  {r.pass_rate:5.1f}% pass")


def assess(df, course_codes):
    """Check a specific timetable, e.g. assess(df, ['CS100', 'MAT101', ...])."""
    sel = df[df["course"].isin(course_codes)]
    return semester_risk(sel), sel[["course", "level", "weekly_hours", "pass_rate", "exam_week"]]

def benchmark():
    for n in [40, 200, 1000, 4000]:
        df = make_synthetic(n)

        start = time.perf_counter()
        cluster_courses(df)
        t_cluster = time.perf_counter() - start

        codes = list(df["course"])[:100]
        by_code = {c: i for i, c in enumerate(df["course"])}   # hash table

        start = time.perf_counter()
        for c in codes:
            df[df["course"] == c]          # scan the table
        t_scan = time.perf_counter() - start

        start = time.perf_counter()
        for c in codes:
            by_code[c]                     # hash table lookup
        t_hash = time.perf_counter() - start

        print(f"n={n}: clustering {t_cluster:.3f}s | 100 scans {t_scan:.4f}s | 100 hash lookups {t_hash:.6f}s")


def test():
    courses = pd.DataFrame({
        "weekly_hours": [10, 11, 5], "pass_rate": [68, 61, 85],
        "has_lab": [1, 0, 0], "exam_week": [15, 15, 16],
        "difficulty_rank": [1, 2, 0]})
    assert semester_risk(courses) == 3.72      # matches the hand calculation
    print("risk test passed")

# ----------------------------------------------------------------- MAIN
def main():
    df, source = load_data()
    df, X, scores = cluster_courses(df)

    summary = df.groupby("level").agg(
        courses=("course", "count"), hours=("weekly_hours", "mean"),
        pass_rate=("pass_rate", "mean"), avg_grade=("avg_grade", "mean"),
        exam_weight=("exam_weight", "mean")).round(1).sort_values("pass_rate", ascending=False)
    print("\nCluster profiles:\n", summary.to_string())

    print_lists(df)
    rec, rec_risk = recommend(df)
    print(f"\nRECOMMENDED SEMESTER (risk {rec_risk}):")
    for _, r in rec.iterrows():
        print(f"  - {r.course:8s} {r.level:13s} {r.weekly_hours:5.1f} h/week  {r.pass_rate:5.1f}% pass  exam week {r.exam_week}")
    print(f"  Total: {rec.weekly_hours.sum():.1f} study hours/week")
    rec.to_csv(OUT / "recommended_semester.csv", index=False)
    df.sort_values(["difficulty_rank", "weekly_hours"])[["course", "level", "weekly_hours", "pass_rate"]] \
        .to_csv(OUT / "courses_by_difficulty.csv", index=False)

    combos = explore_combinations(df)
    print("\nSafest semesters:\n", combos.head(3).to_string(index=False))
    print("\nRiskiest semesters:\n", combos.tail(3).to_string(index=False))

    make_plots(df, X, combos, scores)
    df.to_csv(OUT / "courses_clustered.csv", index=False)
    combos.head(20).to_csv(OUT / "safest_semesters.csv", index=False)
    combos.tail(20).to_csv(OUT / "riskiest_semesters.csv", index=False)

    risk, detail = assess(df, combos.iloc[-1]["courses"].split(", "))
    print(f"\nExample check of the riskiest timetable (risk {risk}):\n", detail.to_string(index=False))
    print("\nDone. Files saved to", OUT)


if __name__ == "__main__":
    main()
    benchmark()
    test()