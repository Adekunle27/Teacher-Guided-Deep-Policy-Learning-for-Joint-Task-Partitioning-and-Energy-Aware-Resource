#!/usr/bin/env python3

import argparse, os
import numpy as np, pandas as pd
from scipy import stats


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def fmt(m, s, c):
    return f"{m:.3f} $\\pm$ {s:.3f} ({c:.3f})"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/results.csv")
    ap.add_argument("--proposed", default="Proposed DQN")
    ap.add_argument("--main-scenario", default="Sc-II")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    need = {"algorithm", "scenario", "seed", "latency_ms", "energy_mj"}
    assert need <= set(df.columns), f"missing columns: {need - set(df.columns)}"
    assert a.proposed in set(df.algorithm), f"'{a.proposed}' not in csv"
    algos = [x for x in df.algorithm.unique()]
    scen = sorted(df.scenario.unique())

    # ---- main table (one scenario) -----------------------------------
    d = df[df.scenario == a.main_scenario]
    rows = []
    for al in algos:
        g = d[d.algorithm == al]
        n = g.seed.nunique()
        rows.append(f"{al} & {n} & {fmt(g.latency_ms.mean(), g.latency_ms.std(ddof=1), ci95(g.latency_ms))}"
                    f" & {fmt(g.energy_mj.mean(), g.energy_mj.std(ddof=1), ci95(g.energy_mj))} \\\\")
    write(f"{a.out}/main_results.tex",
          "\\begin{table}[t]\\centering\\footnotesize\n"
          f"\\caption{{{a.main_scenario}: mean $\\pm$ std (95\\% CI) over independent seeds.}}\n"
          "\\begin{tabular}{lccc}\\toprule\nAlgorithm & Seeds & Latency (ms) & Device energy (mJ)\\\\\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

    # ---- scenario table ----------------------------------------------
    rows = []
    for al in algos:
        cells = []
        for s in scen:
            g = df[(df.algorithm == al) & (df.scenario == s)]
            cells.append(f"{g.latency_ms.mean():.2f}/{g.energy_mj.mean():.2f}")
        rows.append(f"{al} & " + " & ".join(cells) + " \\\\")
    write(f"{a.out}/scenario_results.tex",
          "\\begin{table}[t]\\centering\\footnotesize\n"
          "\\caption{Mean latency (ms) / device energy (mJ) per scenario.}\n"
          f"\\begin{{tabular}}{{l{'c' * len(scen)}}}\\toprule\nAlgorithm & " + " & ".join(scen) + " \\\\\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

    # ---- statistical tests vs proposed (main scenario) ---------------
    p = d[d.algorithm == a.proposed].sort_values("seed")
    others = [x for x in algos if x != a.proposed]
    rows = []
    for al in others:
        o = d[d.algorithm == al].sort_values("seed")
        cells = []
        for col in ("latency_ms", "energy_mj"):
            x, y = p[col].values, o[col].values
            if len(x) < 3 or len(y) < 3:
                cells.append("n/a")
                continue
            tt = stats.ttest_ind(x, y, equal_var=False)
            mw = stats.mannwhitneyu(x, y, alternative="two-sided")
            cells.append(f"d={cohen_d(x, y):.2f}, p$_t$={tt.pvalue:.3g}, p$_U$={mw.pvalue:.3g}")
        rows.append(f"{al} & {cells[0]} & {cells[1]} \\\\")
    if len(others) > 1:
        # Holm-style note: report that multiple comparisons were made
        note = f"{len(others)} comparisons: apply Holm--Bonferroni when claiming significance."
    else:
        note = ""
    write(f"{a.out}/stat_tests.tex",
          "\\begin{table}[t]\\centering\\footnotesize\n"
          f"\\caption{{{a.proposed} vs.\\ each method ({a.main_scenario}); Cohen's $d$ (negative = proposed lower), "
          f"Welch $t$ and Mann--Whitney $U$ $p$-values. {note}}}\n"
          "\\begin{tabular}{lcc}\\toprule\nvs. & Latency & Energy\\\\\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
