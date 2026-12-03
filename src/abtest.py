"""Step 6 - design of the next experiment (power analysis).

Observational data can suggest, only an experiment can prove. This script sizes
a randomized test for the next campaign:
* primary metric: acceptance within WINDOW_DAYS days (frequent enough to test);
* replies are too rare: we show how many messages a reply test would need;
* company clustering: if whole companies are randomized, the sample size is
  inflated by the design effect 1 + (m - 1) * ICC.
"""

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

import matplotlib.pyplot as plt

from config import C1, C2, C3, INK, LOCAL, MUTED, WINDOW_DAYS, load_results, save, style, update_results

ALPHA, POWER = 0.05, 0.80


def n_per_arm(p0, p1):
    es = abs(proportion_effectsize(p1, p0))
    return int(np.ceil(NormalIndPower().solve_power(es, alpha=ALPHA, power=POWER, ratio=1)))


def icc_anova(df, y, g):
    """One-way ANOVA estimator of the intra-class correlation for a binary outcome."""
    grp = df.groupby(g)[y]
    k = grp.ngroups
    n_i = grp.size().values
    N = n_i.sum()
    means = grp.mean().values
    gm = df[y].mean()
    msb = np.sum(n_i * (means - gm) ** 2) / (k - 1)
    msw = np.sum(grp.apply(lambda s: ((s - s.mean()) ** 2).sum()).values) / (N - k)
    n0 = (N - np.sum(n_i ** 2) / N) / (k - 1)
    return float(max((msb - msw) / (msb + (n0 - 1) * msw), 0.0))


def main():
    style()
    d = pd.read_csv(LOCAL)
    e = d[d[f"eligible_{WINDOW_DAYS}d"] == 1]
    y = f"accepted_{WINDOW_DAYS}d"
    p0 = float(e[y].mean())
    icc = icc_anova(e, y, "company")
    res = load_results()
    weekly = res.get("eda", {}).get("weekly_invites_mean", 150.0)
    reply_rate = res["eda"]["funnel"]["reply_per_mature_message"]["rate"]

    out = {"baseline_acceptance": p0, "icc_company": icc, "alpha": ALPHA, "power": POWER,
           "weekly_invites": weekly, "designs": {}}
    for mde in [0.03, 0.05, 0.08, 0.10]:
        n = n_per_arm(p0, p0 + mde)
        m = 10   # invitations per company per arm if whole companies are randomized
        deff = 1 + (m - 1) * icc
        out["designs"][f"+{int(mde * 100)}pts"] = {
            "n_per_arm_individual": n, "weeks_individual": 2 * n / weekly,
            "design_effect_company_randomized": deff, "n_per_arm_company_randomized": int(np.ceil(n * deff)),
            "weeks_company_randomized": 2 * n * deff / weekly}
    out["reply_test"] = {"baseline_reply_per_message": reply_rate,
                         "n_messages_per_arm_to_detect_+50pct_relative": n_per_arm(reply_rate, reply_rate * 1.5),
                         "n_messages_per_arm_to_detect_doubling": n_per_arm(reply_rate, reply_rate * 2)}

    # power curves
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ns = np.arange(50, 3001, 25)
    for mde, c in [(0.03, C2), (0.05, C1), (0.08, C3)]:
        es = abs(proportion_effectsize(p0 + mde, p0))
        pw = [NormalIndPower().power(es, nobs1=n, alpha=ALPHA, ratio=1) for n in ns]
        ax.plot(ns, pw, color=c, lw=2, label=f"+{int(mde * 100)} pts ({p0:.0%} → {p0 + mde:.0%})")
    ax.axhline(POWER, color=MUTED, ls="--", lw=1)
    ax.set_xlabel("invitations per arm (individual randomization, stratified by client and company)")
    ax.set_ylabel("statistical power")
    ax.set_title("How big must the next experiment be? (two-sided test, α = 0.05)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    save(fig, "abtest_power")
    update_results("abtest", out)
    print(out)


if __name__ == "__main__":
    main()
