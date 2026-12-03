"""Step 2 - exploratory analysis with honest uncertainty.

Acceptance is measured as "accepted within WINDOW_DAYS days" on the requests
that have been followed for at least WINDOW_DAYS days (no censoring bias).
Every rate comes with a 95% Wilson interval; groups with fewer than 5
requests are not shown (small-cell suppression).
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from config import C1, C2, C3, INK, LOCAL, MUTED, WINDOW_DAYS, save, style, update_results

import matplotlib.pyplot as plt

Y = f"accepted_{WINDOW_DAYS}d"
ELIG = f"eligible_{WINDOW_DAYS}d"
MIN_CELL = 5


def load():
    d = pd.read_csv(LOCAL, parse_dates=["sent_date"])
    d["lead_time_bucket"] = pd.cut(d["lead_time_days"], [-1, 30, 60, 90, 1000],
                                   labels=["<30 d", "30-60 d", "60-90 d", "90+ d"]).astype(str)
    d["prior_accepted_bucket"] = pd.cut(d["prior_accepted_colleagues"], [-1, 0, 4, 19, 10000],
                                        labels=["0", "1-4", "5-19", "20+"]).astype(str)
    d["bulk"] = d["bulk"].map({True: "bulk send", False: "single send", 1: "bulk send", 0: "single send"})
    d["scope"] = d["scope_international"].map({1: "international scope", 0: "local scope"})
    return d


def rate_table(e, col, order=None):
    g = e.groupby(col)[Y].agg(["sum", "size"]).rename(columns={"sum": "k", "size": "n"})
    g = g[g["n"] >= MIN_CELL]
    lo, hi = proportion_confint(g["k"], g["n"], alpha=0.05, method="wilson")
    g["rate"], g["lo"], g["hi"] = g["k"] / g["n"], lo, hi
    if order:
        g = g.reindex([o for o in order if o in g.index])
    else:
        g = g.sort_values("rate")
    # chi-square test of independence (all groups, including small ones)
    ct = pd.crosstab(e[col], e[Y])
    chi2, p, dof, _ = stats.chi2_contingency(ct) if ct.shape[0] > 1 else (np.nan, np.nan, 0, None)
    return g, float(p)


PANELS = [
    ("seniority", "Seniority (from job title)", ["Individual contributor", "Manager / Lead",
                                                 "Director / Head", "VP", "C-suite & founders",
                                                 "Unclassified"]),
    ("function", "Function (from job title)", None),
    ("client", "Client campaign", None),
    ("country_group", "Country", None),
    ("weekday", "Day of sending", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]),
    ("hour_bucket", "Time of sending (Paris)", ["night (0-6h)", "early (7-9h)", "late morning (10-11h)",
                                               "afternoon (12-17h)", "evening (18-23h)"]),
    ("account_depth_bucket", "Contacts in the same company (CRM)", ["<10", "10-49", "50-199", "200+"]),
    ("prior_accepted_bucket", "Colleagues already connected", ["0", "1-4", "5-19", "20+"]),
    ("lead_time_bucket", "Time in CRM before the invite", ["<30 d", "30-60 d", "60-90 d", "90+ d"]),
    ("title_lang", "Language of the job title", None),
    ("scope", "Scope in the title", None),
    ("bulk", "Sending mode", None),
]


def main():
    style()
    d = load()
    e = d[d[ELIG] == 1]
    base_k, base_n = int(e[Y].sum()), len(e)
    base = base_k / base_n
    blo, bhi = proportion_confint(base_k, base_n, method="wilson")
    out = {"window_days": WINDOW_DAYS, "n_eligible": base_n, "n_accepted_window": base_k,
           "rate": base, "rate_lo": blo, "rate_hi": bhi, "groups": {}}

    fig, axes = plt.subplots(4, 3, figsize=(12, 13.5))
    for ax, (col, title, order) in zip(axes.flat, PANELS):
        g, p = rate_table(e, col, order)
        out["groups"][col] = {"p_chi2": p, "rows": {str(i): {"n": int(r.n), "k": int(r.k), "rate": r.rate,
                                                             "lo": r.lo, "hi": r.hi}
                                                    for i, r in g.iterrows()}}
        y = np.arange(len(g))
        ax.axvline(base, color=MUTED, lw=1, ls="--", zorder=0)
        ax.hlines(y, g["lo"], g["hi"], color=C1, lw=2.2, alpha=.55)
        ax.plot(g["rate"], y, "o", color=C1, ms=6)
        for yi, (_, r) in zip(y, g.iterrows()):
            ax.text(1.0, yi, f"n={int(r.n)}", transform=ax.get_yaxis_transform(), va="center",
                    ha="right", fontsize=7.5, color=MUTED)
        ax.set_yticks(y, [str(i) for i in g.index], fontsize=8)
        ax.set_ylim(-0.8, max(len(g), 4) - 0.2)
        ax.set_xlim(0, max(.75, float(g["hi"].max()) + .05))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(f"{title}\n", fontsize=9.5)
        ax.text(0, 1.02, f"χ² test p = {p:.2g}", transform=ax.transAxes, fontsize=7.5, color=MUTED)
    fig.suptitle(f"Acceptance within {WINDOW_DAYS} days by segment (95% Wilson CI; dashed line = overall {base:.1%},"
                 f" n = {base_n})", x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, .975))
    save(fig, "eda_acceptance_by_segment")

    # --- acceptance lag distribution + weekly trend (shows the censoring problem)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    acc = d[d["accepted"] == 1]["accept_lag_days"]
    xs = np.sort(acc.values)
    a1.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=C1, lw=2)
    a1.axvline(WINDOW_DAYS, color=C2, ls="--", lw=1.2)
    a1.text(WINDOW_DAYS + 1, .3, f"{WINDOW_DAYS}-day window\ncovers {(acc <= WINDOW_DAYS).mean():.0%}",
            color=C2, fontsize=8)
    a1.set_xlim(-1, 60)
    a1.set_xlabel("days between invitation and acceptance (day precision)")
    a1.set_ylabel("share of acceptances")
    a1.set_title("How fast do people accept?")
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

    w = d.assign(week=d["sent_date"].dt.to_period("W").dt.start_time)
    wk = w.groupby("week").agg(n=("accepted", "size"), any_acc=("accepted", "mean"),
                               win=(Y, "sum"), elig=(ELIG, "max"))
    wk["win_rate"] = np.where(wk["elig"] == 1, wk["win"] / wk["n"], np.nan)
    a2.bar(wk.index, wk["n"], width=5, color="#dbe4f3", label="invitations sent")
    a2b = a2.twinx()
    a2b.plot(wk.index, wk["any_acc"], "-o", color=C2, ms=3.5, lw=1.6, label="accepted (any time, as of export)")
    a2b.plot(wk.index, wk["win_rate"], "-o", color=C1, ms=3.5, lw=1.6, label=f"accepted within {WINDOW_DAYS} d")
    a2b.set_ylim(0, .6)
    a2b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a2b.grid(False)
    a2.set_ylabel("invitations / week")
    a2.set_title("Weekly volume and acceptance: recent weeks are censored")
    h1, l1 = a2.get_legend_handles_labels()
    h2, l2 = a2b.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
    a2.tick_params(axis="x", rotation=30, labelsize=7.5)
    fig.tight_layout()
    save(fig, "eda_lag_and_trend")
    out["weekly_invites_mean"] = float(wk["n"].iloc[1:-1].mean())
    out["weekly_invites_max"] = int(wk["n"].max())

    # --- funnel with exact (Clopper-Pearson) intervals for the small stages
    n_inv = len(d)
    n_acc = int(d["accepted"].sum())
    n_msg = int(d["messaged"].sum())
    n_rep = int(d["replied"].sum())
    mature = d[(d["messaged"] == 1) & (d["msg_followup_days"] >= WINDOW_DAYS)]
    k_rm, n_rm = int(mature["replied"].sum()), len(mature)
    rlo, rhi = proportion_confint(k_rm, n_rm, method="beta")
    k_ra, n_ra = n_rep, n_acc
    alo, ahi = proportion_confint(k_ra, n_ra, method="beta")
    out["funnel"] = {"invites": n_inv, "accepted": n_acc, "messaged": n_msg, "replied": n_rep,
                     "reply_per_mature_message": {"k": k_rm, "n": n_rm, "rate": k_rm / n_rm, "lo": rlo, "hi": rhi},
                     "reply_per_acceptance": {"k": k_ra, "n": n_ra, "rate": k_ra / n_ra, "lo": alo, "hi": ahi},
                     "message_per_acceptance": n_msg / n_acc}
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    stages = ["Invited", "Accepted", "Messaged", "Replied"]
    vals = [n_inv, n_acc, n_msg, n_rep]
    cols = [C1, C1, C3, C2]
    for i, (s, v, c) in enumerate(zip(stages, vals, cols)):
        ax.barh(-i, v, color=c, alpha=.85, height=.62)
        ax.text(v + 25, -i, f"{v:,}" + (f"  ({v / vals[i - 1]:.1%} of previous)" if i else ""),
                va="center", fontsize=8.5, color=INK)
    ax.set_yticks([-i for i in range(4)], stages)
    ax.set_xlim(0, n_inv * 1.35)
    ax.set_title("The outreach funnel, Aug-Dec 2026 (2 client campaigns)")
    ax.set_xlabel("contacts")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "eda_funnel")

    update_results("eda", out)
    print(f"base acceptance {base:.3f} [{blo:.3f},{bhi:.3f}] on n={base_n}; replies {n_rep}")


if __name__ == "__main__":
    main()
