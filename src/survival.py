"""Step 4 - time-to-acceptance as a survival problem.

Every invitation is followed from its send date to its acceptance (event) or
to the export date, 3 Dec 2026 (right-censored). This uses ALL 2,559
invitations, including the recent ones the classification models must drop.

Acceptance dates have day precision, so event times are placed at the middle
of the day (+0.5 d). Censored times are whole days of follow-up.

* Kaplan-Meier curves (shown as cumulative acceptance 1 - S(t)) by segment, log-rank tests.
* Mixture-cure Weibull model: a share of people will never accept; the others
  accept after a Weibull-distributed delay.
* Cox proportional-hazards model with company-clustered SEs, stratified by
  client, plus Schoenfeld-residual tests of the proportional-hazards assumption.
"""

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullFitter
from lifelines.fitters.mixture_cure_fitter import MixtureCureFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test

import matplotlib.pyplot as plt

from config import C1, C2, C3, C4, LOCAL, MUTED, PALETTE, save, style, update_results


def load():
    d = pd.read_csv(LOCAL)
    d["T"] = np.where(d["accepted"] == 1, d["accept_lag_days"] + 0.5, d["followup_days"]).astype(float)
    d["T"] = d["T"].clip(lower=0.5)
    d["E"] = d["accepted"]
    d["seniority_group"] = d["seniority"].replace({"C-suite & founders": "C-suite / VP", "VP": "C-suite / VP",
                                                    "Unclassified": "Other / unclassified",
                                                    "Individual contributor": "Individual contributor"})
    top_fun = ["Risk, compliance & legal", "Sales & partnerships", "Finance", "IT, data & digital"]
    d["function_group"] = d["function"].where(d["function"].isin(top_fun), "Other functions")
    return d


def km_panel(ax, d, col, order, title, res):
    out = {}
    for i, lev in enumerate(order):
        m = d[col] == lev
        if m.sum() < 30:
            continue
        km = KaplanMeierFitter().fit(d.loc[m, "T"], d.loc[m, "E"], label=f"{lev} (n={m.sum()})")
        cum = 1 - km.survival_function_
        ci = 1 - km.confidence_interval_
        ax.step(cum.index, cum.iloc[:, 0], where="post", color=PALETTE[i % len(PALETTE)], lw=1.8,
                label=f"{lev} (n={m.sum()})")
        ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], step="post",
                        color=PALETTE[i % len(PALETTE)], alpha=.12, lw=0)
        out[lev] = {"n": int(m.sum()),
                    "acc_7d": float(1 - km.predict(7.5)), "acc_21d": float(1 - km.predict(21.5)),
                    "acc_60d": float(1 - km.predict(60.5))}
    lr = multivariate_logrank_test(d["T"], d[col], d["E"])
    ax.set_title(f"{title}\nlog-rank p = {lr.p_value:.2g}", fontsize=9.5)
    ax.set_xlim(0, 70)
    ax.set_ylim(0, .65)
    ax.set_xlabel("days since invitation")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=7, loc="lower right")
    res[col] = {"logrank_p": float(lr.p_value), "levels": out}


def main():
    style()
    d = load()
    res = {"n": len(d), "events": int(d.E.sum()), "censored": int((1 - d.E).sum())}

    km = KaplanMeierFitter().fit(d["T"], d["E"])
    res["overall"] = {"acc_1d": float(1 - km.predict(1.5)), "acc_7d": float(1 - km.predict(7.5)),
                      "acc_21d": float(1 - km.predict(21.5)), "acc_60d": float(1 - km.predict(60.5)),
                      "acc_90d": float(1 - km.predict(90.5))}

    # mixture cure model: P(never accepts) and the delay distribution of those who do
    mcf = MixtureCureFitter(base_fitter=WeibullFitter()).fit(d["T"], d["E"])
    cure = float(mcf.cured_fraction_)
    s = mcf.summary
    res["cure_model"] = {"never_accept": cure, "never_accept_ci": [float(s.loc["cured_fraction_", "coef lower 95%"]),
                                                                  float(s.loc["cured_fraction_", "coef upper 95%"])],
                         "eventual_acceptance": 1 - cure,
                         "weibull_lambda": float(mcf.lambda_), "weibull_rho": float(mcf.rho_),
                         "median_delay_if_accepts_days": float(mcf.lambda_ * np.log(2) ** (1 / mcf.rho_))}

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    # panel A: overall KM vs cure model
    ax = axes[0, 0]
    cum = 1 - km.survival_function_
    ci = 1 - km.confidence_interval_
    ax.step(cum.index, cum.iloc[:, 0], where="post", color=C1, lw=2, label="Kaplan-Meier (all 2,559 invitations)")
    ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], step="post", color=C1, alpha=.15, lw=0)
    t = np.linspace(0.01, 110, 300)
    ax.plot(t, 1 - mcf.survival_function_at_times(t).values, color=C2, ls="--", lw=1.6,
            label=f"mixture-cure Weibull fit (plateau {1 - cure:.0%})")
    ax.axhline(1 - cure, color=C2, lw=.8, alpha=.5)
    ax.set_xlim(0, 110)
    ax.set_ylim(0, .5)
    ax.set_xlabel("days since invitation")
    ax.set_ylabel("cumulative share accepted")
    ax.set_title("Time to acceptance, with right-censoring at export")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=7.5, loc="lower right")
    km_panel(axes[0, 1], d, "client", ["client_A", "client_C"], "By client campaign", res)
    km_panel(axes[1, 0], d, "seniority_group", ["Individual contributor", "Manager / Lead", "Director / Head",
                                                "C-suite / VP"], "By seniority", res)
    km_panel(axes[1, 1], d, "function_group", ["Sales & partnerships", "IT, data & digital", "Finance",
                                               "Risk, compliance & legal", "Other functions"], "By function", res)
    for a in axes.flat:
        a.set_ylabel("cumulative share accepted")
    fig.tight_layout()
    save(fig, "survival_km")

    # Cox model, stratified by client, clustered by company
    X = pd.get_dummies(d[["seniority_group", "function_group"]], drop_first=False, dtype=float)
    X = X.drop(columns=["seniority_group_Manager / Lead", "function_group_Other functions"])
    X["company_track_rate"] = (d["company_track_rate"] - d["company_track_rate"].mean()) / d["company_track_rate"].std()
    X["log_account_depth"] = np.log1p(d["account_depth"])
    X["log_account_depth"] = (X["log_account_depth"] - X["log_account_depth"].mean()) / X["log_account_depth"].std()
    X["T"], X["E"], X["client"], X["company"] = d["T"], d["E"], d["client"], d["company"]
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(X, "T", "E", strata=["client"], cluster_col="company")
    sm = cph.summary
    res["cox"] = {"concordance": float(cph.concordance_index_),
                  "terms": {i: {"hr": float(r["exp(coef)"]), "lo": float(r["exp(coef) lower 95%"]),
                                "hi": float(r["exp(coef) upper 95%"]), "p": float(r["p"])}
                            for i, r in sm.iterrows()}}
    ph = proportional_hazard_test(cph, X, time_transform="rank")
    res["cox"]["ph_test"] = {str(i): float(p) for i, p in ph.summary["p"].items()}
    res["cox"]["ph_global_min_p"] = float(ph.summary["p"].min())
    update_results("survival", res)
    print({k: res[k] for k in ["overall", "cure_model"]})
    print({k: (round(v["hr"], 2), round(v["p"], 3)) for k, v in res["cox"]["terms"].items()},
          res["cox"]["concordance"], res["cox"]["ph_test"])


if __name__ == "__main__":
    main()
