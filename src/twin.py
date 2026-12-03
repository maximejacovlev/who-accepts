"""Step 5 - a Monte Carlo "digital twin" of the outreach funnel.

    invitations --(accept, delay)--> connections --(message)--> conversations --(reply)--> replies

Each simulated run first draws the PARAMETERS from their uncertainty
(Bayesian Beta posteriors; bootstrap replicates of the forward-tested lift
curve), then draws the OUTCOMES (beta-binomial acceptance per company batch,
to reproduce company-level over-dispersion; empirical acceptance-delay
distribution; binomial messaging and replies). Repeating this 20,000 times
gives a distribution of outcomes, not a single number.

Validation: the twin is calibrated on invitations sent before a cut-off date
and asked to forecast the weekly number of acceptances afterwards, given the
actual invitation volumes. We report how often the truth falls in the 90% band.
"""

import json

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from config import C1, C2, C3, C4, INK, LOCAL, MUTED, RES, SEED, WINDOW_DAYS, save, style, update_results

WEEKS_PER_MONTH = 52 / 12
BATCH = 10            # invitations per company batch (median invites per company-week is close to this)
N_SIM = 20000


def calibration():
    d = pd.read_csv(LOCAL)
    cal = json.loads((RES / "twin_calibration.json").read_text())
    e = d[d[f"eligible_{WINDOW_DAYS}d"] == 1]
    k, n = int(e[f"accepted_{WINDOW_DAYS}d"].sum()), len(e)
    lags = d.loc[(d.accepted == 1) & (d.accept_lag_days <= WINDOW_DAYS), "accept_lag_days"].astype(int)
    pmf = np.bincount(lags, minlength=WINDOW_DAYS + 1) / len(lags)
    mature_msg = d[(d.messaged == 1) & (d.msg_followup_days >= WINDOW_DAYS)]
    acc_old = d[(d.accepted == 1) & (d.followup_days >= 60)]   # old enough to have been messaged
    return {
        "accept": {"k": k, "n": n},
        "segments": cal["segments"],
        "lift_boot": {s: np.array(v) for s, v in cal["lift_boot"].items()},
        "lift_point": cal["lift_point"],
        "rho": cal["overdispersion_rho"],
        "lag_pmf": pmf,
        "message": {"k": int(acc_old.messaged.sum()), "n": len(acc_old)},
        "reply": {"k": int(mature_msg.replied.sum()), "n": len(mature_msg)},
        "exec_share_observed": float(d.seniority.isin(["C-suite & founders", "VP"]).mean()),
    }


def simulate_month(cal, invites_per_week, target_share=1.0, exec_share=None, message_rate=None,
                   n_sim=N_SIM, rng=None):
    """Steady-state monthly outcomes. Returns dict of arrays (one value per simulated month)."""
    rng = rng or np.random.default_rng(SEED)
    exec_share = cal["exec_share_observed"] if exec_share is None else exec_share
    seg = cal["segments"]
    p_ex = rng.beta(1 + seg["exec"]["k"], 1 + seg["exec"]["n"] - seg["exec"]["k"], n_sim)
    p_no = rng.beta(1 + seg["non_exec"]["k"], 1 + seg["non_exec"]["n"] - seg["non_exec"]["k"], n_sim)
    p = exec_share * p_ex + (1 - exec_share) * p_no
    key = f"{round(target_share, 1):.1f}"
    lift = rng.choice(cal["lift_boot"][key], n_sim) if key != "1.0" else np.ones(n_sim)
    p = np.clip(p * lift, 0.001, 0.95)
    if message_rate is None:
        m = cal["message"]
        message_rate = rng.beta(1 + m["k"], 1 + m["n"] - m["k"], n_sim)
    r = cal["reply"]
    q = rng.beta(1 + r["k"], 1 + r["n"] - r["k"], n_sim)
    inv = int(round(invites_per_week * WEEKS_PER_MONTH))
    n_batches = int(np.ceil(inv / BATCH))
    rho = cal["rho"]
    a, b = p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho
    pc = rng.beta(a[:, None], b[:, None], (n_sim, n_batches))          # company-level rates
    sizes = np.full(n_batches, BATCH)
    sizes[-1] = inv - BATCH * (n_batches - 1)
    acc = rng.binomial(sizes[None, :], pc).sum(1)
    msg = rng.binomial(acc, message_rate)
    rep = rng.binomial(msg, q)
    return {"invites": inv, "accepted": acc, "messaged": msg, "replies": rep, "p": p}


def backtest(cal_cut="2026-10-19", horizon_end="2026-11-30", n_sim=5000, seed=SEED):
    """Calibrate on invitations sent before cal_cut; forecast weekly acceptances after it."""
    rng = np.random.default_rng(seed)
    d = pd.read_csv(LOCAL, parse_dates=["sent_date"])
    cut = pd.Timestamp(cal_cut)
    past = d[(d.sent_date < cut - pd.Timedelta(days=WINDOW_DAYS))]
    k, n = int(past[f"accepted_{WINDOW_DAYS}d"].sum()), len(past)
    lags = past.loc[(past.accepted == 1) & (past.accept_lag_days <= WINDOW_DAYS), "accept_lag_days"].astype(int)
    pmf = np.bincount(lags, minlength=WINDOW_DAYS + 1) / len(lags)
    g = past.groupby("company")[f"accepted_{WINDOW_DAYS}d"].agg(["sum", "size"])
    g = g[g["size"] >= 10]
    ph = g["sum"].sum() / g["size"].sum()
    s2 = np.average((g["sum"] / g["size"] - ph) ** 2, weights=g["size"])
    nb = g["size"].mean()
    rho = float(np.clip((s2 * nb / (ph * (1 - ph)) - 1) / (nb - 1), 0.001, 0.5))
    # future: actual daily invitation counts per company (the twin is told the volumes, not the outcomes)
    fut = d[(d.sent_date >= cut) & (d.sent_date <= pd.Timestamp(horizon_end))]
    days = pd.date_range(cut, pd.Timestamp(horizon_end))
    batches = fut.groupby(["sent_date", "company"]).size().reset_index(name="n")
    day_idx = ((batches["sent_date"] - cut).dt.days).values
    sizes = batches["n"].values
    acc_daily = np.zeros((n_sim, len(days) + WINDOW_DAYS + 1))
    p = rng.beta(1 + k, 1 + n - k, n_sim)
    a, b = p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho
    for j, (di, sz) in enumerate(zip(day_idx, sizes)):
        pc = rng.beta(a, b)
        acc = rng.binomial(sz, pc)
        # spread each batch's acceptances over the delay distribution
        delays = rng.multinomial(acc, pmf)                 # (n_sim, delay days)
        acc_daily[:, di:di + len(pmf)] += delays
    sim = pd.DataFrame(acc_daily[:, :len(days)], columns=days)
    weeks = sim.T.groupby(pd.Index(days).to_period("W").start_time).sum().T
    # truth: acceptances (by acceptance date) of the invitations sent in the forecast period, within the window
    fut_acc = fut[(fut.accepted == 1) & (fut.accept_lag_days <= WINDOW_DAYS)].copy()
    fut_acc["acc_date"] = fut_acc["sent_date"] + pd.to_timedelta(fut_acc["accept_lag_days"], unit="D")
    truth = fut_acc[fut_acc.acc_date <= pd.Timestamp(horizon_end)].groupby(
        fut_acc["acc_date"].dt.to_period("W").dt.start_time).size()
    truth = truth.reindex(weeks.columns, fill_value=0)
    lo, med, hi = weeks.quantile(.05), weeks.median(), weeks.quantile(.95)
    inside = ((truth >= lo) & (truth <= hi))
    # keep only complete weeks in the forecast window
    full_weeks = [w for w in weeks.columns if w >= cut and w + pd.Timedelta(days=6) <= pd.Timestamp(horizon_end)]
    return {"weeks": [str(w.date()) for w in full_weeks],
            "truth": [int(truth[w]) for w in full_weeks],
            "lo": [float(lo[w]) for w in full_weeks], "median": [float(med[w]) for w in full_weeks],
            "hi": [float(hi[w]) for w in full_weeks],
            "coverage_90": float(np.mean([inside[w] for w in full_weeks])),
            "n_weeks": len(full_weeks), "calibration_n": n, "calibration_rate": k / n, "rho": rho,
            "total_truth": int(sum(truth[w] for w in full_weeks)),
            "total_median": float(sum(med[w] for w in full_weeks)),
            "total_lo": float(np.percentile(weeks[full_weeks].sum(1), 5)),
            "total_hi": float(np.percentile(weeks[full_weeks].sum(1), 95))}


def main():
    style()
    rng = np.random.default_rng(SEED)
    cal = calibration()
    res = {"calibration": {"accept": cal["accept"], "message": cal["message"], "reply": cal["reply"],
                           "rho": cal["rho"], "exec_share_observed": cal["exec_share_observed"],
                           "lift_point": cal["lift_point"]}}

    # --- scenarios
    scen = []
    for inv in [100, 150, 200]:
        for ts in [1.0, 0.5, 0.2]:
            for mr in [None, 1.0]:
                s = simulate_month(cal, inv, ts, message_rate=mr, rng=rng)
                scen.append({"invites_per_week": inv, "target_share": ts,
                             "message_rate": "observed" if mr is None else mr,
                             "accepted_mean": float(s["accepted"].mean()),
                             "accepted_p5": float(np.percentile(s["accepted"], 5)),
                             "accepted_p95": float(np.percentile(s["accepted"], 95)),
                             "replies_mean": float(s["replies"].mean()),
                             "replies_p5": float(np.percentile(s["replies"], 5)),
                             "replies_p95": float(np.percentile(s["replies"], 95)),
                             "p_replies_ge_5": float((s["replies"] >= 5).mean()),
                             "p_zero_replies": float((s["replies"] == 0).mean())})
    res["scenarios"] = scen
    sd = pd.DataFrame(scen)

    # --- what moves the needle? one-at-a-time sensitivity around the status quo
    base = dict(invites_per_week=150, target_share=1.0, exec_share=cal["exec_share_observed"], message_rate=None)
    def mean_rep(**kw):
        args = {**base, **kw}
        return float(simulate_month(cal, args["invites_per_week"], args["target_share"], args["exec_share"],
                                    args["message_rate"], n_sim=20000, rng=np.random.default_rng(SEED))["replies"].mean())
    b0 = mean_rep()
    tor = {
        "Weekly invitations 100 → 200": (mean_rep(invites_per_week=100), mean_rep(invites_per_week=200)),
        f"Message every new connection ({cal['message']['k'] / cal['message']['n']:.0%} → 100%)": (b0, mean_rep(message_rate=1.0)),
        "Targeting: invite top 50% of ranked list": (b0, mean_rep(target_share=0.5)),
        "Targeting: invite top 20% of ranked list": (b0, mean_rep(target_share=0.2)),
        "Executive share 40% → 10%": (mean_rep(exec_share=0.4), mean_rep(exec_share=0.1)),
    }
    # reply-rate uncertainty (reported, not a lever): 90% posterior interval
    r = cal["reply"]
    from scipy.stats import beta as B
    qlo, qhi = B.ppf([.05, .95], 1 + r["k"], 1 + r["n"] - r["k"])
    res["sensitivity"] = {"baseline_replies_per_month": b0,
                          "levers": {k: {"low": v[0], "high": v[1]} for k, v in tor.items()},
                          "reply_rate_posterior_90": [float(qlo), float(qhi)]}

    # --- back-test
    bt = backtest()
    res["backtest"] = bt

    # --- figures
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), gridspec_kw={"width_ratios": [1.1, 0.9, 1.0]})
    ax = axes[0]
    x = np.arange(len(bt["weeks"]))
    ax.fill_between(x, bt["lo"], bt["hi"], color=C1, alpha=.18, label="twin: 90% forecast band")
    ax.plot(x, bt["median"], color=C1, lw=1.8, label="twin: median forecast")
    ax.plot(x, bt["truth"], "o", color=C2, ms=6, label="what actually happened")
    ax.set_xticks(x, [w[5:] for w in bt["weeks"]], rotation=30, fontsize=7.5)
    ax.set_ylabel("acceptances per week")
    ax.set_title(f"Back-test: forecast after {bt['weeks'][0][5:]} (calibrated on earlier data)\n"
                 f"{bt['coverage_90']:.0%} of weeks inside the 90% band", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1]
    sub = sd[sd.message_rate == "observed"]
    for i, ts in enumerate([1.0, 0.5, 0.2]):
        s_ = sub[sub.target_share == ts]
        xx = np.array([100, 150, 200]) + (i - 1) * 9
        ax.errorbar(xx, s_.replies_mean, yerr=[s_.replies_mean - s_.replies_p5, s_.replies_p95 - s_.replies_mean],
                    fmt="o", color=[C1, C3, C2][i], capsize=3, lw=1.5,
                    label={1.0: "no targeting", 0.5: "top 50% of each list", 0.2: "top 20% of each list"}[ts])
    ax.set_xticks([100, 150, 200])
    ax.set_xlabel("invitations per week")
    ax.set_ylabel("replies per month (mean, 5-95%)")
    ax.set_title("Scenarios: volume vs targeting", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[2]
    lv = res["sensitivity"]["levers"]
    names = list(lv)
    lows = np.array([lv[n]["low"] for n in names]) - b0
    highs = np.array([lv[n]["high"] for n in names]) - b0
    order = np.argsort(np.abs(highs - lows))
    for j, i in enumerate(order):
        ax.barh(j, highs[i] - lows[i], left=b0 + lows[i], color=C1 if highs[i] >= lows[i] else C2, alpha=.8)
    ax.axvline(b0, color=INK, lw=1)
    ax.set_xlim(b0 + min(lows.min(), highs.min()) - 0.4, b0 + max(lows.max(), highs.max()) + 0.4)
    ax.set_yticks(range(len(names)), [names[i] for i in order], fontsize=7.5)
    ax.set_xlabel("expected replies per month")
    ax.set_title(f"What moves the needle? (status quo: 150 invites/week,\n{b0:.1f} replies/month)", fontsize=9.5)
    fig.tight_layout()
    save(fig, "twin_backtest_scenarios")

    # parameters for the interactive HTML twin
    js = {"accept": cal["accept"], "segments": cal["segments"], "message": cal["message"],
          "reply": cal["reply"], "rho": cal["rho"], "batch": BATCH,
          "exec_share_observed": cal["exec_share_observed"],
          "lift_boot": {k: [round(x, 4) for x in v.tolist()] for k, v in cal["lift_boot"].items()},
          "lag_pmf": [round(x, 5) for x in cal["lag_pmf"].tolist()]}
    (RES / "twin_params.json").write_text(json.dumps(js))
    update_results("twin", res)
    print("baseline", b0, "backtest coverage", bt["coverage_90"], bt["total_truth"], bt["total_median"])
    print(sd[sd.message_rate == "observed"][["invites_per_week", "target_share", "accepted_mean", "replies_mean",
                                             "replies_p5", "replies_p95"]].round(1).to_string())
    print(res["sensitivity"])


if __name__ == "__main__":
    main()
