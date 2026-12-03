"""Step 3 - predictive models of acceptance, evaluated forward in time.

* Target: accepted within WINDOW_DAYS days, on requests followed >= WINDOW_DAYS days.
* Split: the most recent TEST_SHARE of eligible requests (by send time) is the
  test set; models never see the future.
* Models: (0) base rate, (1) client-only logistic baseline, (2) regularized
  logistic regression, (3) histogram gradient boosting.
* Inference: a separate GLM on all eligible data with company-clustered
  standard errors gives odds ratios with honest 95% intervals.
* Explanations: SHAP values of the boosting model on the test set.
* Business use: gain curve (share of acceptances captured when contacting
  only the top-k% ranked prospects) with bootstrap intervals.
"""

import json

import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import matplotlib.pyplot as plt

from config import (C1, C2, C3, C4, INK, LOCAL, MUTED, N_BOOT, RES, SEED, TEST_SHARE, WINDOW_ALT,
                    WINDOW_DAYS, save, style, update_results)

CAT = ["client", "seniority", "function", "country_group", "weekday", "hour_bucket", "title_lang"]
BIN = ["scope_international", "deputy_or_junior", "multi_role", "bulk"]
NUM = ["log_account_depth", "log_prior_invited", "log_prior_accepted", "company_track_rate",
       "log_company_mature_invites", "log_lead_time", "title_words"]
FEATURES = CAT + BIN + NUM
PRETTY = {
    "log_account_depth": "contacts in same company (log)",
    "log_prior_invited": "colleagues invited before (log)",
    "log_prior_accepted": "colleagues connected before (log)",
    "log_lead_time": "days in CRM before invite (log)",
    "title_words": "words in job title",
    "company_track_rate": "company track record (shrunk rate)",
    "log_company_mature_invites": "company history size (log)",
    "scope_international": "international scope in title",
    "deputy_or_junior": "deputy / junior title",
    "multi_role": "several roles in title",
    "bulk": "bulk send",
}


def prepare(window=WINDOW_DAYS):
    d = pd.read_csv(LOCAL)
    d = d[d[f"eligible_{window}d"] == 1].copy()
    d["y"] = d[f"accepted_{window}d"]
    d["bulk"] = d["bulk"].astype(int)
    d["log_account_depth"] = np.log1p(d["account_depth"])
    d["log_prior_invited"] = np.log1p(d["prior_invited_colleagues"])
    d["log_prior_accepted"] = np.log1p(d["prior_accepted_colleagues"])
    d["log_company_mature_invites"] = np.log1p(d["company_mature_invites"])
    d["log_lead_time"] = np.log1p(d["lead_time_days"].clip(lower=0))
    d = d.sort_values("sent_at").reset_index(drop=True)
    cut = int(len(d) * (1 - TEST_SHARE))
    d["split"] = np.where(np.arange(len(d)) < cut, "train", "test")
    return d


def logit_pipe(C=1.0, cols=None):
    cols = cols or FEATURES
    cat = [c for c in CAT if c in cols]
    num = [c for c in BIN + NUM if c in cols]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat),
                             ("num", StandardScaler(), num)])
    return make_pipeline(pre, LogisticRegression(C=C, max_iter=5000))


def hgb_pipe(**kw):
    pre = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                                    encoded_missing_value=-1), CAT),
                             ("num", "passthrough", BIN + NUM)])
    model = HistGradientBoostingClassifier(categorical_features=list(range(len(CAT))),
                                           random_state=SEED, **kw)
    return make_pipeline(pre, model)


def tune(make, grid, tr):
    """Pick hyper-parameters by forward-chaining CV inside the training period only."""
    tss = TimeSeriesSplit(n_splits=4)
    best, best_ll = None, np.inf
    for params in grid:
        lls = []
        for a, b in tss.split(tr):
            m = make(**params).fit(tr.iloc[a][FEATURES], tr.iloc[a]["y"])
            p = m.predict_proba(tr.iloc[b][FEATURES])[:, 1]
            lls.append(log_loss(tr.iloc[b]["y"], p, labels=[0, 1]))
        if np.mean(lls) < best_ll:
            best, best_ll = params, float(np.mean(lls))
    return best, best_ll


def boot_metrics(y, preds, rng, n=N_BOOT):
    """Bootstrap CIs for AUC / PR-AUC of each model and paired AUC differences."""
    y = np.asarray(y)
    names = list(preds)
    res = {k: {"auc": [], "ap": []} for k in names}
    diffs = {"logit_minus_client": [], "hgb_minus_client": [], "hgb_minus_logit": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        aucs = {}
        for k in names:
            aucs[k] = roc_auc_score(y[i], preds[k][i])
            res[k]["auc"].append(aucs[k])
            res[k]["ap"].append(average_precision_score(y[i], preds[k][i]))
        diffs["logit_minus_client"].append(aucs["logit"] - aucs["client_only"])
        diffs["hgb_minus_client"].append(aucs["hgb"] - aucs["client_only"])
        diffs["hgb_minus_logit"].append(aucs["hgb"] - aucs["logit"])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {k: {"auc_ci": ci(v["auc"]), "ap_ci": ci(v["ap"])} for k, v in res.items()}
    out["auc_differences"] = {k: {"mean": float(np.mean(v)), "ci": ci(v),
                                  "p_le_0": float(np.mean(np.array(v) <= 0))} for k, v in diffs.items()}
    return out


def gain(y, score):
    order = np.argsort(-score, kind="stable")
    ys = np.asarray(y)[order]
    cum = np.cumsum(ys) / max(ys.sum(), 1)
    share = np.arange(1, len(ys) + 1) / len(ys)
    return share, cum


def gain_at(y, score, q):
    n = len(y)
    k = max(1, int(round(q * n)))
    order = np.argsort(-score, kind="stable")[:k]
    yy = np.asarray(y)
    return yy[order].sum() / max(yy.sum(), 1), yy[order].mean()


def within_client_auc(y, score, client):
    """Size-weighted average of per-client AUCs: can we rank prospects INSIDE a campaign?"""
    y, score, client = np.asarray(y), np.asarray(score), np.asarray(client)
    tot, acc = 0, 0.0
    for c in np.unique(client):
        m = client == c
        if y[m].min() == y[m].max():
            continue
        acc += m.sum() * roc_auc_score(y[m], score[m])
        tot += m.sum()
    return acc / tot


def within_client_top(y, score, client, q):
    """Invite only the top-q share of each client's prospects; return (capture, accepted per invite)."""
    y, score, client = np.asarray(y), np.asarray(score), np.asarray(client)
    sel = np.zeros(len(y), bool)
    for c in np.unique(client):
        idx = np.where(client == c)[0]
        k = max(1, int(round(q * len(idx))))
        sel[idx[np.argsort(-score[idx], kind="stable")[:k]]] = True
    return y[sel].sum() / max(y.sum(), 1), y[sel].mean()


def variance_decomposition(d):
    """Random-intercept logistic model (company) with client fixed effect.

    Latent-scale ICC = s2 / (s2 + pi^2/3): the share of the variation in the
    propensity to accept that sits at the company level.
    """
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    out = {}
    for label, fe in [("client_only", "y ~ C(client)"),
                      ("client_and_person", "y ~ C(client) + C(seniority) + C(function)")]:
        md = BinomialBayesMixedGLM.from_formula(fe, {"company": "0 + C(company)"}, d)
        r = md.fit_vb()
        sd = float(np.exp(r.vcp_mean[0]))
        s2 = sd ** 2
        out[label] = {"company_sd_logit": sd, "icc_latent": s2 / (s2 + np.pi ** 2 / 3)}
    return out


def inference_glm(d):
    """Odds ratios with company-clustered SEs, fitted on all eligible requests."""
    X = d[CAT + BIN + NUM].copy()
    ref = {"client": "client_A", "seniority": "Manager / Lead", "function": "Other",
           "country_group": "France", "weekday": "Mon", "hour_bucket": "late morning (10-11h)",
           "title_lang": "en"}
    parts = []
    for c in CAT:
        dummies = pd.get_dummies(X[c], prefix=c, prefix_sep="=", dtype=float)
        # merge rare levels (<10) into the reference to keep the GLM stable
        keep = [k for k in dummies.columns if dummies[k].sum() >= 10 and k != f"{c}={ref[c]}"]
        parts.append(dummies[keep])
    nums = X[BIN + NUM].astype(float)
    nums[NUM] = (nums[NUM] - nums[NUM].mean()) / nums[NUM].std()
    Z = sm.add_constant(pd.concat(parts + [nums], axis=1))
    groups = pd.factorize(d["company"])[0]
    fit = sm.GLM(d["y"].astype(float), Z, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    ci = fit.conf_int()
    tab = pd.DataFrame({"or": np.exp(fit.params), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]),
                        "p": fit.pvalues}).drop("const")
    return tab, ref, fit


def main():
    style()
    rng = np.random.default_rng(SEED)
    d = prepare()
    tr, te = d[d.split == "train"], d[d.split == "test"]
    out = {"n_train": len(tr), "n_test": len(te),
           "train_period": [tr.sent_at.min()[:10], tr.sent_at.max()[:10]],
           "test_period": [te.sent_at.min()[:10], te.sent_at.max()[:10]],
           "rate_train": float(tr.y.mean()), "rate_test": float(te.y.mean())}

    print("[models] tuning", flush=True)
    # --- tuning (inside training period only)
    lg_params, _ = tune(lambda C: logit_pipe(C), [{"C": c} for c in [0.01, 0.03, 0.1, 0.3, 1.0]], tr)
    hgb_grid = [{"learning_rate": lr, "max_depth": md, "max_iter": it, "min_samples_leaf": ml,
                 "l2_regularization": 1.0}
                for lr in [0.03, 0.08] for md in [2, 3] for it in [100, 250] for ml in [20, 40]]
    hgb_params, _ = tune(lambda **k: hgb_pipe(**k), hgb_grid, tr)
    out["logit_C"], out["hgb_params"] = lg_params["C"], hgb_params

    print("[models]  = {", flush=True)
    models = {
        "client_only": logit_pipe(1.0, ["client"]).set_params(),
        "logit": logit_pipe(**lg_params),
        "hgb": hgb_pipe(**hgb_params),
    }
    # client-only model needs its own column list
    models["client_only"] = make_pipeline(
        ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["client"])]),
        LogisticRegression(max_iter=1000))
    preds = {}
    for k, m in models.items():
        m.fit(tr[FEATURES], tr["y"])
        preds[k] = m.predict_proba(te[FEATURES])[:, 1]
    preds["base_rate"] = np.full(len(te), tr["y"].mean())

    metrics = {}
    for k, p in preds.items():
        metrics[k] = {"auc": float(roc_auc_score(te.y, p)) if k != "base_rate" else 0.5,
                      "ap": float(average_precision_score(te.y, p)),
                      "brier": float(brier_score_loss(te.y, p)),
                      "log_loss": float(log_loss(te.y, p))}
    b = boot_metrics(te.y.values, {k: preds[k] for k in ["client_only", "logit", "hgb"]}, rng)
    for k in ["client_only", "logit", "hgb"]:
        metrics[k].update(b[k])
    out["metrics"] = metrics
    out["auc_differences"] = b["auc_differences"]
    # Brier skill score relative to base rate
    for k in ["client_only", "logit", "hgb"]:
        metrics[k]["brier_skill"] = 1 - metrics[k]["brier"] / metrics["base_rate"]["brier"]

    print("[models] sensitivity", flush=True)
    # --- sensitivity: 14-day window
    d14 = prepare(WINDOW_ALT)
    tr14, te14 = d14[d14.split == "train"], d14[d14.split == "test"]
    sens = {}
    for k, mk in [("logit", lambda: logit_pipe(**lg_params)), ("hgb", lambda: hgb_pipe(**hgb_params))]:
        m = mk().fit(tr14[FEATURES], tr14["y"])
        sens[k] = float(roc_auc_score(te14.y, m.predict_proba(te14[FEATURES])[:, 1]))
    out["sensitivity_window_14d"] = {"n_test": len(te14), "auc": sens}

    print("[models] within-client evaluation", flush=True)
    # --- within-client evaluation (the decision that matters: whom to invite inside a campaign)
    cl = te["client"].values
    wc = {}
    for k in ["logit", "hgb", "client_only"]:
        pt = within_client_auc(te.y.values, preds[k], cl)
        bs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(te), len(te))
            bs.append(within_client_auc(te.y.values[i], preds[k][i], cl[i]))
        wc[k] = {"auc": float(pt), "auc_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    for k in ["seniority", "function"]:
        r = tr.groupby(k)["y"].mean()
        wc[f"rule_{k}"] = {"auc": float(within_client_auc(te.y.values, te[k].map(r).fillna(tr.y.mean()).values, cl))}
    tr_ = te["company_track_rate"].values
    wc["company_track_only"] = {"auc": float(within_client_auc(te.y.values, tr_, cl))}
    per = {}
    for c in np.unique(cl):
        m = cl == c
        per[c] = {k: float(roc_auc_score(te.y.values[m], preds[k][m])) for k in ["logit", "hgb"]}
        per[c]["n"] = int(m.sum())
    wc["per_client"] = per
    out["within_client"] = wc
    wpol = {}
    for k in ["logit", "hgb"]:
        wpol[k] = {}
        for q in [0.2, 0.5]:
            cap, prec = within_client_top(te.y.values, preds[k], cl, q)
            caps, precs = [], []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(te), len(te))
                c1, p1 = within_client_top(te.y.values[i], preds[k][i], cl[i], q)
                caps.append(c1)
                precs.append(p1)
            wpol[k][f"top_{int(q * 100)}"] = {
                "capture": float(cap), "capture_ci": [float(np.percentile(caps, 2.5)), float(np.percentile(caps, 97.5))],
                "accepted_per_100": float(prec * 100),
                "accepted_per_100_ci": [float(np.percentile(precs, 2.5) * 100), float(np.percentile(precs, 97.5) * 100)]}
    wpol["random_accepted_per_100"] = float(te.y.mean() * 100)
    out["within_client_policy"] = wpol

    print("[models] calibration figure", flush=True)
    # --- calibration figure + ROC-like gain figure
    best = "logit" if metrics["logit"]["log_loss"] <= metrics["hgb"]["log_loss"] else "hgb"
    out["best_model"] = best
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, c, lab in [("logit", C1, "logistic regression"), ("hgb", C2, "gradient boosting"),
                      ("client_only", C3, "client-only baseline")]:
        p = preds[k]
        bins = np.unique(np.quantile(p, np.linspace(0, 1, 9)))
        idx = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
        mp = [p[idx == i].mean() for i in range(len(bins) - 1) if (idx == i).sum() > 0]
        mo = [te.y.values[idx == i].mean() for i in range(len(bins) - 1) if (idx == i).sum() > 0]
        a1.plot(mp, mo, "-o", color=c, ms=4, lw=1.5, label=lab)
    a1.plot([0, .7], [0, .7], color=MUTED, ls="--", lw=1)
    a1.set_xlabel("predicted probability (octile bins)")
    a1.set_ylabel("observed acceptance rate")
    a1.set_title("Calibration on the held-out (most recent) period")
    a1.legend(fontsize=8)

    share = np.linspace(0, 1, 101)
    band = {k: [] for k in ["logit", "hgb"]}
    yv = te.y.values
    for _ in range(500):
        i = rng.integers(0, len(yv), len(yv))
        for k in band:
            s, c_ = gain(yv[i], preds[k][i])
            band[k].append(np.interp(share, s, c_))
    for k, c, lab in [("logit", C1, "logistic regression"), ("hgb", C2, "gradient boosting")]:
        s, c_ = gain(yv, preds[k])
        a2.plot(s, c_, color=c, lw=2, label=lab)
        lo, hi = np.percentile(band[k], [2.5, 97.5], axis=0)
        a2.fill_between(share, lo, hi, color=c, alpha=.12, lw=0)
    s, c_ = gain(yv, preds["client_only"])
    a2.plot(s, c_, color=C3, lw=1.5, label="client-only baseline")
    a2.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1, label="random targeting")
    a2.set_xlabel("share of prospects invited (ranked by predicted probability)")
    a2.set_ylabel("share of acceptances captured")
    a2.set_title("Gain curve on the held-out period (95% bootstrap band)")
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "model_calibration_gain")

    print("[models] policy numbers", flush=True)
    # --- policy numbers with bootstrap CIs
    pol = {}
    for k in ["logit", "hgb", "client_only"]:
        pol[k] = {}
        for q in [0.2, 0.3, 0.5]:
            cap, prec = gain_at(yv, preds[k], q)
            caps, precs = [], []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(yv), len(yv))
                c1, p1 = gain_at(yv[i], preds[k][i], q)
                caps.append(c1)
                precs.append(p1)
            pol[k][f"top_{int(q * 100)}"] = {
                "capture": float(cap), "capture_ci": [float(np.percentile(caps, 2.5)), float(np.percentile(caps, 97.5))],
                "accepted_per_100": float(prec * 100),
                "accepted_per_100_ci": [float(np.percentile(precs, 2.5) * 100), float(np.percentile(precs, 97.5) * 100)],
                "lift": float(prec / yv.mean())}
    pol["random_accepted_per_100"] = float(yv.mean() * 100)
    out["policy"] = pol

    print("[models] odds ratios", flush=True)
    # --- odds ratios (inference on all eligible data, company-clustered SEs)
    tab, ref, fit = inference_glm(d)
    out["glm"] = {"n": int(fit.nobs), "references": ref, "pseudo_r2_mcfadden": float(1 - fit.llf / fit.llnull),
                  "terms": {i: {k: float(v) for k, v in r.items()} for i, r in tab.iterrows()}}
    tab = tab.sort_values("or")
    fig, ax = plt.subplots(figsize=(8.5, 0.24 * len(tab) + 1.4))
    y = np.arange(len(tab))
    sig = tab["p"] < 0.05
    ax.axvline(1, color=MUTED, ls="--", lw=1)
    ax.hlines(y, tab["lo"], tab["hi"], color=np.where(sig, C1, "#b8c2cc"), lw=2)
    ax.plot(tab["or"], y, "o", color=INK, ms=4)
    labels = []
    for t in tab.index:
        if "=" in t:
            var, lev = t.split("=", 1)
            labels.append(f"{var.replace('_', ' ')}: {lev}")
        else:
            labels.append(PRETTY.get(t, t) + (" (+1 SD)" if t in NUM else ""))
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.set_xlabel("odds ratio of accepting (log scale); blue = 95% CI excludes 1")
    ax.set_title("Adjusted odds ratios, logistic GLM with company-clustered SEs\n"
                 f"(references: Manager/Lead, function Other, client A, France, Monday, 10-11h; n = {int(fit.nobs)})",
                 fontsize=9.5)
    fig.tight_layout()
    save(fig, "model_odds_ratios")

    print("[models] SHAP", flush=True)
    # --- SHAP on the boosting model (test period)
    hgb = models["hgb"]
    pre, clf = hgb[0], hgb[-1]
    Xt = pre.transform(te[FEATURES])
    expl = shap.TreeExplainer(clf)
    sv = expl.shap_values(Xt)
    sv = sv[1] if isinstance(sv, list) else sv
    names = CAT + BIN + NUM
    imp = pd.Series(np.abs(sv).mean(0), index=[PRETTY.get(n, n.replace("_", " ")) for n in names]).sort_values()
    out["shap_mean_abs"] = {k: float(v) for k, v in imp.sort_values(ascending=False).items()}
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh(imp.index, imp.values, color=C2, alpha=.85)
    ax.set_xlabel("mean |SHAP value| (log-odds), held-out period")
    ax.set_title("What drives the gradient-boosting predictions?")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    save(fig, "model_shap_importance")

    print("[models] calibration of the funnel twin", flush=True)
    # --- calibration of the funnel twin: forward-tested within-client lift curve
    # lift(s) = acceptance among the top-s share of each client's prospects / overall acceptance
    best_p = preds[best]
    grid = [round(x, 1) for x in np.arange(0.1, 1.01, 0.1)]
    lift_point, lift_boot = {}, {f"{q:.1f}": [] for q in grid}
    base_te = te.y.mean()
    for q in grid:
        lift_point[f"{q:.1f}"] = float(within_client_top(te.y.values, best_p, cl, q)[1] / base_te)
    for _ in range(300):
        i = rng.integers(0, len(te), len(te))
        bt = te.y.values[i].mean()
        for q in grid:
            lift_boot[f"{q:.1f}"].append(float(within_client_top(te.y.values[i], best_p[i], cl[i], q)[1] / bt))
    # executives vs others, all eligible requests (for the segment-mix slider)
    ex = d["seniority"].isin(["C-suite & founders", "VP"])
    seg = {"exec": {"k": int(d.loc[ex, "y"].sum()), "n": int(ex.sum())},
           "non_exec": {"k": int(d.loc[~ex, "y"].sum()), "n": int((~ex).sum())}}
    # company over-dispersion (beta-binomial, method of moments on companies with >= 10 eligible invites)
    g = d.groupby("company")["y"].agg(["sum", "size"])
    g = g[g["size"] >= 10]
    p_hat = g["sum"].sum() / g["size"].sum()
    n_bar = g["size"].mean()
    s2 = np.average((g["sum"] / g["size"] - p_hat) ** 2, weights=g["size"])
    rho = float(np.clip((s2 * n_bar / (p_hat * (1 - p_hat)) - 1) / (n_bar - 1), 0.001, 0.5))
    twin_cal = {"model": best, "lift_point": lift_point, "lift_boot": lift_boot, "segments": seg,
                "overdispersion_rho": rho, "n_companies_used": int(len(g))}
    (RES / "twin_calibration.json").write_text(json.dumps(twin_cal, indent=1))
    out["twin_calibration_summary"] = {"rho": rho, "lift_top20": lift_point["0.2"],
                                       "lift_top50": lift_point["0.5"]}

    print("[models] how much of the variation", flush=True)
    # --- how much of the variation sits at the company level?
    out["variance_decomposition"] = variance_decomposition(d)

    update_results("models", out)
    print(json.dumps({k: out["metrics"][k] for k in out["metrics"]}, indent=1))
    print("diffs", out["auc_differences"])
    print("within", json.dumps(out["within_client"], indent=1))
    print("wpol", json.dumps(out["within_client_policy"], indent=1))
    print("twin", out["twin_calibration_summary"], out["variance_decomposition"])



if __name__ == "__main__":
    main()
