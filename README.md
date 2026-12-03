# Who Accepts? Modeling and simulating a B2B LinkedIn outreach funnel

**2,559 real connection requests · 2 client campaigns · 108 companies · 2026-08-10 → 2026-12-03**

Orbit runs LinkedIn outreach for B2B scale-ups. This project asks a simple question with an honest answer:
*out of every hundred people we invite, how many end up in a conversation, and which levers actually change that number?*

| | |
|---|---|
| ![funnel](figures/eda_funnel.png) | ![survival](figures/survival_km.png) |

## Findings in one minute
1. **Acceptance is the bottleneck, and it is fast or never.** 30.0% [28.0–32.0%] of invitations are accepted within 21 days;
   a mixture-cure model estimates that **69% of prospects will never accept**, while those who do accept within a median of
   2.0 days.
2. **Who accepts?** Managers and team leads (38%) far more than C-suite and founders (21%);
   sales people (45%) more than risk and compliance (22%). Adjusted odds ratio for C-suite vs managers:
   **0.46 [0.32–0.67]** (company-clustered 95% CI).
3. **But association is not prediction.** Validated forward in time, the best model reaches **AUC 0.62**
   [0.57–0.67], no better than knowing the client (0.61),
   and only **0.53** for ranking prospects inside a campaign. I report this instead of hiding it.
4. **A digital twin of the funnel** (Monte Carlo, Bayesian parameters, company over-dispersion) forecast
   **332 acceptances vs 329 observed** on six weeks it never saw (5/6 weeks inside the 90% band).
   It shows that **volume is the main lever**: 3.9 → 7.8 expected replies/month from 100 to 200 invitations/week.
5. **Next step: an experiment**, not more modelling: 1,375 invitations per arm to detect +5 points of acceptance.

![twin](figures/twin_backtest_scenarios.png)

**Interactive twin:** open [`docs/funnel_twin.html`](docs/funnel_twin.html) in a browser and move the levers.
**Full write-up:** [`report/report.pdf`](report/report.pdf). **All numbers and their source:** [`docs/RESULTS.md`](docs/RESULTS.md).

## Method
| Step | Script | What it does |
|---|---|---|
| 1 | `src/features.py` | Rule-based job-title classifier (seniority, function, language, flags), time-respecting company track record, outcome windows; drops raw titles |
| 1b | `src/privacy.py` | k-anonymity (k = 5) on quasi-identifiers, PII scanner |
| 2 | `src/eda.py` | Acceptance by segment with Wilson intervals, censoring diagnostics, funnel |
| 3 | `src/models.py` | Forward-in-time split, logistic regression vs gradient boosting vs baselines, bootstrap CIs, within-campaign AUC, calibration, gain curves, SHAP, clustered-SE GLM, random-intercept variance decomposition |
| 4 | `src/survival.py` | Kaplan–Meier, mixture-cure Weibull, Cox model stratified by client, Schoenfeld tests |
| 5 | `src/twin.py` | Monte Carlo funnel twin, forward back-test, scenarios, sensitivity |
| 6 | `src/abtest.py` | Power analysis and design effect for the next experiment |
| 7 | `src/build_html.py`, `src/make_docs.py` | Interactive page, report, README, results table |

```bash
pip install -r requirements.txt
python run_all.py      # regenerates every number, figure and document (needs the private raw export)
pytest -q tests        # classifier, statistics helpers, no-PII checks on the published data
```

## Data, privacy and consent
- **Source:** Orbit's production database, exported by one read-only SQL query ([`docs/export_query.sql`](docs/export_query.sql)). Identifiers were hashed in the query itself;
  names, e-mails, profile URLs, cities and message texts were never exported.
- **Raw data stay private** (`data/raw/` is git-ignored). Job titles are used only locally to derive categories, then dropped.
- **Published data** (`data/clean/orbit_connections_clean.csv`): derived categories, week-level dates and outcomes only.
  k-anonymity with k = 5 on (client, country group, seniority, function, account size, title language); rare combinations are
  generalized and 11 rows suppressed. Tables in the report suppress cells below 5.
- **Leakage audit:** the CRM `score` and `lost` status are updated after acceptance and were excluded.
- **Consent:** both client companies gave written consent to publish the derived dataset and the aggregated results.
  Client names are replaced by `client_A` / `client_C`.

## How this was built
I defined the question, the assumptions and the modelling choices, and checked every result; much of the code was written
with an AI coding assistant (Claude Code).

## Limitations
Two campaigns over four months; day-precision dates; coarse title features; no message-content analysis (by design);
associations are not causal effects. See the report, section 8.
