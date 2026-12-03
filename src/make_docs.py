"""Step 8 - write the report (LaTeX), README, RESULTS.md and the French defense kit.

Every number below is read from results/results.json, which the analysis
scripts write. Nothing is typed by hand: re-running the pipeline updates the
documents.
"""

from statsmodels.stats.multitest import multipletests

from config import ROOT, WINDOW_DAYS
from fmt import R, ci, num, pct, pp

r = R()
D, E, M, S, A, T = r["data"], r["eda"], r["models"], r["survival"], r["abtest"], r["twin"]
G = E["groups"]


def grp(var, lev):
    return G[var]["rows"][lev]


# ---------------------------------------------------------------- key numbers
K = {}
K["n"] = num(D["n_rows"])
K["companies"] = num(D["n_companies"])
K["acc"] = num(D["n_accepted"])
K["msg"] = num(D["n_messaged"])
K["rep"] = num(D["n_replied"])
K["d0"], K["d1"] = D["date_min"], D["date_max"]
K["rate"] = pct(E["rate"], 1)
K["rate_ci"] = ci(E["rate_lo"], E["rate_hi"], 1)
K["n_elig"] = num(E["n_eligible"])
mgr, cs = grp("seniority", "Manager / Lead"), grp("seniority", "C-suite & founders")
sal, rsk = grp("function", "Sales & partnerships"), grp("function", "Risk, compliance & legal")
cA, cC = grp("client", "client_A"), grp("client", "client_C")
F = E["funnel"]
rm = F["reply_per_mature_message"]
K["reply_rate"] = pct(rm["rate"], 1)
K["reply_ci"] = ci(rm["lo"], rm["hi"], 1)
K["reply_k"], K["reply_n"] = rm["k"], rm["n"]
SO, CM = S["overall"], S["cure_model"]
glm = M["glm"]["terms"]
terms = M["glm"]["terms"].raw()
names = list(terms)
holm = multipletests([terms[t]["p"] for t in names], method="holm")[1]
holm_sig = [t for t, p in zip(names, holm) if p < 0.05]
orC, orCS, orDH = glm["client=client_C"], glm["seniority=C-suite & founders"], glm["seniority=Director / Head"]
met = M["metrics"]
wc = M["within_client"]
wp = M["within_client_policy"]["hgb"]["top_20"]
rnd100 = M["within_client_policy"]["random_accepted_per_100"]
vd = M["variance_decomposition"]
cox = S["cox"]["terms"]
cox_cs = cox["seniority_group_C-suite / VP"]
ph_cs = S["cox"]["ph_test"]["seniority_group_C-suite / VP"]
bt = T["backtest"]
inside = round(bt["coverage_90"] * bt["n_weeks"])
sens = T["sensitivity"]
lev = sens["levers"].raw()
b0 = sens["baseline_replies_per_month"]
inv_lo, inv_hi = lev["Weekly invitations 100 → 200"]["low"], lev["Weekly invitations 100 → 200"]["high"]
inv150_200 = inv_hi / b0 - 1
top20 = lev["Targeting: invite top 20% of ranked list"]["high"]
msg_key = [k for k in lev if k.startswith("Message every")][0]
msg100 = lev[msg_key]["high"]
ab5 = A["designs"]["+5pts"]
shap_top = list(M["shap_mean_abs"].keys())[:4]
cal = T["calibration"]
mature_msg_rate = cal["message"]["k"] / cal["message"]["n"]


def fmt_or(t):
    return f"{t['or']:.2f} [{t['lo']:.2f}–{t['hi']:.2f}]"


# ================================================================== REPORT
def tx(s):
    return (s.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace("–", "--")
            .replace("→", r"$\rightarrow$"))


REPORT = r"""\documentclass[10.5pt,a4paper]{article}
\usepackage[margin=2.1cm]{geometry}
\usepackage{lmodern}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{microtype,graphicx,booktabs,caption,subcaption,xcolor,enumitem,amsmath}
\usepackage[section]{placeins}
\usepackage[colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
\graphicspath{{../figures/}}
\captionsetup{font=small,labelfont=bf}
\setlist{itemsep=1pt,topsep=3pt}
\definecolor{ink}{HTML}{1F2933}
\title{\textbf{Who Accepts?}\\[2pt]\large Modeling and Simulating a B2B LinkedIn Outreach Funnel}
\author{Maxime Jacovlev\\\small Founder, Orbit (B2B growth agency, Paris)}
\date{\small December 2026}
\begin{document}
\maketitle

\begin{abstract}
\noindent Orbit runs LinkedIn outreach for B2B scale-ups. I study the __N__ connection requests it sent for two client
campaigns between __D0__ and __D1__ (__COMP__ target companies): __ACC__ were accepted, __MSG__ were followed by a message,
and only __REP__ led to a reply. Replies are far too rare to model, so I model the step that feeds the whole funnel:
\emph{acceptance}. After a leakage audit and pseudonymization, __RATE__ __RATECI__ of the requests followed for at least
__W__ days were accepted within __W__ days; a mixture-cure survival model estimates that __NEVER__ of prospects will never
accept, while those who do accept within a median of __MEDDELAY__ days. Seniority, function and the client campaign are
strongly associated with acceptance (e.g.\ adjusted odds ratio __ORCS__ for C-suite versus managers), but forward-in-time
validation shows that these associations \emph{do not yet translate into a useful targeting model}: the best model reaches a
held-out AUC of __AUCH__ __AUCHCI__, statistically indistinguishable from a client-only baseline (__AUCC__), and only __WAUC__
when ranking prospects within a campaign. I therefore built a calibrated Monte Carlo \emph{digital twin} of the funnel. Back-tested
on six weeks it never saw, it forecast __BTMED__ acceptances against __BTTRUE__ observed (90\% interval __BTLO__--__BTHI__).
The twin shows that sending volume, not targeting, is the main lever, and I size the randomized experiment needed to settle the
targeting question causally.
\end{abstract}

\section{Problem and context}
Orbit designs and runs outbound campaigns for its clients: it builds a list of target accounts and contacts, sends LinkedIn
connection requests, drafts messages with a language model, and has the client approve every message. The business question is
simple: \emph{out of every hundred people we contact, how many end up in a conversation, and which levers change that number?}
Three properties of the data shape the analysis:
\begin{enumerate}
\item \textbf{Rare final outcomes.} Only __REP__ replies were observed, so any model of replies would be fitted to noise.
I model acceptance (__ACC__ events) and treat replies descriptively, with exact intervals.
\item \textbf{Right-censoring.} Requests sent in late November had little time to be accepted. Naively, the last week shows an
acceptance rate near 5\%, which is an artefact (Fig.~\ref{fig:lag}). I handle it in two ways: a fixed acceptance window for
classification, and survival analysis that uses every request.
\item \textbf{Clustering.} Prospects come in groups from the same companies and campaigns, so observations are not independent.
Standard errors are clustered by company, and the twin simulates company-level variability explicitly.
\end{enumerate}

\begin{figure}[!htbp]\centering
\includegraphics[width=.78\linewidth]{eda_funnel.pdf}
\caption{The funnel over the study period. Most of the drop happens at the first step: about 7 in 10 people never accept.}
\label{fig:funnel}\end{figure}

\section{Data, privacy and leakage audit}
\textbf{Source.} The data come from Orbit's production database (Supabase). A single read-only SQL query built one row per
connection request, with pseudonymized identifiers (MD5 hashes of internal keys), the request timestamp, outcome dates, the
contact's job title and country, and the size of the contact's company in the CRM. Names, e-mails, profile URLs, cities and
message texts were never exported.

\textbf{Features from job titles.} Job titles are free text and can contain company names, so they never leave the local
machine. A deterministic rule-based classifier (documented and unit-tested) maps each title to a \emph{seniority}
(6 levels), a \emph{function} (10 levels), its language and a few flags (international scope, deputy/junior, multiple roles).
Only __UNCL__ of titles could not be assigned a seniority. The raw title is then dropped.

\textbf{Publishable dataset.} The released file keeps only derived categories and dates at week level. It satisfies
$k$-anonymity with $k=5$ on the categorical quasi-identifiers (client, country group, seniority, function, account size, title
language): rare combinations were generalized step by step, and __SUPP__ rows were suppressed. An automated test scans the
file for e-mail addresses, URLs, phone numbers and any raw job title.

\textbf{Leakage audit.} Two CRM fields looked predictive but are \emph{consequences} of the outcome. The contact
\texttt{score} is positive for __LEAK1__ of accepted contacts and accepted in __LEAK2__ of cases when positive: it is updated
\emph{after} acceptance. Likewise, the status \texttt{lost} is assigned during the follow-up. Both were excluded. Four columns
were constant (industry, tags, import flag, number of requests per contact) and were dropped. Acceptance dates have day
precision (__SAMEDAY__ of acceptances are dated on the day of the request); __NEG__ dates one day before the request
(time-zone rounding) were set to a delay of zero.

\textbf{Outcome definition.} For classification, the target is \emph{accepted within __W__ days}, evaluated only on the
__NELIG__ requests followed for at least __W__ days. The window covers __WINCOV__ of all observed acceptances; a 14-day
window is used as a sensitivity check.

\section{What is associated with acceptance?}
\begin{figure}[!htbp]\centering
\includegraphics[width=.9\linewidth]{eda_acceptance_by_segment.pdf}
\caption{Acceptance within __W__ days by segment, with 95\% Wilson intervals. Groups with fewer than 5 requests are not shown.
The $p$-values come from $\chi^2$ tests of independence and are not corrected for multiplicity.}
\label{fig:segments}\end{figure}

Figure~\ref{fig:segments} shows the raw rates. Three variables stand out: the \textbf{client campaign}
(__CA__ for client A versus __CC__ for client C), \textbf{seniority} (managers and team leads accept most, __MGR__,
C-suite and founders least, __CS__), and \textbf{function} (sales and partnerships __SAL__, risk, compliance and legal __RSK__).
Day, time of sending and country show weaker differences, consistent with noise. Because these variables are correlated
(client C's lists contain different roles), I fit a logistic regression with all of them at once and company-clustered
standard errors (Fig.~\ref{fig:or}). Adjusting for everything else, C-suite contacts have __ORCS__ times the odds of
accepting of a manager, directors __ORDH__, and client C's campaign __ORC__ times client A's. After a Holm correction for the
__NTERMS__ coefficients tested, __NHOLM__ remain significant: __HOLMLIST__. The model explains little variance overall
(McFadden pseudo-$R^2$ = __R2__), which already hints at the limits of prediction.

A random-intercept logistic model estimates how much of the propensity to accept sits at the \emph{company} level: an
intra-class correlation of __ICC1__ on the latent scale with only the client as fixed effect, and __ICC2__ once seniority and
function are included. In other words, companies differ, but most of the variation is individual and unobserved.

\begin{figure}[!htbp]\centering
\includegraphics[width=.6\linewidth]{model_odds_ratios.pdf}
\caption{Adjusted odds ratios (logistic GLM, company-clustered 95\% intervals, $n$ = __NELIG__). Continuous features are
standardized (odds ratio per standard deviation).}
\label{fig:or}\end{figure}

\section{How fast do people accept?}
Survival analysis uses all __N__ requests: each is followed from sending until acceptance or until the export date
(right-censored). Acceptance is fast or never (Fig.~\ref{fig:km}): __A1__ of requests are accepted within a day, __A7__ within
a week, __A21__ within three weeks, and the curve then flattens. A mixture-cure model with a Weibull delay captures this shape:
it estimates that __NEVER__ __NEVERCI__ of prospects will never accept, and that those who will accept do so with a median
delay of __MEDDELAY__ days (Weibull shape $\rho$ = __WRHO__ $<1$: the hazard decreases with time).

A Cox model stratified by client (so that each campaign has its own baseline) confirms the seniority gradient: the
acceptance hazard of C-suite and VP contacts is __HRCS__ times that of managers. The Schoenfeld-residual test, however,
rejects proportional hazards for that term ($p$ = __PHCS__): executives are not only less likely to accept, they also accept
later, so a single hazard ratio summarizes a time-varying effect. The model's concordance is __CONC__.

\begin{figure}[!htbp]\centering
\includegraphics[width=.8\linewidth]{survival_km.pdf}
\caption{Cumulative acceptance ($1-$Kaplan--Meier) with 95\% bands. Top left: the mixture-cure fit and its plateau.}
\label{fig:km}\end{figure}

\begin{figure}[!htbp]\centering
\includegraphics[width=.92\linewidth]{eda_lag_and_trend.pdf}
\caption{Left: delay distribution among accepted requests. Right: weekly volume and acceptance. The apparent collapse in the
last weeks is censoring, not a real change: it disappears with the __W__-day window.}
\label{fig:lag}\end{figure}

\section{Can we predict who will accept?}
\textbf{Protocol.} The __NELIG__ eligible requests are ordered by sending time. The first 70\% (__TR0__ to __TR1__,
$n$ = __NTR__) form the training set and the most recent 30\% (__TE0__ to __TE1__, $n$ = __NTE__) the test set, so the
evaluation mimics deployment: the model never sees the future. Hyper-parameters are chosen by forward-chaining
cross-validation \emph{inside} the training period. Besides the title features, the models see the client, the country,
the day and hour of sending, the size of the account in the CRM, the time the contact spent in the CRM before the request,
and a \emph{company track record}: the acceptance rate of colleagues invited at least __W__ days earlier, shrunk towards
30\% (empirical Bayes), which uses only information available at sending time.

\begin{table}[!htbp]\centering\small
\begin{tabular}{lcccc}\toprule
Model (held-out period, $n$ = __NTE__) & ROC AUC [95\% CI] & PR AUC & Brier skill & AUC within campaign [95\% CI]\\\midrule
Base rate & 0.500 & __APB__ & 0 & 0.500\\
Client only (logistic) & __AUCC__ __AUCCCI__ & __APC__ & __BSC__ & 0.500\\
Logistic regression (L2) & __AUCL__ __AUCLCI__ & __APL__ & __BSL__ & __WAUCL__ __WAUCLCI__\\
Gradient boosting & __AUCH__ __AUCHCI__ & __APH__ & __BSH__ & __WAUC__ __WAUCCI__\\\bottomrule
\end{tabular}
\caption{Forward-in-time performance. Intervals: __NBOOT__ bootstrap resamples of the test set. ``Within campaign'' is the
size-weighted mean of the per-client AUCs: it measures whether the model can rank prospects \emph{inside} a campaign, the
decision that actually matters.}
\label{tab:perf}\end{table}

\textbf{Results} (Table~\ref{tab:perf}, Fig.~\ref{fig:cal}). Both models beat the base rate, but almost all of their
signal is the client: the paired bootstrap difference between gradient boosting and the client-only baseline is
__DIFF__ AUC points (95\% CI __DIFFCI__). Within a campaign, the ranking power is close to chance (__WAUC__). Inviting
only the top 20\% of each campaign's list by predicted probability would have yielded __W20__ acceptances per 100
invitations __W20CI__, against __RND__ for random selection: a plausible gain, but its interval includes no gain at all.
The conclusions hold with a 14-day window (AUC __SENS14__). SHAP values (Fig.~\ref{fig:shap}) agree with the regression:
__SHAPTOP__ carry most of the model's signal.

\textbf{Why the gap between association and prediction?} The segment effects are real but modest compared with
individual variability (an odds ratio of 0.5 moves a 30\% probability to about 18\%), and the mix of companies and roles
changes from one month to the next as lists are worked through. A model can learn \emph{that} executives accept less
without being able to tell \emph{which} executive will accept. This is the honest finding of the project, and the
reason for the next two sections.

\begin{figure}[!htbp]\centering
\includegraphics[width=.92\linewidth]{model_calibration_gain.pdf}
\caption{Left: calibration on the held-out period. Right: gain curve (share of acceptances captured when inviting the
top-ranked share of prospects), with 95\% bootstrap bands.}
\label{fig:cal}\end{figure}

\begin{figure}[!htbp]\centering
\includegraphics[width=.62\linewidth]{model_shap_importance.pdf}
\caption{Mean absolute SHAP values of the gradient-boosting model on the held-out period.}
\label{fig:shap}\end{figure}

\section{A digital twin of the funnel}
Because the important question is not ``who will accept?'' but ``what will next month look like, and which lever should we
pull?'', I built a Monte Carlo simulator of the whole funnel:
\[
\text{invitations}\xrightarrow{\;p\cdot\text{lift}(s)\;}\text{connections}\xrightarrow{\;m\;}\text{conversations}
\xrightarrow{\;q\;}\text{replies}.
\]
Each simulated month first draws the \emph{parameters} from their uncertainty, then the \emph{outcomes}:
\begin{itemize}
\item acceptance $p$: a mix of executive and non-executive acceptance rates, each drawn from its Beta posterior
(uniform prior);
\item targeting lift$(s)$ for inviting only the top share $s$ of each list: drawn from the bootstrap replicates of the
forward-tested within-campaign lift (so the twin inherits the model's real, weak, performance);
\item company over-dispersion: invitations are sent in batches of 10 per company and each batch has its own rate drawn
from a Beta distribution with intra-class correlation $\rho$ = __RHO__ (beta-binomial, method of moments);
\item messaging $m$ = __MSGRATE__ of connections (Beta posterior; recent connections excluded) and reply rate per message
$q$, Beta posterior on __RK__ replies out of __RN__ messages followed for at least __W__ days (__REPRATE__, exact 95\% CI
__REPCI__);
\item acceptance delays: the empirical delay distribution.
\end{itemize}

\textbf{Back-test.} The twin was calibrated only on requests sent before 19 October and asked to forecast weekly
acceptances for the six following weeks, given the actual sending volumes but not the outcomes (Fig.~\ref{fig:twin}, left).
__INSIDE__ of 6 weeks fall inside its 90\% band, and the six-week total was __BTTRUE__ against a forecast of __BTMED__
(90\% interval __BTLO__--__BTHI__).

\textbf{What moves the needle?} At the status quo (150 invitations per week, observed mix and messaging), the twin expects
__B0__ replies per month, with a wide 90\% range because replies are rare. Going from 100 to 200 invitations a week moves
the expectation from __INVLO__ to __INVHI__; messaging every connection (instead of __MSGRATE__) to __MSG100__; inviting only the top
20\% of each list to __TOP20__, but that requires a candidate pool five times larger and its benefit is the least certain.
The practical conclusion is to protect volume and conversation quality first, and to treat targeting as a hypothesis to be
tested.

\begin{figure}[!htbp]\centering
\includegraphics[width=\linewidth]{twin_backtest_scenarios.pdf}
\caption{Left: forward back-test of the twin. Middle: replies per month under volume and targeting scenarios (mean and
5--95\% range). Right: one-at-a-time sensitivity around the status quo. An interactive version is in
\texttt{docs/funnel\_twin.html}.}
\label{fig:twin}\end{figure}

\section{The next experiment}
Observational data suggest; only a randomized experiment can establish that targeting causes higher acceptance. I propose
to randomize, within each campaign and company, whether a prospect is chosen by the model (top half) or at random, with
acceptance within __W__ days as the primary metric. With a baseline of __P0__, detecting +5 points with 80\% power at
$\alpha$ = 0.05 needs __AB5__ invitations per arm, about __AB5W__ weeks at the current volume (Fig.~\ref{fig:power}).
Randomizing whole companies instead would multiply this by a design effect of __DEFF__ (company ICC __ICCA__).
Replies cannot be the primary metric: detecting even a doubling of the __REPRATE__ reply rate would require __ABR__
messages per arm.

\begin{figure}[!htbp]\centering
\includegraphics[width=.62\linewidth]{abtest_power.pdf}
\caption{Statistical power as a function of the number of invitations per arm.}
\label{fig:power}\end{figure}

\section{Limitations and next steps}
\begin{itemize}
\item \textbf{Two campaigns, four months.} The client effect is estimated from two clients only; it cannot be generalized
to a new client. The twin should be re-calibrated for each new campaign.
\item \textbf{Day-precision dates} prevent any analysis of the hour of acceptance.
\item \textbf{Title-based features are coarse.} A rule-based classifier was chosen over a language model for transparency
and privacy; richer profile signals (activity, mutual connections) were not available.
\item \textbf{Message content was not analysed}: message texts were deliberately not exported. With the clients' consent, a
privacy-preserving analysis of message features is the natural next step.
\item \textbf{Associations are not causes.} Only the experiment above can turn them into decisions.
\end{itemize}

\paragraph{Reproducibility.} \texttt{python run\_all.py} regenerates every number, figure and document from the raw export;
\texttt{pytest} checks the title classifier, the statistical helpers and the absence of personal data in the published file.

\small
\begin{thebibliography}{9}\setlength{\itemsep}{0pt}
\bibitem{wilson} E.~B.~Wilson. Probable inference, the law of succession, and statistical inference. \emph{JASA}, 1927.
\bibitem{cp} C.~J.~Clopper, E.~S.~Pearson. The use of confidence or fiducial limits illustrated in the case of the binomial. \emph{Biometrika}, 1934.
\bibitem{km} E.~L.~Kaplan, P.~Meier. Nonparametric estimation from incomplete observations. \emph{JASA}, 1958.
\bibitem{cox} D.~R.~Cox. Regression models and life-tables. \emph{JRSS B}, 1972.
\bibitem{gt} P.~M.~Grambsch, T.~M.~Therneau. Proportional hazards tests and diagnostics based on weighted residuals. \emph{Biometrika}, 1994.
\bibitem{cure} V.~T.~Farewell. The use of mixture models for the analysis of survival data with long-term survivors. \emph{Biometrics}, 1982.
\bibitem{shap} S.~M.~Lundberg, S.-I.~Lee. A unified approach to interpreting model predictions. \emph{NeurIPS}, 2017.
\bibitem{kanon} L.~Sweeney. k-anonymity: a model for protecting privacy. \emph{Int.\ J.\ Uncertainty, Fuzziness and Knowledge-Based Systems}, 2002.
\bibitem{kohavi} R.~Kohavi, D.~Tang, Y.~Xu. \emph{Trustworthy Online Controlled Experiments}. Cambridge University Press, 2020.
\end{thebibliography}
\end{document}
"""

subs = {
    "__N__": K["n"], "__D0__": K["d0"], "__D1__": K["d1"], "__COMP__": K["companies"], "__ACC__": K["acc"],
    "__MSG__": K["msg"], "__REP__": K["rep"], "__RATE__": tx(K["rate"]), "__RATECI__": tx(K["rate_ci"]),
    "__W__": str(WINDOW_DAYS), "__NEVER__": tx(pct(CM["never_accept"])),
    "__NEVERCI__": tx(ci(*CM["never_accept_ci"])), "__MEDDELAY__": f"{CM['median_delay_if_accepts_days']:.1f}",
    "__WRHO__": f"{CM['weibull_rho']:.2f}",
    "__ORCS__": tx(fmt_or(orCS)), "__ORDH__": tx(fmt_or(orDH)), "__ORC__": tx(fmt_or(orC)),
    "__AUCH__": f"{met['hgb']['auc']:.2f}", "__AUCHCI__": tx(f"[{met['hgb']['auc_ci'][0]:.2f}–{met['hgb']['auc_ci'][1]:.2f}]"),
    "__AUCL__": f"{met['logit']['auc']:.2f}", "__AUCLCI__": tx(f"[{met['logit']['auc_ci'][0]:.2f}–{met['logit']['auc_ci'][1]:.2f}]"),
    "__AUCC__": f"{met['client_only']['auc']:.2f}",
    "__AUCCCI__": tx(f"[{met['client_only']['auc_ci'][0]:.2f}–{met['client_only']['auc_ci'][1]:.2f}]"),
    "__APB__": f"{met['base_rate']['ap']:.2f}", "__APC__": f"{met['client_only']['ap']:.2f}",
    "__APL__": f"{met['logit']['ap']:.2f}", "__APH__": f"{met['hgb']['ap']:.2f}",
    "__BSC__": f"{met['client_only']['brier_skill']:.3f}", "__BSL__": f"{met['logit']['brier_skill']:.3f}",
    "__BSH__": f"{met['hgb']['brier_skill']:.3f}",
    "__WAUC__": f"{wc['hgb']['auc']:.2f}", "__WAUCCI__": tx(f"[{wc['hgb']['auc_ci'][0]:.2f}–{wc['hgb']['auc_ci'][1]:.2f}]"),
    "__WAUCL__": f"{wc['logit']['auc']:.2f}", "__WAUCLCI__": tx(f"[{wc['logit']['auc_ci'][0]:.2f}–{wc['logit']['auc_ci'][1]:.2f}]"),
    "__BTMED__": f"{bt['total_median']:.0f}", "__BTTRUE__": str(bt["total_truth"]),
    "__BTLO__": f"{bt['total_lo']:.0f}", "__BTHI__": f"{bt['total_hi']:.0f}", "__INSIDE__": str(inside),
    "__UNCL__": tx(pct(D["title_unclassified_share"], 1)), "__SUPP__": str(D["k_anonymity"]["rows_suppressed"]),
    "__LEAK1__": tx(pct(D["leak_score_positive_if_accepted"], 1)), "__LEAK2__": tx(pct(D["leak_score_accepted_if_positive"])),
    "__SAMEDAY__": tx(pct(D["share_same_day_accept"])), "__NEG__": str(D["n_negative_lag_clipped"]),
    "__NELIG__": K["n_elig"], "__WINCOV__": tx(pct(D["share_accept_within_window"])),
    "__CA__": tx(pct(cA["rate"])), "__CC__": tx(pct(cC["rate"])), "__MGR__": tx(pct(mgr["rate"])),
    "__CS__": tx(pct(cs["rate"])), "__SAL__": tx(pct(sal["rate"])), "__RSK__": tx(pct(rsk["rate"])),
    "__NTERMS__": str(len(names)), "__NHOLM__": str(len(holm_sig)),
    "__HOLMLIST__": tx(", ".join(t.replace("=", ": ").replace("client_C", "client C") for t in holm_sig)),
    "__R2__": f"{M['glm']['pseudo_r2_mcfadden']:.3f}",
    "__ICC1__": tx(pct(vd["client_only"]["icc_latent"], 1)), "__ICC2__": tx(pct(vd["client_and_person"]["icc_latent"], 1)),
    "__A1__": tx(pct(SO["acc_1d"])), "__A7__": tx(pct(SO["acc_7d"])), "__A21__": tx(pct(SO["acc_21d"])),
    "__HRCS__": tx(f"{cox_cs['hr']:.2f} [{cox_cs['lo']:.2f}–{cox_cs['hi']:.2f}]"), "__PHCS__": f"{ph_cs:.3f}",
    "__CONC__": f"{S['cox']['concordance']:.2f}",
    "__TR0__": M["train_period"][0], "__TR1__": M["train_period"][1], "__TE0__": M["test_period"][0],
    "__TE1__": M["test_period"][1], "__NTR__": num(M["n_train"]), "__NTE__": num(M["n_test"]),
    "__NBOOT__": "2,000",
    "__DIFF__": f"{100 * M['auc_differences']['hgb_minus_client']['mean']:+.1f}",
    "__DIFFCI__": tx(f"[{100 * M['auc_differences']['hgb_minus_client']['ci'][0]:+.1f}, {100 * M['auc_differences']['hgb_minus_client']['ci'][1]:+.1f}]"),
    "__W20__": f"{wp['accepted_per_100']:.0f}", "__W20CI__": tx(f"[{wp['accepted_per_100_ci'][0]:.0f}–{wp['accepted_per_100_ci'][1]:.0f}]"),
    "__RND__": f"{rnd100:.0f}",
    "__SENS14__": f"{M['sensitivity_window_14d']['auc']['logit']:.2f}--{M['sensitivity_window_14d']['auc']['hgb']:.2f}",
    "__SHAPTOP__": tx(", ".join(shap_top[:3]) + " and " + shap_top[3]),
    "__RHO__": f"{cal['rho']:.3f}", "__MSGRATE__": tx(pct(mature_msg_rate)),
    "__RK__": str(K["reply_k"]), "__RN__": str(K["reply_n"]), "__REPRATE__": tx(K["reply_rate"]),
    "__REPCI__": tx(K["reply_ci"]),
    "__B0__": f"{b0:.1f}", "__INVLO__": f"{inv_lo:.1f}", "__INVHI__": f"{inv_hi:.1f}", "__MSG100__": f"{msg100:.1f}",
    "__TOP20__": f"{top20:.1f}",
    "__P0__": tx(pct(A["baseline_acceptance"])), "__AB5__": num(ab5["n_per_arm_individual"]),
    "__AB5W__": f"{ab5['weeks_individual']:.0f}", "__DEFF__": f"{ab5['design_effect_company_randomized']:.2f}",
    "__ICCA__": f"{A['icc_company']:.3f}", "__ABR__": num(A["reply_test"]["n_messages_per_arm_to_detect_doubling"]),
}


def fill(template, mapping):
    for k in sorted(mapping, key=len, reverse=True):
        template = template.replace(k, str(mapping[k]))
    assert "__" not in template.replace(r"\_\_", ""), [l for l in template.splitlines() if "__" in l][:3]
    return template


# ================================================================== RESULTS.md
def results_md():
    rows = [
        ("Connection requests analysed", K["n"], "features.py → data.n_rows"),
        ("Target companies", K["companies"], "features.py → data.n_companies"),
        ("Accepted / messaged / replied", f"{K['acc']} / {K['msg']} / {K['rep']}", "features.py → data"),
        (f"Acceptance within {WINDOW_DAYS} days", f"{K['rate']} {K['rate_ci']} (n = {K['n_elig']})", "eda.py → eda.rate"),
        ("Acceptance, managers vs C-suite", f"{pct(mgr['rate'])} vs {pct(cs['rate'])}", "eda.py → eda.groups.seniority"),
        ("Acceptance, sales vs risk/compliance", f"{pct(sal['rate'])} vs {pct(rsk['rate'])}", "eda.py → eda.groups.function"),
        ("Adjusted odds ratio, C-suite vs managers", fmt_or(orCS), "models.py → models.glm"),
        ("Accepted within 1 / 7 / 21 days (Kaplan-Meier)", f"{pct(SO['acc_1d'])} / {pct(SO['acc_7d'])} / {pct(SO['acc_21d'])}", "survival.py → survival.overall"),
        ("Never accept (mixture-cure model)", f"{pct(CM['never_accept'])} {ci(*CM['never_accept_ci'])}", "survival.py → survival.cure_model"),
        ("Median delay among acceptors", f"{CM['median_delay_if_accepts_days']:.1f} days", "survival.py → survival.cure_model"),
        ("Held-out AUC, gradient boosting", f"{met['hgb']['auc']:.2f} [{met['hgb']['auc_ci'][0]:.2f}–{met['hgb']['auc_ci'][1]:.2f}]", "models.py → models.metrics.hgb"),
        ("Held-out AUC, client-only baseline", f"{met['client_only']['auc']:.2f}", "models.py → models.metrics.client_only"),
        ("Within-campaign AUC, gradient boosting", f"{wc['hgb']['auc']:.2f} [{wc['hgb']['auc_ci'][0]:.2f}–{wc['hgb']['auc_ci'][1]:.2f}]", "models.py → models.within_client"),
        ("Top-20% targeting: accepted per 100 invites", f"{wp['accepted_per_100']:.0f} [{wp['accepted_per_100_ci'][0]:.0f}–{wp['accepted_per_100_ci'][1]:.0f}] vs {rnd100:.0f} random", "models.py → models.within_client_policy"),
        ("Company-level ICC (latent scale)", f"{pct(vd['client_only']['icc_latent'], 1)} → {pct(vd['client_and_person']['icc_latent'], 1)} with person features", "models.py → models.variance_decomposition"),
        ("Reply rate per message (≥21 days old)", f"{K['reply_rate']} {K['reply_ci']} ({K['reply_k']}/{K['reply_n']})", "eda.py → eda.funnel"),
        ("Twin back-test: weeks inside 90% band", f"{inside} of {bt['n_weeks']}", "twin.py → twin.backtest"),
        ("Twin back-test: 6-week acceptances", f"forecast {bt['total_median']:.0f} [{bt['total_lo']:.0f}–{bt['total_hi']:.0f}] vs {bt['total_truth']} observed", "twin.py → twin.backtest"),
        ("Twin: replies/month at 150 invites/week", f"{b0:.1f}", "twin.py → twin.sensitivity"),
        ("Twin: replies/month, 100 → 200 invites/week", f"{inv_lo:.1f} → {inv_hi:.1f}", "twin.py → twin.sensitivity"),
        ("A/B test: invites per arm to detect +5 pts", f"{num(ab5['n_per_arm_individual'])} (~{ab5['weeks_individual']:.0f} weeks)", "abtest.py → abtest.designs"),
    ]
    out = ["# Key results", "",
           "Every value is produced by a script and stored in `results/results.json` "
           "(regenerate with `python run_all.py`). This file is itself generated by `src/make_docs.py`.", "",
           "| Result | Value | Source (script → key) |", "|---|---|---|"]
    out += [f"| {a} | {b} | `{c}` |" for a, b, c in rows]
    out += ["", "## Suggested CV / SOP wording (every figure above is defensible)", "",
            f"- *Analyzed {K['n']} LinkedIn invitations from two Orbit campaigns ({K['companies']} companies): "
            f"pseudonymized the data, audited leakage, and modeled acceptance with logistic regression, gradient boosting "
            f"and survival analysis under forward-in-time validation.*",
            f"- *Showed that segment effects are real (C-suite odds ratio {orCS['or']:.2f}) but do not yet support "
            f"individual targeting (held-out AUC {met['hgb']['auc']:.2f} vs {met['client_only']['auc']:.2f} for a "
            f"client-only baseline), and designed the randomized test to settle it.*",
            f"- *Built a Monte Carlo digital twin of the funnel, back-tested on six unseen weeks "
            f"({bt['total_median']:.0f} forecast vs {bt['total_truth']} actual acceptances; {inside} of {bt['n_weeks']} "
            f"weeks inside the 90% band); it shows volume, not targeting, is the main lever "
            f"(+{100 * inv150_200:.0f}% expected replies at 200 vs 150 invitations/week).*", ""]
    return "\n".join(out)


# ================================================================== README
def readme():
    return f"""# Who Accepts? Modeling and simulating a B2B LinkedIn outreach funnel

**{K['n']} real connection requests · 2 client campaigns · {K['companies']} companies · {K['d0']} → {K['d1']}**

Orbit runs LinkedIn outreach for B2B scale-ups. This project asks a simple question with an honest answer:
*out of every hundred people we invite, how many end up in a conversation, and which levers actually change that number?*

| | |
|---|---|
| ![funnel](figures/eda_funnel.png) | ![survival](figures/survival_km.png) |

## Findings in one minute
1. **Acceptance is the bottleneck, and it is fast or never.** {K['rate']} {K['rate_ci']} of invitations are accepted within {WINDOW_DAYS} days;
   a mixture-cure model estimates that **{pct(CM['never_accept'])} of prospects will never accept**, while those who do accept within a median of
   {CM['median_delay_if_accepts_days']:.1f} days.
2. **Who accepts?** Managers and team leads ({pct(mgr['rate'])}) far more than C-suite and founders ({pct(cs['rate'])});
   sales people ({pct(sal['rate'])}) more than risk and compliance ({pct(rsk['rate'])}). Adjusted odds ratio for C-suite vs managers:
   **{fmt_or(orCS)}** (company-clustered 95% CI).
3. **But association is not prediction.** Validated forward in time, the best model reaches **AUC {met['hgb']['auc']:.2f}**
   [{met['hgb']['auc_ci'][0]:.2f}–{met['hgb']['auc_ci'][1]:.2f}], no better than knowing the client ({met['client_only']['auc']:.2f}),
   and only **{wc['hgb']['auc']:.2f}** for ranking prospects inside a campaign. I report this instead of hiding it.
4. **A digital twin of the funnel** (Monte Carlo, Bayesian parameters, company over-dispersion) forecast
   **{bt['total_median']:.0f} acceptances vs {bt['total_truth']} observed** on six weeks it never saw ({inside}/{bt['n_weeks']} weeks inside the 90% band).
   It shows that **volume is the main lever**: {inv_lo:.1f} → {inv_hi:.1f} expected replies/month from 100 to 200 invitations/week.
5. **Next step: an experiment**, not more modelling: {num(ab5['n_per_arm_individual'])} invitations per arm to detect +5 points of acceptance.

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
  generalized and {D['k_anonymity']['rows_suppressed']} rows suppressed. Tables in the report suppress cells below 5.
- **Leakage audit:** the CRM `score` and `lost` status are updated after acceptance and were excluded.
- **Consent:** both client companies gave written consent to publish the derived dataset and the aggregated results.
  Client names are replaced by `client_A` / `client_C`.

## How this was built
I defined the question, the assumptions and the modelling choices, and checked every result; much of the code was written
with an AI coding assistant (Claude Code).

## Limitations
Two campaigns over four months; day-precision dates; coarse title features; no message-content analysis (by design);
associations are not causal effects. See the report, section 8.
"""


# Private interview-prep kit (git-ignored); defines defense_fr() when present.
_KIT = ROOT / "src" / "_private_defense_kit_fr.py"
if _KIT.exists():
    exec(_KIT.read_text())


def main():
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "report.tex").write_text(fill(REPORT, subs))
    (ROOT / "docs" / "RESULTS.md").write_text(results_md())
    (ROOT / "README.md").write_text(readme())
    if "defense_fr" in globals():
        (ROOT / "docs" / "defense_kit_FR.md").write_text(defense_fr())
    print("wrote report.tex, RESULTS.md, README.md")


if __name__ == "__main__":
    main()
