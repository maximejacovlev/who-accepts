"""Step 1 - feature engineering and pseudonymization.

Reads   data/raw/connections_pseudo.csv  (one row per LinkedIn connection request)
Writes  data/raw/features_local.csv      (modelling table, keeps hashed company key; never published)
        data/clean/orbit_connections_clean.csv (publishable: derived categories only)

The raw job title is used ONLY inside this script, by the deterministic
rule-based classifier below, and is never written anywhere.
"""

import hashlib
import re

import numpy as np
import pandas as pd

from config import CLEAN, EXPORT_DATE, LOCAL, RAW, TZ, WINDOW_ALT, WINDOW_DAYS, update_results

# ---------------------------------------------------------------------------
# 1. Rule-based job-title classifier (first matching rule wins; order matters)
# ---------------------------------------------------------------------------
B = r"(?<![a-zà-ÿ])"   # left word boundary that also works with accents
E = r"(?![a-zà-ÿ])"    # right word boundary


def rx(*words):
    return re.compile(B + "(?:" + "|".join(words) + ")" + E)


SENIORITY_RULES = [
    ("VP", rx(r"vice[- ]?pr[ée]sident(?:e)?", "vp", "svp", "evp", "avp")),
    ("C-suite & founders", rx("chief", "ceo", "cfo", "coo", "cio", "cto", "cro", "cdo", "cmo",
                              "ciso", "cco", "cpo", "pdg", r"pr[ée]sident(?:e)?", "president",
                              "founder", "co-?founder", r"co-?fondat(?:eur|rice)", r"fondat(?:eur|rice)",
                              "owner", "partner", r"associ[ée]", "managing director",
                              "general manager", r"directeur g[ée]n[ée]ral", r"directrice g[ée]n[ée]rale",
                              "board", "dg")),
    ("Director / Head", rx("director", "directeur", "directrice", "head", "direction", "chef de",
                           "global lead", "senior director", "leiter", "leiterin",
                           "drh", "daf", "dsi")),
    ("Manager / Lead", rx("manager", "responsable", "lead", "leader", "supervisor", r"coordinat\w*",
                          "team leader", r"encadrant\w*")),
    ("Individual contributor", rx("analyst", "analyste", "consultant", "consultante", "specialist",
                                  "engineer", r"ing[ée]nieur\w*", r"charg[ée]e?", "officer", "expert",
                                  "advisor", "adviser", "associate", "assistant", "assistante",
                                  "auditor", "auditeur", "controller", r"contr[ôo]leur\w*", "architect",
                                  "developer", "juriste", "counsel", "agent", "representative",
                                  "executive", "trader", "scientist", "gestionnaire",
                                  "conseiller", "conseillère", "collector", "secretary",
                                  r"sachbearbeiter\w*", "referent", r"r[ée]f[ée]rent\w*")),
]

FUNCTION_RULES = [
    ("General management", rx("ceo", "pdg", "managing director", "general manager",
                               r"directeur g[ée]n[ée]ral", r"directrice g[ée]n[ée]rale", "founder",
                               "co-?founder", r"fondat(?:eur|rice)", r"co-?fondat(?:eur|rice)",
                               "owner", "country manager", "dg", "board", "partner",
                               r"(?<!vice )(?<!vice-)pr[ée]sident(?:e)?", "secretary general",
                               r"secr[ée]taire g[ée]n[ée]ral\w*")),
    ("Risk, compliance & legal", rx("compliance", r"conformit[ée]", "risk", "risks", r"risques?",
                                    "aml", "lcb", "lcb-ft", "kyc", r"sanctions?", "fraud", "fraude",
                                    "legal", "juridique", "juriste", "counsel", "audit", "auditor",
                                    "cro", "regulatory", r"r[ée]glementaire", "contrôle permanent",
                                    "permanent control", "financial crime", "dpo", "privacy")),
    ("Finance", rx("finance", "financial", r"financi(?:er|ère)", "cfo", "credit", r"cr[ée]dit",
                   "controller", "controlling", r"contr[ôo]le de gestion", "treasury",
                   r"tr[ée]sorerie", "accounting", r"comptab\w*", "daf", "investment",
                   "investissement", "tax", "fiscal", "recouvrement", "collection",
                   "collections", "recovery", "contentieux", "debt", "asset", "leasing", "lease",
                   "bail", "insurance", "assurance", "daf")),
    ("IT, data & digital", rx("it", "data", "technology", r"technolog\w*", "tech", "cio", "cto",
                              "cdo", "digital", r"num[ée]rique", "engineering", "ai", "ia",
                              "security", r"s[ée]curit[ée]", "information", "analytics",
                              "software", "si", r"syst[èe]mes?", "cyber", "cybersecurity",
                              "architect", "developer", "ciso", "infrastructure", "cloud")),
    ("Sales & partnerships", rx("sales", "business development", "commercial", "commerciale",
                                "account", "accounts", r"partnerships?", r"partenariats?",
                                "ventes", "affaires", "bd", "revenue", "growth", "key account",
                                "business", "comptes", "grands comptes", "relation", "clients",
                                "network", "agency", "retail", r"markets?", "kunden", "vertrieb")),
    ("Operations", rx("operations", r"op[ée]rations?", "operational", r"op[ée]rationnel\w*",
                      "coo", "delivery", "process", "processes", "procurement", "achats",
                      "fleet", "remarketing", "back office", "middle office", "supply",
                      "logistics", "logistique", "service", "services", "operating",
                      "purchasing", "quality", r"qualit[ée]", "facility", "facilities")),
    ("Marketing, product & CX", rx("marketing", r"communications?", "product", "produit",
                                   "customer", "experience", "brand", "cx", "cmo", "design",
                                   r"\w*kommunikation", "pressesprecher", "public affairs", "events")),
    ("Strategy & transformation", rx("strategy", r"strat[ée]gie", "strategic", "transformation",
                                     "innovation", "project", "projet", "program", "programme",
                                     "consulting", "conseil", "pmo", "change", "sustainability",
                                     r"rse", "csr", "esg")),
    ("HR & administration", rx("hr", "human", "rh", "ressources humaines", "talent",
                               r"recruit\w*", "administrative", "administratif", "assistant",
                               "assistante", "office manager", "drh", r"personal\w*")),
]

FRENCH_MARKERS = rx("responsable", "directeur", "directrice", r"charg[ée]e?", r"conformit[ée]",
                    r"risques?", r"g[ée]n[ée]ral(?:e)?", r"op[ée]rations", "adjoint", "adjointe",
                    "chef", r"ing[ée]nieur\w*", "de", "des", "du", "et", "la", "le", "en charge",
                    "chez", "pour")
SCOPE_INTL = rx("global", "international", "group", "groupe", "europe", "european", "emea",
                "worldwide", "region", "regional", r"r[ée]gional(?:e)?", "area", "zone", "apac")
DEPUTY = rx("deputy", "adjoint", "adjointe", "assistant", "assistante", "junior", "associate",
            "intern", "stagiaire", "apprenti", "alternant", "alternante")
SEPARATORS = re.compile(r"\||•|·|/| - | – |,| & | and | et ")


def classify_title(title):
    """Return derived, non-identifying attributes of a job title."""
    t = (title or "").lower().strip()
    t = re.sub(r"\s+", " ", t)
    seniority = next((lab for lab, r in SENIORITY_RULES if r.search(t)), "Unclassified")
    function = next((lab for lab, r in FUNCTION_RULES if r.search(t)), "Other")
    n_words = len(re.findall(r"[a-zà-ÿ0-9]+", t))
    return {
        "seniority": seniority if t else "Unclassified",
        "function": function if t else "Other",
        "title_lang": "fr" if FRENCH_MARKERS.search(t) else "en",
        "scope_international": int(bool(SCOPE_INTL.search(t))),
        "deputy_or_junior": int(bool(DEPUTY.search(t))),
        "multi_role": int(len(SEPARATORS.findall(t)) >= 1),
        "title_words": n_words,
    }


# ---------------------------------------------------------------------------
# 2. Other features
# ---------------------------------------------------------------------------
COUNTRY_NORMALIZE = {
    "Royaume-Uni": "United Kingdom", "UK": "United Kingdom", "Italie": "Italy",
    "Allemagne": "Germany", "Espagne": "Spain", "Belgique": "Belgium", "Pays-Bas": "Netherlands",
    "Pologne": "Poland", "Suisse": "Switzerland", "Tunisie": "Tunisia", "Pérou": "Peru",
    "Etats-Unis": "United States", "États-Unis": "United States", "USA": "United States",
    "Suède": "Sweden", "Irlande": "Ireland", "Autriche": "Austria", "Danemark": "Denmark",
    "Maroc": "Morocco",
}
MIN_COUNTRY = 30
PRIOR_RATE = 0.30      # prior mean of the shrinkage: a round value close to the overall rate
                       # (fixed in advance; results are insensitive to PRIOR_STRENGTH in 5-20)
PRIOR_STRENGTH = 10    # weight of the prior, in "pseudo-invitations"


def hour_bucket(h):
    if h < 7:
        return "night (0-6h)"
    if h < 10:
        return "early (7-9h)"
    if h < 12:
        return "late morning (10-11h)"
    if h < 18:
        return "afternoon (12-17h)"
    return "evening (18-23h)"


def depth_bucket(n):
    if pd.isna(n) or n < 10:
        return "<10"
    if n < 50:
        return "10-49"
    if n < 200:
        return "50-199"
    return "200+"


def prior_bucket(n):
    return "0" if n == 0 else ("1-4" if n < 5 else ("5-19" if n < 20 else "20+"))


def build():
    d = pd.read_csv(RAW)
    export = pd.Timestamp(EXPORT_DATE, tz=TZ)
    for c in ["sent_at", "accepted_at", "msg_at", "reply_at", "contact_created_at"]:
        d[c] = pd.to_datetime(d[c], format="mixed", utc=True).dt.tz_convert(TZ)

    titles = d["job_title"].fillna("").map(classify_title).apply(pd.Series)
    d = pd.concat([d, titles], axis=1)

    # time of sending (Paris local time)
    d["sent_date"] = d["sent_at"].dt.normalize()
    d["weekday"] = d["sent_at"].dt.day_name().str[:3]
    d["hour"] = d["sent_at"].dt.hour
    d["hour_bucket"] = d["hour"].map(hour_bucket)
    d["lead_time_days"] = (d["sent_at"] - d["contact_created_at"]).dt.total_seconds() / 86400

    # country
    c = d["country"].replace(COUNTRY_NORMALIZE).fillna("Unknown")
    counts = c.value_counts()
    d["country_group"] = c.where(c.map(counts) >= MIN_COUNTRY, "Other")

    # account depth and "social proof" inside the same company (strictly before the send)
    d["account_depth"] = d["company_contacts"].fillna(1)
    d["account_depth_bucket"] = d["company_contacts"].map(depth_bucket)
    d = d.sort_values("sent_at").reset_index(drop=True)
    d["acc_date"] = d["accepted_at"].dt.normalize()
    # contacts without a company were hashed from the string "none" in the export query
    none_hash = hashlib.md5(b"b3rknone").hexdigest()
    has_co = (d["company"] != none_hash).to_numpy()
    # Company track record, strictly time-respecting: among colleagues invited at
    # least WINDOW_DAYS days before this send (so their outcome is fully known),
    # how many accepted (before this send)? Shrunk towards PRIOR_RATE (empirical Bayes).
    prior_inv, prior_acc, n_mat, k_mat = [], [], [], []
    hist = {}
    for _, r in d.iterrows():
        h = hist.setdefault(r["company"], [])
        prior_inv.append(len(h))
        prior_acc.append(sum(1 for _s, a in h if pd.notna(a) and a < r["sent_date"]))
        mature = [(s, a) for s, a in h if (r["sent_date"] - s).days >= WINDOW_DAYS]
        n_mat.append(len(mature))
        k_mat.append(sum(1 for s, a in mature
                         if pd.notna(a) and (a - s).days <= WINDOW_DAYS and a < r["sent_date"]))
        h.append((r["sent_date"], r["acc_date"]))
    d["prior_invited_colleagues"] = np.where(has_co, prior_inv, 0)
    d["prior_accepted_colleagues"] = np.where(has_co, prior_acc, 0)
    d["company_mature_invites"] = np.where(has_co, n_mat, 0)
    d["company_mature_accepts"] = np.where(has_co, k_mat, 0)
    d["company_track_rate"] = ((d["company_mature_accepts"] + PRIOR_STRENGTH * PRIOR_RATE)
                               / (d["company_mature_invites"] + PRIOR_STRENGTH))

    # outcomes (day precision: acceptance dates carry no time of day)
    lag = (d["acc_date"] - d["sent_date"]).dt.days
    d["accepted"] = d["accepted_at"].notna().astype(int)
    d["accept_lag_days"] = lag.clip(lower=0)
    d["followup_days"] = (export - d["sent_date"]).dt.days
    for w in (WINDOW_DAYS, WINDOW_ALT):
        d[f"eligible_{w}d"] = (d["followup_days"] >= w).astype(int)
        d[f"accepted_{w}d"] = ((d["accepted"] == 1) & (d["accept_lag_days"] <= w)).astype(int)
    d["duration_days"] = np.where(d["accepted"] == 1, d["accept_lag_days"], d["followup_days"])
    d["messaged"] = d["msg_at"].notna().astype(int)
    d["msg_followup_days"] = (export - d["msg_at"].dt.normalize()).dt.days
    d["replied"] = d["reply_at"].notna().astype(int)
    d["client"] = d["org"]

    # bookkeeping on data quality / leakage, for the report
    quality = {
        "n_rows": int(len(d)),
        "date_min": str(d["sent_date"].min().date()),
        "date_max": str(d["sent_date"].max().date()),
        "n_clients": int(d["client"].nunique()),
        "n_companies": int(d["company"].nunique()),
        "n_accepted": int(d["accepted"].sum()),
        "n_messaged": int(d["messaged"].sum()),
        "n_replied": int(d["replied"].sum()),
        "n_replied_with_message": int(((d["replied"] == 1) & (d["messaged"] == 1)).sum()),
        "share_same_day_accept": float((d.loc[d.accepted == 1, "accept_lag_days"] == 0).mean()),
        "lag_q50": float(d.loc[d.accepted == 1, "accept_lag_days"].quantile(.5)),
        "lag_q75": float(d.loc[d.accepted == 1, "accept_lag_days"].quantile(.75)),
        "lag_q90": float(d.loc[d.accepted == 1, "accept_lag_days"].quantile(.9)),
        "lag_q95": float(d.loc[d.accepted == 1, "accept_lag_days"].quantile(.95)),
        "share_accept_within_window": float((d.loc[d.accepted == 1, "accept_lag_days"] <= WINDOW_DAYS).mean()),
        "n_negative_lag_clipped": int((lag < 0).sum()),
        "leak_score_accepted_if_positive": float(d.loc[d.score > 0, "accepted"].mean()),
        "leak_score_positive_if_accepted": float((d.loc[d.accepted == 1, "score"] > 0).mean()),
        "leak_status_lost_n": int((d.status == "lost").sum()),
        "already_connected_n": int(d.already_connected.sum()),
        "viewed_before_n": int(d.viewed_before.sum()),
        "bulk_n": int(d.bulk.sum()),
        "title_unclassified_share": float((d.seniority == "Unclassified").mean()),
        "function_other_share": float((d.function == "Other").mean()),
        "n_eligible_window": int(d[f"eligible_{WINDOW_DAYS}d"].sum()),
        "n_eligible_alt": int(d[f"eligible_{WINDOW_ALT}d"].sum()),
        "constant_columns_dropped": ["company_industry", "tags", "imported", "n_sent_events"],
    }

    local_cols = ["cid", "company", "client", "sent_at", "sent_date", "weekday", "hour",
                  "hour_bucket", "seniority", "function", "title_lang", "scope_international",
                  "deputy_or_junior", "multi_role", "title_words", "country_group",
                  "account_depth", "account_depth_bucket", "prior_invited_colleagues",
                  "prior_accepted_colleagues", "company_mature_invites",
                  "company_mature_accepts", "company_track_rate", "lead_time_days", "bulk", "accepted",
                  "accept_lag_days", "followup_days", "duration_days",
                  f"eligible_{WINDOW_DAYS}d", f"accepted_{WINDOW_DAYS}d",
                  f"eligible_{WINDOW_ALT}d", f"accepted_{WINDOW_ALT}d",
                  "messaged", "msg_followup_days", "replied"]
    local = d[local_cols].copy()
    local["sent_at"] = local["sent_at"].astype(str)
    local["sent_date"] = local["sent_date"].dt.date.astype(str)
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    local.to_csv(LOCAL, index=False)

    # publishable table: no identifiers, no free text, coarse buckets
    pub = pd.DataFrame({
        "row_id": np.arange(1, len(d) + 1),
        "client": d["client"],
        "sent_week": d["sent_date"].dt.strftime("%G-W%V"),
        "weekday": d["weekday"],
        "hour_bucket": d["hour_bucket"],
        "seniority": d["seniority"],
        "function": d["function"],
        "title_lang": d["title_lang"],
        "scope_international": d["scope_international"],
        "deputy_or_junior": d["deputy_or_junior"],
        "multi_role": d["multi_role"],
        "title_words_bucket": pd.cut(d["title_words"], [-1, 3, 7, 1000],
                                     labels=["1-3", "4-7", "8+"]).astype(str),
        # published geography is coarser than the modelling one (k-anonymity)
        "country_group": d["country_group"].map(
            lambda c: c if c == "France" else ("Other / unknown" if c in ("Other", "Unknown")
                                               else "Rest of Europe")),
        "account_depth_bucket": d["account_depth_bucket"],
        "prior_invited_bucket": d["prior_invited_colleagues"].map(prior_bucket),
        "prior_accepted_bucket": d["prior_accepted_colleagues"].map(prior_bucket),
        "lead_time_weeks": (d["lead_time_days"] // 7).astype(int),
        "bulk": d["bulk"].astype(int),
        "followup_days": d["followup_days"],
        "accepted": d["accepted"],
        "accept_lag_days": d["accept_lag_days"],
        f"accepted_{WINDOW_DAYS}d": d[f"accepted_{WINDOW_DAYS}d"],
        "messaged": d["messaged"],
        "replied": d["replied"],
    })
    return d, pub, quality


if __name__ == "__main__":
    from privacy import enforce_k_anonymity

    d, pub, quality = build()
    pub, kinfo = enforce_k_anonymity(pub)
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    pub.to_csv(CLEAN, index=False)
    quality["k_anonymity"] = kinfo
    update_results("data", quality)
    print(f"{len(d)} rows -> {CLEAN.name}; k-anonymity: {kinfo}")
