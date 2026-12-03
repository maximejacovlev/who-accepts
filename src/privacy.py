"""Privacy safeguards for the publishable dataset.

1. k-anonymity on the categorical quasi-identifiers: every combination of
   (client, country, seniority, function, account depth, title language) must
   be shared by at least K rows. Rows in smaller groups are generalized step by
   step (function -> country -> seniority) until the rule holds.
2. A PII scan used by the tests: no e-mail, URL, LinkedIn handle or raw job
   title may appear anywhere in the published file.
"""

import re

import pandas as pd

K = 5
QI = ["client", "country_group", "seniority", "function", "account_depth_bucket", "title_lang"]
GENERALIZE = [("function", "Other (generalized)"), ("country_group", "Other / unknown"),
              ("seniority", "Generalized"), ("account_depth_bucket", "Generalized")]


def class_sizes(df):
    return df.groupby(QI, dropna=False)["row_id"].transform("size")


def enforce_k_anonymity(df, k=K):
    df = df.copy()
    before = int(class_sizes(df).min())
    changed = {}
    for col, value in GENERALIZE:
        small = class_sizes(df) < k
        if not small.any():
            break
        changed[col] = int(small.sum())
        df.loc[small, col] = value
    sizes = class_sizes(df)
    dropped = int((sizes < k).sum())
    df = df[sizes >= k].copy()
    return df, {"k": k, "quasi_identifiers": QI, "min_class_size_before": before,
                "cells_generalized": changed, "rows_suppressed": dropped,
                "min_class_size_after": int(class_sizes(df).min())}


PII_PATTERNS = [re.compile(p, re.I) for p in [r"@", r"https?://", r"www\.", r"linkedin\.com",
                                               r"\+?\d[\d .-]{8,}\d"]]


def scan_for_pii(df, raw_titles=()):
    """Return a list of problems found in a dataframe meant for publication."""
    problems = []
    text_cols = df.select_dtypes(include="object").columns
    blob = pd.Series(dtype=str)
    for c in text_cols:
        blob = pd.concat([blob, df[c].astype(str)])
    values = set(blob.unique())
    for p in PII_PATTERNS:
        hits = [v for v in values if p.search(v)]
        if hits:
            problems.append(f"pattern {p.pattern!r} found in {len(hits)} values")
    long_titles = {t.strip().lower() for t in raw_titles if isinstance(t, str) and len(t.strip()) >= 6}
    leaked = [v for v in values if v.strip().lower() in long_titles]
    if leaked:
        problems.append(f"{len(leaked)} raw job titles found verbatim")
    forbidden_cols = {"cid", "company", "job_title", "full_name", "email", "linkedin_url", "city"}
    if forbidden_cols & set(df.columns):
        problems.append(f"forbidden columns: {forbidden_cols & set(df.columns)}")
    return problems
