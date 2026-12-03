"""The published dataset must not contain anything that identifies a person or a company."""

import pandas as pd
import pytest

from config import CLEAN, RAW
from privacy import K, QI, enforce_k_anonymity, scan_for_pii


@pytest.fixture(scope="module")
def clean():
    if not CLEAN.exists():
        pytest.skip("run src/features.py first")
    return pd.read_csv(CLEAN)


def test_no_pii_patterns(clean):
    raw_titles = pd.read_csv(RAW)["job_title"].dropna().tolist() if RAW.exists() else []
    assert scan_for_pii(clean, raw_titles) == []


def test_no_identifier_columns(clean):
    for col in ["cid", "company", "job_title", "full_name", "email", "linkedin_url", "city", "source"]:
        assert col not in clean.columns


def test_k_anonymity(clean):
    assert clean.groupby(QI, dropna=False).size().min() >= K


def test_scan_catches_leaks():
    bad = pd.DataFrame({"row_id": [1, 2], "x": ["jane@acme.com", "https://linkedin.com/in/jane"]})
    assert len(scan_for_pii(bad)) >= 2


def test_k_anonymity_generalizes_small_groups():
    df = pd.DataFrame({"row_id": range(12), "client": ["A"] * 12, "country_group": ["France"] * 12,
                       "seniority": ["VP"] * 11 + ["CEO"], "function": ["Finance"] * 12,
                       "account_depth_bucket": ["<10"] * 12, "title_lang": ["en"] * 12})
    out, info = enforce_k_anonymity(df, k=5)
    assert out.groupby(QI).size().min() >= 5
    assert info["min_class_size_before"] == 1
