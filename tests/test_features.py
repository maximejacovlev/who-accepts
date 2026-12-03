"""Unit tests of the rule-based job-title classifier (synthetic titles only)."""

import pytest

from features import classify_title


@pytest.mark.parametrize("title, seniority, function", [
    ("Chief Financial Officer", "C-suite & founders", "Finance"),
    ("Vice President Sales EMEA", "VP", "Sales & partnerships"),
    ("Head of Compliance", "Director / Head", "Risk, compliance & legal"),
    ("Responsable conformité LCB-FT", "Manager / Lead", "Risk, compliance & legal"),
    ("Directeur des Systèmes d'Information", "Director / Head", "IT, data & digital"),
    ("Data Analyst", "Individual contributor", "IT, data & digital"),
    ("Co-founder & CEO", "C-suite & founders", "General management"),
    ("Key Account Manager", "Manager / Lead", "Sales & partnerships"),
    ("", "Unclassified", "Other"),
])
def test_classifier(title, seniority, function):
    out = classify_title(title)
    assert out["seniority"] == seniority
    assert out["function"] == function


def test_vice_president_is_not_ceo():
    out = classify_title("Vice-Président Opérations")
    assert out["seniority"] == "VP"
    assert out["function"] == "Operations"


def test_language_and_flags():
    fr = classify_title("Directrice adjointe des risques, groupe")
    assert fr["title_lang"] == "fr"
    assert fr["deputy_or_junior"] == 1
    assert fr["scope_international"] == 1
    en = classify_title("Global Head of Risk | Board Member")
    assert en["title_lang"] == "en"
    assert en["multi_role"] == 1


def test_classifier_is_deterministic():
    t = "Senior Manager, Financial Crime Compliance"
    assert classify_title(t) == classify_title(t)
