"""Small formatting helpers so every number in the documents comes from results.json."""

from config import load_results


class R:
    """Attribute/Item access to results.json with a clear error if a key is missing."""

    def __init__(self, d=None):
        self._d = load_results() if d is None else d

    def __getitem__(self, k):
        v = self._d[k]
        return R(v) if isinstance(v, dict) else v

    def get(self, k, default=None):
        v = self._d.get(k, default)
        return R(v) if isinstance(v, dict) else v

    def keys(self):
        return self._d.keys()

    def raw(self):
        return self._d


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def pp(x, d=0):
    """percentage without the % sign (for LaTeX, where % must be escaped)."""
    return f"{100 * x:.{d}f}"


def ci(lo, hi, d=0, unit="%"):
    return f"[{100 * lo:.{d}f}–{100 * hi:.{d}f}{unit}]"


def num(x, d=0):
    return f"{x:,.{d}f}"


def tex(s):
    """Escape a plain string for LaTeX."""
    rep = {"%": r"\%", "&": r"\&", "_": r"\_", "#": r"\#", "–": "--", "→": r"$\rightarrow$",
           "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$", "ρ": r"$\rho$", "α": r"$\alpha$"}
    for a, b in rep.items():
        s = s.replace(a, b)
    return s
