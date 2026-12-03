"""Shared paths, constants and figure style for the whole pipeline."""

import json
import os
from pathlib import Path

# Single-threaded numerical libraries: the data are small, and OpenMP
# over-subscription made gradient boosting 20x slower on a busy machine.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "connections_pseudo.csv"   # never published
CLEAN = ROOT / "data" / "clean" / "orbit_connections_clean.csv"
LOCAL = ROOT / "data" / "raw" / "features_local.csv"  # with company keys, never published
FIG = ROOT / "figures"
RES = ROOT / "results"
RESULTS_JSON = RES / "results.json"

TZ = "Europe/Paris"
EXPORT_DATE = "2026-12-03"     # date of the Supabase export (right-censoring point)
WINDOW_DAYS = 21               # primary acceptance window (covers ~95% of observed lags)
WINDOW_ALT = 14                # sensitivity analysis
TEST_SHARE = 0.30              # most recent 30% of eligible sends form the test set
SEED = 2026
N_BOOT = 2000

# --- figure style -----------------------------------------------------------
INK = "#1f2933"
MUTED = "#7b8794"
GRID = "#e4e7eb"
C1 = "#2f6fdf"   # primary (blue)
C2 = "#e8833a"   # secondary (orange)
C3 = "#3a9e6e"   # tertiary (green)
C4 = "#9b59b6"   # quaternary (purple)
PALETTE = [C1, C2, C3, C4, "#c0392b", "#16a085"]


def style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    })


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def load_results():
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text())
    return {}


def update_results(section, payload):
    """Every number used in the report/README goes through this file."""
    RES.mkdir(exist_ok=True)
    res = load_results()
    res[section] = payload
    RESULTS_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
