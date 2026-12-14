"""Edge cases of the pilot analysis scripts that the codex reviews of report/D_report.md section 8 asked to pin down
(review/codex_report_D3.md, D4.md, D5.md): undefined indicators count as violations, values are read inside the trusted
window, differences are taken at one time on both sides, and bootstrap replicates without a crossing enter the eta_c
intervals with their range, not with a rank."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_pilot as ap  # noqa: E402
import etac_grids as eg  # noqa: E402


def test_first_exceed_non_finite_is_a_violation():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    assert ap.first_exceed(t, np.zeros(4), 1e-4) == 3.0                      # never violated: last time
    assert ap.first_exceed(t, np.array([0.0, 0.0, 2e-4, 0.0]), 1e-4) == 1.0  # last time before the violation, no re-entry
    assert ap.first_exceed(t, np.array([0.0, 1e-4, 0.0, 0.0]), 1e-4) == 3.0  # equal to the threshold passes
    for bad in (np.nan, np.inf, -np.inf):
        assert ap.first_exceed(t, np.array([0.0, bad, 0.0, 0.0]), 1e-4) == 0.0
    assert ap.first_exceed(t, np.cumsum([0.0, np.nan, 0.0, 0.0]), 1e-4) == 0.0   # NaN propagates through the cumulative sum


def test_nearest_finite_stays_inside_the_trusted_window():
    t = np.array([4.6, 4.85, 5.1, 5.35])
    x = np.array([np.nan, 1.0, 2.0, np.nan])
    assert ap.nearest_finite(t, x, 5.0) == (2.0, 5.1)              # no window: nearest stored value
    assert ap.nearest_finite(t, x, 5.0, t_max=5.0) == (1.0, 4.85)  # window ends at 5.0: the value at 5.1 is not read
    v, tv = ap.nearest_finite(t, x, 5.0, t_max=4.7)
    assert np.isnan(v) and np.isnan(tv)


def test_matched_never_mixes_output_times():
    a_rt, a_g = pd.Series({0: 0.50, 1: 0.60}), pd.Series({0: 0.49, 1: 0.59, 2: 0.70})
    b_rt, b_g = pd.Series({1: 0.55}), pd.Series({0: 0.48, 2: 0.69})
    a, b, kind = ap.matched(a_rt, a_g, b_rt, b_g)
    assert kind == "rt" and list(a.index) == [1] and a.loc[1] == 0.60 and b.loc[1] == 0.55
    a, b, kind = ap.matched(a_rt, a_g, pd.Series(dtype=float), b_g)        # the other side has no pi/2 value: both on the 0.05 grid
    assert kind == "g05" and list(a.index) == [0, 2] and a.loc[0] == 0.49 and b.loc[0] == 0.48
    a, b, kind = ap.matched(a_rt, a_g, b_rt, b_g, force_g05=True)
    assert kind == "g05"
    assert ap.matched(a_rt, pd.Series(dtype=float), pd.Series(dtype=float), b_g) is None
    assert abs(ap.t_g05(1) - 1.55) < 1e-12 and abs(ap.t_g05(6) - 9.40) < 1e-12


def test_etac_bounds_of_each_kind_of_replicate():
    etas = np.array([1.0, 2.0, 4.0])
    inside = np.array([[0.4, 0.6, 0.8]])
    lo, hi = eg.etac_bounds(inside, etas, "mean")
    assert lo == hi == 1.5
    assert eg.etac_bounds(np.array([[0.6, 0.7, 0.8]]), etas, "mean") == (0.0, 1.0)      # crossing under the grid
    assert eg.etac_bounds(np.array([[0.1, 0.2, 0.3]]), etas, "mean") == (4.0, np.inf)   # crossing above the grid
    assert eg.etac_bounds(np.array([[0.6, 0.4, 0.45]]), etas, "mean") == (0.0, np.inf)  # no upward crossing, neither side
    assert np.isnan(eg.cross(etas, [0.6, 0.4, 0.3]))                                    # a downward crossing is not a crossing
    assert eg.cross(etas, [0.5, 0.7, 0.9]) == 1.0                                       # level reached at the first grid point


def test_pct_matches_numpy_and_keeps_infinite_neighbours():
    rng = np.random.default_rng(0)
    v = rng.normal(size=5000)
    for q in (2.5, 50.0, 97.5):
        assert abs(eg.pct(v, q) - np.percentile(v, q)) < 1e-12
    lo = np.concatenate([np.full(200, -np.inf), v[:4800]])   # 4 % unresolved from below: the 2.5 % point is unresolved
    assert eg.pct(lo, 2.5) == -np.inf
    hi = np.concatenate([v[:4800], np.full(200, np.inf)])
    assert eg.pct(hi, 97.5) == np.inf and np.isfinite(eg.pct(hi, 50.0))


def test_outer_interval_contains_the_percentiles_of_any_completion():
    """Differences with unresolved members: whatever value the unresolved eta_c takes inside its range, the 2.5 % and 97.5 %
    points of the completed differences lie inside [pct(lower ends, 2.5), pct(upper ends, 97.5)]."""
    rng = np.random.default_rng(1)
    n = 4000
    a = rng.normal(0.95, 0.04, n); b = rng.normal(1.10, 0.05, n)
    unresolved = b < 1.0                                   # b's crossing lies under its grid [1, ...]: known only to be in [0, 1]
    blo, bhi = np.where(unresolved, 0.0, b), np.where(unresolved, 1.0, b)
    d_lo, d_hi = a - bhi, a - blo
    lo, hi = eg.pct(d_lo, 2.5), eg.pct(d_hi, 97.5)
    for fill in (0.0, 0.5, 1.0, None):                     # None: the true (hidden) values
        b_done = b if fill is None else np.where(unresolved, fill, b)
        q = np.percentile(a - b_done, [2.5, 97.5])
        assert lo <= q[0] + 1e-12 and q[1] <= hi + 1e-12
