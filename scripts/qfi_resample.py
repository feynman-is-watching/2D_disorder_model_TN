"""Finite-sample corrections for F_B = F_Q(mean_r rho_r, G).

F_B is a nonlinear function of the sample-mean state, so with n realizations it carries a
bias of order 1/n (for randomly dephased Bell pairs about 16 (E|c|^2 - |E c|^2) / n, at most 4/n).

jackknife(rhos)  leave-one-out estimate n F(all) - (n-1) mean_i F(without i), which removes the
                 1/n term of the bias, and its jackknife standard error.  For a statistic that is
                 quadratic in the mean (dephased Bell pairs: F_B = 16 |mean c|^2) it equals the
                 unbiased U-statistic exactly.  It may be slightly negative when F_B is near 0.
bootstrap(rhos)  B resamples of n realizations with replacement: standard deviation and the
                 2.5 / 97.5 percentiles of F(mean of resample).  This is the spread of the naive
                 F_B, so the interval is centred on the biased value; read it as an uncertainty, and
                 the jackknife value as the bias-corrected estimate.
NumPy only.
"""
from __future__ import annotations

import numpy as np

from analyze_ab_qfi import G, QFI_TOL

BOOTSTRAP_DEFAULT = 1000
BOOTSTRAP_SEED = 20261227
COLUMNS = ("qfi_of_mean_rho_jack", "qfi_of_mean_rho_jack_se",
           "qfi_of_mean_rho_boot_se", "qfi_of_mean_rho_boot_lo", "qfi_of_mean_rho_boot_hi")


def qfi_batch(rhos):
    """SLD QFI for a stack (..., 4, 4) of normalized Hermitian states; same formula as analyze_ab_qfi.qfi."""
    p, u = np.linalg.eigh(rhos)
    p = p.clip(min=0)
    den = p[..., :, None] + p[..., None, :]
    num = (p[..., :, None] - p[..., None, :]) ** 2
    w = np.divide(num, den, out=np.zeros_like(num), where=den > QFI_TOL)
    gt = np.swapaxes(u.conj(), -1, -2) @ G @ u
    return 2 * np.sum(w * np.abs(gt) ** 2, axis=(-2, -1))


def _normalize(m):
    m = (m + np.swapaxes(m.conj(), -1, -2)) / 2
    return m / np.trace(m, axis1=-2, axis2=-1).real[..., None, None]


def jackknife(rhos):
    """(estimate, standard error) of F_Q(mean rho); NaN for fewer than 2 samples."""
    rhos = np.asarray(rhos)
    n = len(rhos)
    if n < 2:
        return np.nan, np.nan
    full = qfi_batch(_normalize(rhos.mean(0)))
    loo = qfi_batch(_normalize((rhos.sum(0)[None] - rhos) / (n - 1)))
    mean_loo = loo.mean()
    est = n * full - (n - 1) * mean_loo
    se = np.sqrt((n - 1) / n * np.sum((loo - mean_loo) ** 2))
    return float(est), float(se)


def bootstrap(rhos, n_boot=BOOTSTRAP_DEFAULT, rng=None):
    """(standard deviation, 2.5 %, 97.5 %) of F_Q(mean rho) over resamples; NaN for fewer than 2 samples."""
    rhos = np.asarray(rhos)
    n = len(rhos)
    if n < 2 or n_boot <= 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(BOOTSTRAP_SEED) if rng is None else rng
    idx = rng.integers(0, n, size=(n_boot, n))
    values = qfi_batch(_normalize(rhos[idx].mean(1)))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(values.std(ddof=1)), float(lo), float(hi)


def resample_columns(states_by_r, ntime, n_boot=BOOTSTRAP_DEFAULT, seed=BOOTSTRAP_SEED):
    """For one (L, eta, method) group: arrays (T,) for every name in COLUMNS.

    states_by_r: list over realizations of per-time lists of (rho or None, status).  Only the
    realizations valid at that time enter, the same ones as F_A and F_B.
    """
    out = {name: np.full(ntime, np.nan) for name in COLUMNS}
    rng = np.random.default_rng(seed)
    for k in range(ntime):
        rhos = [seq[k][0] for seq in states_by_r if seq[k][0] is not None]
        if len(rhos) < 2:
            continue
        rhos = np.array(rhos)
        out[COLUMNS[0]][k], out[COLUMNS[1]][k] = jackknife(rhos)
        out[COLUMNS[2]][k], out[COLUMNS[3]][k], out[COLUMNS[4]][k] = bootstrap(rhos, n_boot, rng)
    return out
