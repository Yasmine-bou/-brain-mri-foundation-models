"""Paired inference with independent participant clusters."""

import numpy as np


def cluster_bootstrap(groups, rng, resamples=20000):
    """Percentile interval for the session-weighted mean paired difference."""
    sums = np.array([sum(group) for group in groups])
    sizes = np.array([len(group) for group in groups])
    if len(sizes) < 2:
        return "", ""
    draws = rng.integers(len(sizes), size=(resamples, len(sizes)))
    estimates = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def paired_permutation(groups):
    """Exact two-sided cluster sign-flip test for the saved small test cohorts."""
    totals = np.array([0.0])
    for group in groups:
        subtotal = sum(group)
        totals = np.concatenate((totals + subtotal, totals - subtotal))
    observed = abs(totals[0])
    magnitudes = np.abs(totals)
    extreme = (magnitudes >= observed) | np.isclose(
        magnitudes, observed, atol=1e-14, rtol=1e-12
    )
    return float(extreme.mean())


def holm_adjust(p_values):
    """Adjust one family of p-values, returning values in input order."""
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    for rank, index in enumerate(
        sorted(range(len(p_values)), key=p_values.__getitem__)
    ):
        previous = max(previous, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = previous
    return adjusted
