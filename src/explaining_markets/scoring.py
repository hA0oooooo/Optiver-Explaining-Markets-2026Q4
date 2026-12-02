"""Competition OLS primitives, copied from the official MIT-licensed scorer.

Source: explaining-markets/examples, commit 501bd3182cd42cf61a727e05bd4b3089b8d1338d
See docs/results.md for the evaluation protocol.

MIT License
Copyright (c) 2026 Explaining Markets

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass

DEGENERATE_SD = 1e-6

def percentile_ranks(values: Sequence[float]) -> list[float]:
    """Map each value to its percentile rank in ``[0, 1]`` (min -> 0, max -> 1).

    Ties share the average rank. With a single value the rank is ``0.5`` (no
    spread to rank against); an empty input returns ``[]``. This is a verbatim
    port of the competition scorer, so ranks match the leaderboard exactly.
    """
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    denom = n - 1
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        # positions i..j (0-indexed) tie; average position is (i + j) / 2.
        rank = ((i + j) / 2.0) / denom
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def no_spread(sum_sq_dev: float, n: int) -> bool:
    """Is this regressor's spread indistinguishable from none? See ``DEGENERATE_SD``."""
    return sum_sq_dev <= n * DEGENERATE_SD**2


@dataclass(frozen=True)
class OLSFit:
    """Result of regressing ``y`` (percentile-ranked CAR) on the predictors.

    ``beta`` is the coefficient on the prediction (or, for the surprise-only
    benchmark fit, on the single regressor). ``beta_surprise`` is the
    coefficient on the percentile-ranked earnings surprise in the two-regressor
    model — ``None`` for a univariate fit.
    """

    n: int
    alpha: float
    beta: float
    r_squared: float
    mse: float
    beta_surprise: float | None = None


def ols_fit(points: list[tuple[float, float]]) -> OLSFit | None:
    """Fit ``y = alpha + beta*x`` over ``(x, y)`` points.

    Returns ``None`` when the regression is undefined — fewer than 2 points, or
    zero variance in ``x`` (beta/R^2 indeterminate). R^2 is the squared Pearson
    correlation, identically ``1 - SS_res/SS_tot``. Verbatim port of the
    production scorer.
    """
    n = len(points)
    if n < 2:
        return None
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n
    s_xx = sum((p[0] - mean_x) ** 2 for p in points)
    s_yy = sum((p[1] - mean_y) ** 2 for p in points)
    s_xy = sum((p[0] - mean_x) * (p[1] - mean_y) for p in points)
    if no_spread(s_xx, n):
        # No spread in x — slope and explained variance undefined.
        return None
    beta = s_xy / s_xx
    alpha = mean_y - beta * mean_x
    ss_res = sum((p[1] - (alpha + beta * p[0])) ** 2 for p in points)
    mse = ss_res / n
    # SS_tot == 0 (all outcomes identical) leaves R^2 undefined; report 0.0 — a
    # constant target carries no variance for predictions to explain.
    r_squared = 0.0 if s_yy == 0.0 else 1.0 - ss_res / s_yy
    return OLSFit(n=n, alpha=alpha, beta=beta, r_squared=r_squared, mse=mse)


def ols_fit2(points: list[tuple[float, float, float]]) -> OLSFit | None:
    """Fit ``y = alpha + beta1*x1 + beta2*x2`` over ``(x1, x2, y)`` points
    (x1 = the submission's prediction, x2 = percentile-ranked surprise).

    Solves the centered 2x2 normal equations in closed form (Cramer's rule).
    ``beta`` carries beta1 (the prediction coefficient), ``beta_surprise``
    carries beta2, ``r_squared`` is the multiple R^2. Returns ``None`` with
    fewer than 3 points, when the SURPRISE regressor has no spread, or when the
    two regressors are perfectly collinear — in which case the submission is
    left unranked (there is deliberately NO univariate fallback on the
    surprise).

    A PREDICTION regressor with no spread — a submission answering the same
    constant on every event — is handled differently. Its coefficient is
    unidentified but its true contribution is nil, so the correct nested model
    in that limit is the surprise-only fit with ``beta1`` constrained to 0: a
    constant predictor is absorbed into the intercept and explains nothing.
    That is what comes back, giving ``delta_r_squared == 0.0`` exactly. Such a
    submission stays ranked — at the bottom, having added nothing — rather than
    disappearing from the board. Verbatim port of the production scorer.
    """
    n = len(points)
    if n < 3:
        return None
    mean_x1 = sum(p[0] for p in points) / n
    mean_x2 = sum(p[1] for p in points) / n
    mean_y = sum(p[2] for p in points) / n
    s11 = sum((p[0] - mean_x1) ** 2 for p in points)
    s22 = sum((p[1] - mean_x2) ** 2 for p in points)
    s12 = sum((p[0] - mean_x1) * (p[1] - mean_x2) for p in points)
    s1y = sum((p[0] - mean_x1) * (p[2] - mean_y) for p in points)
    s2y = sum((p[1] - mean_x2) * (p[2] - mean_y) for p in points)
    s_yy = sum((p[2] - mean_y) ** 2 for p in points)
    if no_spread(s22, n):
        # The surprise carries no cross-section — nothing to benchmark against.
        return None
    if no_spread(s11, n):
        # Constant predictions: return the beta1 = 0 model, computed exactly as
        # `ols_fit` would on the same (x2, y) sample so the delta against that
        # benchmark is bit-for-bit 0.0.
        beta2 = s2y / s22
        alpha = mean_y - beta2 * mean_x2
        ss_res = sum((p[2] - (alpha + beta2 * p[1])) ** 2 for p in points)
        return OLSFit(
            n=n,
            alpha=alpha,
            beta=0.0,
            r_squared=0.0 if s_yy == 0.0 else 1.0 - ss_res / s_yy,
            mse=ss_res / n,
            beta_surprise=beta2,
        )
    det = s11 * s22 - s12 * s12
    if det == 0.0:
        return None
    beta1 = (s22 * s1y - s12 * s2y) / det
    beta2 = (s11 * s2y - s12 * s1y) / det
    alpha = mean_y - beta1 * mean_x1 - beta2 * mean_x2
    ss_res = sum((p[2] - (alpha + beta1 * p[0] + beta2 * p[1])) ** 2 for p in points)
    mse = ss_res / n
    r_squared = 0.0 if s_yy == 0.0 else 1.0 - ss_res / s_yy
    return OLSFit(n=n, alpha=alpha, beta=beta1, r_squared=r_squared, mse=mse, beta_surprise=beta2)
