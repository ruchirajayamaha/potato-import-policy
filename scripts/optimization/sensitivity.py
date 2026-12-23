"""Global sensitivity analysis and parameter-uncertainty propagation for Study C.

- compute_sobol_indices: Saltelli (2010) first-order estimator and Jansen (1999) total-order
  estimator on a scrambled Sobol design, with bootstrap confidence intervals.
- tornado_analysis: one-at-a-time swings of the selected policy between documented bounds.
- krinsky_robb_propagation: draws of the jointly estimated Study B moments (T, phi_hat,
  kappa_hat) from their stacked-HAC normal approximation, recalibration and re-optimisation.
"""
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import qmc


def compute_sobol_indices(
    param_names: List[str],
    evaluator_func: Callable[[np.ndarray], float],
    bounds: List[Tuple[float, float]],
    N: int = 256,
    seed: int = 42,
    n_boot: int = 0,
) -> pd.DataFrame:
    """First-order S1 (Saltelli 2010, eq. b) and total ST (Jansen) indices on [0,1]-scaled inputs.

    For input i, A_B^(i) is A with column i taken from B, and V is the variance of the pooled
    A and B responses:
        S1_i = mean(f(B) (f(A_B^(i)) - f(A))) / V
        ST_i = mean((f(A) - f(A_B^(i)))^2) / (2 V)
    With n_boot > 0, percentile intervals come from resampling rows of the design.
    """
    n_params = len(param_names)
    if N < 2 or N & (N - 1):
        raise ValueError("Use a power-of-two base size for the Sobol design")
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (n_params, 2) or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("Each parameter needs a strictly increasing interval")
    unit = qmc.Sobol(2 * n_params, scramble=True, seed=seed).random_base2(int(np.log2(N)))
    A, B = (qmc.scale(u, bounds[:, 0], bounds[:, 1]) for u in np.hsplit(unit, 2))

    def evaluate(samples):
        values = np.array([evaluator_func(row) for row in samples], dtype=float)
        if values.shape != (N,) or not np.isfinite(values).all():
            raise ValueError("The sensitivity response must be a finite scalar at every point")
        return values

    y_a, y_b = evaluate(A), evaluate(B)
    y_ab = [evaluate(np.where(np.arange(n_params) == i, B, A)) for i in range(n_params)]

    def indices(rows):
        ya, yb = y_a[rows], y_b[rows]
        variance = np.var(np.concatenate([ya, yb]))
        if variance == 0:
            raise ValueError("Sobol indices are undefined for a constant response")
        s1 = [np.mean(yb * (yab[rows] - ya)) / variance for yab in y_ab]
        st = [np.mean((ya - yab[rows]) ** 2) / (2 * variance) for yab in y_ab]
        return np.array(s1), np.array(st), variance

    s1, st, variance = indices(np.arange(N))
    out = pd.DataFrame(dict(Parameter=param_names, S1_FirstOrder=s1, ST_TotalOrder=st,
                            Low=bounds[:, 0], High=bounds[:, 1], Base_Samples=N,
                            Model_Evaluations=N * (n_params + 2), Output_Variance=variance))
    if n_boot:
        rng = np.random.default_rng(seed)
        draws = [indices(rng.integers(0, N, N)) for _ in range(n_boot)]
        s1b = np.array([d[0] for d in draws])
        stb = np.array([d[1] for d in draws])
        out["S1_CI_Lo"], out["S1_CI_Hi"] = np.percentile(s1b, [2.5, 97.5], axis=0)
        out["ST_CI_Lo"], out["ST_CI_Hi"] = np.percentile(stb, [2.5, 97.5], axis=0)
    return out


def check_sobol_constraints(table: pd.DataFrame) -> pd.DataFrame:
    """Theoretical constraints 0 <= S1 <= ST <= 1 and sum S1 <= 1, checked two ways.

    'strict' tests the point estimates. 'within_ci' accepts a point estimate that crosses a bound
    only if the bootstrap 95% interval still contains a value satisfying it (a true index equal
    to 0, or S1 equal to ST, gives unbiased estimates on both sides of the bound).
    """
    s1, st = table.S1_FirstOrder.to_numpy(), table.ST_TotalOrder.to_numpy()
    has_ci = {"S1_CI_Lo", "S1_CI_Hi", "ST_CI_Lo", "ST_CI_Hi"} <= set(table)
    rows = [
        ("0 <= S1", s1 >= 0, table.S1_CI_Hi.to_numpy() >= 0 if has_ci else None),
        ("S1 <= ST", s1 <= st, table.S1_CI_Lo.to_numpy() <= table.ST_CI_Hi.to_numpy() if has_ci else None),
        ("ST <= 1", st <= 1, table.ST_CI_Lo.to_numpy() <= 1 if has_ci else None),
        ("sum S1 <= 1", np.array([s1.sum() <= 1]), None),
    ]
    out = []
    for name, strict, ci in rows:
        out.append(dict(Constraint=name, Strict=bool(np.all(strict)),
                        Within_CI=bool(np.all(strict if ci is None else (strict | ci))),
                        Violating_Parameters=", ".join(table.Parameter[~strict]) if strict.size > 1 else ""))
    return pd.DataFrame(out)


def tornado_analysis(solve: Callable[[dict], dict], bounds: Dict[str, Tuple[float, float, float]]) -> pd.DataFrame:
    """solve(overrides) -> dict with 'SCL' and 'Qbar' of the selected policy.

    bounds maps a parameter name to (base, low, high)."""
    base = solve({})
    rows = []
    for name, (base_v, low_v, high_v) in bounds.items():
        lo, hi = solve({name: low_v}), solve({name: high_v})
        rows.append(dict(Parameter=name, Base_Value=base_v, Low_Value=low_v, High_Value=high_v,
                         SCL_Base=base["SCL"], SCL_at_Low=lo["SCL"], SCL_at_High=hi["SCL"],
                         SCL_Swing=abs(hi["SCL"] - lo["SCL"]),
                         Qbar_Base=base["Qbar"], Qbar_at_Low=lo["Qbar"], Qbar_at_High=hi["Qbar"],
                         Qbar_Swing=abs(hi["Qbar"] - lo["Qbar"])))
    return pd.DataFrame(rows).sort_values("SCL_Swing", ascending=False).reset_index(drop=True)


def krinsky_robb_propagation(mean: pd.Series, cov: pd.DataFrame, solve_draw: Callable[[pd.Series], dict],
                             B: int, seed: int) -> pd.DataFrame:
    """Draw B vectors from N(mean, cov) and return solve_draw's output for each draw."""
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(mean.to_numpy(), cov.loc[mean.index, mean.index].to_numpy(), size=B)
    rows = []
    for b, values in enumerate(draws):
        draw = pd.Series(values, index=mean.index)
        rows.append(dict(Draw=b + 1, **{f"draw_{k}": v for k, v in draw.items()}, **solve_draw(draw)))
    return pd.DataFrame(rows)
