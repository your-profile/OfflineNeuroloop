"""Canonical continuous labels shared by decoder training, eval, and RL.

Raw ``continuous_optimal`` does not have one polarity across conditions:
Flappy/Lunar Watch rise with action quality, while Play and Robot fall with
action quality. The RL update treats the continuous neural signal as error
(``1 - signal`` = optimality). Every consumer therefore stores the same
quantity:

    continuous error in [0, 1]
      0 = best action quality in the loaded labels
      1 = worst action quality in the loaded labels
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _as_float_array(values) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)


def parse_action_vector(value) -> np.ndarray:
    """Parse a scalar action or a vector / probability action."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return np.asarray([], dtype=float)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return np.asarray([float(value)], dtype=float)
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=float).ravel()
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=float).ravel()
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return np.asarray([], dtype=float)
    text = text.strip("[]()").replace(",", " ")
    arr = np.fromstring(text, sep=" ")
    return np.asarray(arr, dtype=float).ravel()


def action_quality(actions, optimal_actions) -> np.ndarray:
    """Higher = closer to the recorded optimal action.

    Discrete actions use the optimal policy probability of the taken action.
    Continuous actions use negative L2 distance to the optimal action.
    """
    actions = list(actions)
    optimal_actions = list(optimal_actions)
    n = min(len(actions), len(optimal_actions))
    quality = np.full(n, np.nan, dtype=float)
    for i in range(n):
        taken = parse_action_vector(actions[i])
        optimal = parse_action_vector(optimal_actions[i])
        if taken.size == 0 or optimal.size == 0:
            continue
        if taken.size == 1 and optimal.size > 1:
            idx = int(round(float(taken[0])))
            if 0 <= idx < optimal.size:
                quality[i] = float(optimal[idx])
            continue
        if taken.size == optimal.size:
            quality[i] = -float(np.linalg.norm(taken - optimal))
    return quality


def infer_continuous_is_optimality(
    continuous,
    *,
    actions=None,
    optimal_actions=None,
    binary=None,
    min_abs_corr: float = 0.15,
) -> bool:
    """Return True when higher raw continuous values mean better actions."""
    cont = _as_float_array(continuous)
    if actions is not None and optimal_actions is not None:
        quality = action_quality(actions, optimal_actions)
        n = min(len(cont), len(quality))
        mask = np.isfinite(cont[:n]) & np.isfinite(quality[:n])
        if int(mask.sum()) >= 8:
            corr = np.corrcoef(cont[:n][mask], quality[:n][mask])[0, 1]
            if np.isfinite(corr) and abs(float(corr)) >= min_abs_corr:
                return bool(corr > 0.0)

    if binary is not None:
        klass = _as_float_array(binary)
        n = min(len(cont), len(klass))
        mask = np.isfinite(cont[:n]) & np.isfinite(klass[:n])
        if int(mask.sum()) >= 8:
            corr = np.corrcoef(cont[:n][mask], klass[:n][mask])[0, 1]
            # Class 0 is optimal, so a negative corr means higher continuous is better.
            if np.isfinite(corr) and abs(float(corr)) >= min_abs_corr:
                return bool(corr < 0.0)

    # Default matches the existing RL convention: treat the raw value as error.
    return False


def to_canonical_continuous_error(
    continuous,
    *,
    actions=None,
    optimal_actions=None,
    binary=None,
    min_abs_corr: float = 0.15,
    fit_mask=None,
) -> np.ndarray:
    """Map raw continuous labels onto shared error in [0, 1].

    When ``fit_mask`` is given, polarity and min/max are estimated only on
    those samples, then applied to the full series. This keeps decoder-train
    scaling from using later RL-holdout extrema.
    """
    raw = _as_float_array(continuous)
    fit = np.ones(len(raw), dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if fit.shape[0] != len(raw):
        raise ValueError("fit_mask length must match continuous labels")

    def _masked(values):
        if values is None:
            return None
        arr = _as_float_array(values)
        n = min(len(arr), len(raw))
        out = np.full(len(raw), np.nan, dtype=float)
        out[:n] = arr[:n]
        out[~fit] = np.nan
        return out

    optimality = infer_continuous_is_optimality(
        np.where(fit, raw, np.nan),
        actions=_masked(actions),
        optimal_actions=_masked(optimal_actions),
        binary=_masked(binary),
        min_abs_corr=min_abs_corr,
    )
    error = -raw if optimality else raw.copy()
    finite_fit = fit & np.isfinite(error)
    out = np.full_like(error, np.nan, dtype=float)
    finite = np.isfinite(error)
    if not bool(finite_fit.any()):
        if not bool(finite.any()):
            return out
        finite_fit = finite
    lo = float(np.min(error[finite_fit]))
    hi = float(np.max(error[finite_fit]))
    if hi <= lo:
        out[finite] = 0.0
        return out
    out[finite] = np.clip((error[finite] - lo) / (hi - lo), 0.0, 1.0)
    return out


def canonicalize_continuous_frame(
    df: pd.DataFrame,
    *,
    continuous_col: str = "continuous_optimal",
    binary_col: str = "binary_optimal",
    action_cols: tuple[str, ...] = ("actions", "actions_label"),
    optimal_cols: tuple[str, ...] = ("optimal_actions", "optimal_actions_label"),
    fit_mask=None,
) -> pd.Series:
    """Canonicalize a label frame that may contain task or labeled action columns.

    ``fit_mask`` restricts polarity and min/max to decoder-train samples.
    """
    if continuous_col not in df.columns:
        raise KeyError(f"Missing continuous label column {continuous_col!r}")

    actions = next((df[c] for c in action_cols if c in df.columns), None)
    optimal = next((df[c] for c in optimal_cols if c in df.columns), None)
    binary = df[binary_col] if binary_col in df.columns else None
    values = to_canonical_continuous_error(
        df[continuous_col],
        actions=None if actions is None else actions.to_numpy(),
        optimal_actions=None if optimal is None else optimal.to_numpy(),
        binary=None if binary is None else binary.to_numpy(),
        fit_mask=fit_mask,
    )
    return pd.Series(values, index=df.index, name=continuous_col)
