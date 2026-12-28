"""Eval-compatible decoder: robust scale + window features + shrinkage LDA/Ridge.

Matches ``src/eval`` (within-subject tests): same channels/pairs features,
ambiguity handling via ``build_windows``, hemodynamic ``temporal_shift``, and
purged embargo in seconds on window timestamps — not a random row holdout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.eval.channels import CHANNELS_DSI, PAIRS_DSI
from src.eval.cv import fit_score, make_model, purged_oof
from src.eval.data import load_aligned, pid_key
from src.eval.features import _featurize_seg, build_windows
from src.eval.settings import normalize_granularity
from src.models.decoder_bank import normalize_pid


@dataclass
class RobustWindowDecoder:
    """Sklearn-like wrapper: ``predict`` on feature rows, ``predict_raw`` on TxC."""

    model: Any
    med: np.ndarray
    mad: np.ndarray
    channels: list[str]
    pairs: list[tuple[str, str]]
    granularity: str = "binary"
    holdout_metric: float | None = None
    n_train: int = 0
    n_holdout: int = 0
    temporal_shift: float = 0.0

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.med) / self.mad, -10.0, 10.0)

    def featurize_raw(self, X: np.ndarray, sample_period_s: float = 1.0 / 5.2) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) < 2:
            raise ValueError("raw window must be [T, C] with T>=2")
        Z = self._scale(X)
        # elapsed seconds (eval uses real time, not sample index)
        tt = np.arange(len(Z), dtype=float) * float(sample_period_s)
        C = min(Z.shape[1], len(self.channels))
        feat = _featurize_seg(Z[:, :C], tt, self.channels[:C], self.pairs)
        return feat

    def predict_raw(self, X: np.ndarray, sample_period_s: float = 1.0 / 5.2):
        f = self.featurize_raw(X, sample_period_s=sample_period_s)[None, :]
        return self.model.predict(f)

    def predict_proba_raw(self, X: np.ndarray, sample_period_s: float = 1.0 / 5.2):
        f = self.featurize_raw(X, sample_period_s=sample_period_s)[None, :]
        return self.model.predict_proba(f)

    def predict(self, F):
        return self.model.predict(np.asarray(F))

    def predict_proba(self, F):
        return self.model.predict_proba(np.asarray(F))

    @property
    def classes_(self):
        return getattr(self.model, "classes_", None)


def _robust_stats(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.median(Z, axis=0)
    mad = 1.4826 * np.median(np.abs(Z - med), axis=0)
    mad[mad == 0] = 1.0
    return med, mad


def _episode_spans(task_df: pd.DataFrame, pid: str) -> list[tuple[tuple, pd.Timestamp, pd.Timestamp]]:
    """Return [( (participantKey, episode), t_start, t_end ), ...] for this pid."""
    df = task_df.copy()
    df["participantKey"] = df["participantKey"].astype(str)
    df["episode"] = pd.to_numeric(df["episode"], errors="coerce").astype("Int64")
    df = df[df["participantKey"].map(normalize_pid) == normalize_pid(pid)]
    if df.empty:
        return []
    spans = []
    for key, g in df.groupby(["participantKey", "episode"], sort=False):
        t = pd.to_datetime(g["time"], utc=True)
        spans.append((key, t.min(), t.max()))
    return spans


def _assign_windows_to_episodes(T_elapsed: np.ndarray, t0: pd.Timestamp, spans) -> np.ndarray:
    """Map each window start (elapsed s) to episode key index, or -1."""
    abs_t = pd.to_datetime(t0) + pd.to_timedelta(T_elapsed, unit="s")
    out = np.full(len(T_elapsed), -1, dtype=int)
    for i, (key, lo, hi) in enumerate(spans):
        m = (abs_t >= lo) & (abs_t <= hi)
        out[m] = i
    return out


def _embargo_train_mask(T: np.ndarray, te: np.ndarray, gap_s: float) -> np.ndarray:
    """Keep train indices at least ``gap_s`` away from *every* holdout window.

    Uses nearest-holdout distance so interleaved (non-contiguous) selection /
    feedback blocks only purge local boundaries — not the entire span between
    the first and last holdout sample.
    """
    tr = ~te
    if not te.any() or not tr.any():
        return tr
    te_sorted = np.sort(T[te].astype(float))
    tr_idx = np.flatnonzero(tr)
    T_tr = T[tr_idx].astype(float)
    pos = np.searchsorted(te_sorted, T_tr)
    dist = np.full(len(T_tr), np.inf)
    right = pos < len(te_sorted)
    dist[right] = np.minimum(dist[right], np.abs(T_tr[right] - te_sorted[pos[right]]))
    left = pos > 0
    dist[left] = np.minimum(dist[left], np.abs(T_tr[left] - te_sorted[pos[left] - 1]))
    keep = np.zeros(len(T), dtype=bool)
    keep[tr_idx[dist >= float(gap_s)]] = True
    return keep


def _score_split(F, y, tr, te, granularity: str) -> dict[str, Any]:
    """Score a held-out mask ``te`` with a model fit on ``tr``."""
    g = normalize_granularity(granularity)
    out: dict[str, Any] = {"n": int(te.sum())}
    if te.sum() < 10 or (g != "continuous" and len(np.unique(y[te])) < 2):
        out["metric"] = None
        out["auc"] = None
        out["note"] = "split too small or single-class"
        return out
    primary, extra = fit_score(F[tr], y[tr], F[te], y[te], granularity=g)
    if g == "continuous":
        out["metric"] = float(primary) if primary == primary else None
        out["metric_name"] = "Spearman"
        out["auc"] = None
    else:
        out["auc"] = float(primary) if primary == primary else None
        out["metric"] = float(extra) if extra == extra else None
        out["metric_name"] = "macroF1"
    return out


def _as_episode_key(k) -> tuple[str, int]:
    return (str(k[0]), int(k[1]))


def _elapsed_in_keys(elapsed, t0, spans, keys: set[tuple]) -> np.ndarray:
    """True where elapsed seconds fall inside one of ``keys`` episode spans."""
    elapsed = np.asarray(elapsed, dtype=float)
    abs_t = pd.to_datetime(t0) + pd.to_timedelta(elapsed, unit="s")
    mask = np.zeros(len(elapsed), dtype=bool)
    keys_n = {_as_episode_key(k) for k in keys}
    for key, lo, hi in spans:
        if _as_episode_key(key) in keys_n:
            mask |= (abs_t >= lo) & (abs_t <= hi)
    return mask


def soft_weight_from_cv(metric: float | None, granularity: str) -> float:
    """Map a decoder-train CV score onto a [0, 1] RL neural weight."""
    if metric is None or not np.isfinite(metric):
        return 1.0
    g = normalize_granularity(granularity)
    if g == "continuous":
        return float(np.clip(metric, 0.0, 1.0))
    if g == "discrete":
        chance = 1.0 / 3.0
        return float(np.clip((float(metric) - chance) / (1.0 - chance), 0.0, 1.0))
    return float(np.clip((float(metric) - 0.5) / 0.5, 0.0, 1.0))


DEFAULT_LAG_CANDIDATES = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)


def prepare_subject_eval_arrays(
    pid,
    conditions: list[str],
    processed_dir: str,
    labeled_dir: str,
    task_df: pd.DataFrame,
    decoder_keys: set[tuple],
    agent_keys: set[tuple],
    *,
    feedback_keys: set[tuple] | None = None,
    granularity: str = "binary",
    window_s: float = 8.0,
    step_s: float = 1.0,
    embargo_s: float = 4.0,
    rate_hz: float = 5.2,
    temporal_shift: float = 0.0,
    channels: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, Any] | None, dict]:
    """Build window features and train/selection/feedback masks for one subject.

    Returns ``(arrays, error_report)``. On success ``arrays`` has keys
    ``F, y, T, tr, is_sel, is_fb, is_dec, med, mad, gap, granularity``.
    """
    channels = channels or CHANNELS_DSI
    pairs = pairs or PAIRS_DSI
    g = normalize_granularity(granularity)
    pid = pid_key(pid)
    gap = float(window_s) + float(embargo_s)

    win = dict(
        granularity=g,
        window_s=window_s,
        step_s=step_s,
        rate=rate_hz,
        ambig_lo=0.25,
        ambig_hi=0.75,
        min_majority=0.5,
        min_windows=20,
        min_per_class=8,
        min_std=1e-6,
        temporal_shift=float(temporal_shift),
    )

    spans = _episode_spans(task_df, pid)
    if not spans:
        return None, {"error": "no episode spans"}

    F_all, y_all, T_all, T_abs_all = [], [], [], []
    ep_idx_all = []
    Zu_pool = []
    loaded = []
    skip_reasons: list[str] = []
    decoder_keys_n = {_as_episode_key(k) for k in decoder_keys}

    for cond in conditions:
        raw, reason = load_aligned(
            pid,
            cond,
            processed_dir,
            labeled_dir,
            channels=channels,
            granularity=g,
            robust_scale=False,
            canonicalize_continuous=False,
            return_reason=True,
        )
        if raw is None:
            skip_reasons.append(f"{cond}: {reason}")
            continue
        ts, X, tl, y = raw
        from pathlib import Path
        from src.eval.data import _resolve_data_file

        sp = _resolve_data_file(Path(processed_dir), pid, cond, "processed")
        lp = _resolve_data_file(Path(labeled_dir), pid, cond, "labeled")
        if sp is None:
            skip_reasons.append(f"{cond}: processed file vanished after load")
            continue
        s = pd.read_csv(sp)
        s["time"] = pd.to_datetime(s["time"], utc=True)
        t0 = s["time"].iloc[0]

        train_sig = _elapsed_in_keys(ts, t0, spans, decoder_keys_n)
        if int(train_sig.sum()) < 10:
            skip_reasons.append(f"{cond}: too few decoder-train samples for scaling")
            continue
        Zu_pool.append(X[train_sig])

        if g == "continuous":
            lab = pd.read_csv(lp, index_col=0) if lp is not None else None
            actions = optimal = binary = None
            fit_mask = _elapsed_in_keys(tl, t0, spans, decoder_keys_n)
            if lab is not None:
                lab = lab.copy()
                lab["time"] = pd.to_datetime(lab["time"], utc=True)
                lab = lab.sort_values("time").reset_index(drop=True)
                lab["el"] = (lab["time"] - t0).dt.total_seconds()
                lab = lab[(lab["el"] >= float(np.min(ts))) & (lab["el"] <= float(np.max(ts)))]
                raw_y = pd.to_numeric(lab["continuous_optimal"], errors="coerce").to_numpy(float)
                keep = np.isfinite(raw_y)
                lab = lab.loc[keep].reset_index(drop=True)
                if len(lab) == len(y):
                    actions = lab["actions"].to_numpy() if "actions" in lab.columns else None
                    optimal = (
                        lab["optimal_actions"].to_numpy() if "optimal_actions" in lab.columns else None
                    )
                    binary = lab["binary_optimal"].to_numpy() if "binary_optimal" in lab.columns else None
            from src.neural.continuous_labels import to_canonical_continuous_error

            y = to_canonical_continuous_error(
                y,
                actions=actions,
                optimal_actions=optimal,
                binary=binary,
                fit_mask=fit_mask,
            )
            ok = np.isfinite(y)
            y = y[ok]
            tl = np.asarray(tl, dtype=float)[ok]

        loaded.append((cond, ts, X, tl, y, t0))

    if not loaded or not Zu_pool:
        detail = "; ".join(skip_reasons) if skip_reasons else "unknown"
        return None, {
            "error": "no windows",
            "detail": detail,
            "processed_dir": str(processed_dir),
            "labeled_dir": str(labeled_dir),
            "conditions": list(conditions),
            "pid": pid,
        }

    med_ref, mad_ref = _robust_stats(np.vstack(Zu_pool))
    for cond, ts, X, tl, y, t0 in loaded:
        Z = np.clip((X - med_ref) / mad_ref, -10.0, 10.0)
        built = build_windows(ts, Z, tl, y, channels=channels, pairs=pairs, **win)
        if built is None:
            skip_reasons.append(
                f"{cond}: build_windows returned None "
                f"(need >= {win['min_windows']} windows / >= {win['min_per_class']} per class)"
            )
            continue
        F, yw, Tw = built
        assign = _assign_windows_to_episodes(Tw, t0, spans)
        abs_t = pd.to_datetime(t0) + pd.to_timedelta(Tw, unit="s")
        F_all.append(F)
        y_all.append(yw)
        T_all.append(Tw)
        T_abs_all.append(np.asarray(abs_t.asi8, dtype=np.float64) / 1e9)
        ep_idx_all.append(assign)

    if not F_all:
        detail = "; ".join(skip_reasons) if skip_reasons else "unknown"
        return None, {
            "error": "no windows",
            "detail": detail,
            "processed_dir": str(processed_dir),
            "labeled_dir": str(labeled_dir),
            "conditions": list(conditions),
            "pid": pid,
        }
    F = np.vstack(F_all)
    y = np.concatenate(y_all)
    T = np.concatenate(T_all)
    T_abs = np.concatenate(T_abs_all)
    ep_i = np.concatenate(ep_idx_all)

    span_keys = [sp[0] for sp in spans]
    decoder_keys_n = {_as_episode_key(k) for k in decoder_keys}
    agent_keys_n = {_as_episode_key(k) for k in agent_keys}
    feedback_keys_n = {_as_episode_key(k) for k in (feedback_keys or set())}

    is_dec = np.zeros(len(y), dtype=bool)
    is_sel = np.zeros(len(y), dtype=bool)
    is_fb = np.zeros(len(y), dtype=bool)
    for i, si in enumerate(ep_i):
        if si < 0:
            continue
        key = _as_episode_key(span_keys[si])
        if key in decoder_keys_n:
            is_dec[i] = True
        if key in agent_keys_n:
            is_sel[i] = True
        if key in feedback_keys_n:
            is_fb[i] = True

    holdout = is_sel | is_fb
    # Absolute time: elapsed T restarts in each condition recording.
    tr = is_dec & _embargo_train_mask(T_abs, holdout, gap) if holdout.any() else is_dec

    if tr.sum() < 15:
        return None, {"error": f"too few train windows after embargo ({tr.sum()})"}
    if g != "continuous" and len(np.unique(y[tr])) < 2:
        return None, {"error": "train windows lack both classes"}

    return {
        "F": F,
        "y": y,
        "T": T,
        "T_abs": T_abs,
        "ep_i": ep_i,
        "span_keys": span_keys,
        "tr": tr,
        "is_sel": is_sel,
        "is_fb": is_fb,
        "is_dec": is_dec,
        "med": med_ref,
        "mad": mad_ref,
        "gap": gap,
        "granularity": g,
        "channels": list(channels),
        "pairs": list(pairs),
        "window_s": float(window_s),
        "temporal_shift": float(temporal_shift),
    }, {}


def _cv_time(arrays: dict[str, Any]) -> np.ndarray:
    """Absolute window times when available; elapsed T otherwise."""
    if "T_abs" in arrays:
        return np.asarray(arrays["T_abs"], dtype=float)
    return np.asarray(arrays["T"], dtype=float)


def _score_mask_cv(
    arrays: dict[str, Any],
    mask: np.ndarray,
    *,
    n_folds: int,
    window_s: float,
    embargo_s: float,
):
    """Purged CV on ``mask`` windows, sorted by absolute time."""
    mask = np.asarray(mask, dtype=bool)
    if int(mask.sum()) < 16:
        return None
    T = _cv_time(arrays)
    idx = np.flatnonzero(mask)
    idx = idx[np.argsort(T[idx], kind="mergesort")]
    n_eff = max(2, min(int(n_folds), max(2, int(mask.sum()) // 8)))
    metric, *_ = purged_oof(
        arrays["F"][idx],
        arrays["y"][idx],
        T[idx],
        n_folds=int(n_eff),
        window_s=float(window_s),
        embargo_s=float(embargo_s),
        granularity=arrays["granularity"],
    )
    if metric is None or not np.isfinite(metric):
        return None
    return float(metric)


def train_cv_metric(arrays: dict[str, Any], *, n_folds: int, window_s: float, embargo_s: float):
    """Purged CV score on embargoed decoder-train windows only."""
    mask = np.asarray(arrays.get("tr", arrays["is_dec"]), dtype=bool)
    return _score_mask_cv(
        arrays, mask, n_folds=n_folds, window_s=window_s, embargo_s=embargo_s
    )


def _candidate_lags(default_shift: float, lag_candidates) -> list[float]:
    lags = [float(v) for v in (lag_candidates or DEFAULT_LAG_CANDIDATES)]
    if float(default_shift) not in lags:
        lags.append(float(default_shift))
    return lags


def _prepare_lag_arrays(
    pid,
    conditions,
    processed_dir,
    labeled_dir,
    task_df,
    decoder_keys,
    agent_keys,
    lags: list[float],
    *,
    granularity: str,
    window_s: float,
    step_s: float,
    embargo_s: float,
    rate_hz: float,
    channels,
    pairs,
) -> tuple[dict[float, dict[str, Any]], dict[float, dict], dict]:
    prepared: dict[float, dict[str, Any]] = {}
    errors: dict[float, dict] = {}
    last_err: dict = {"error": "no lag candidate produced train windows"}
    for lag in lags:
        arrays, err = prepare_subject_eval_arrays(
            pid,
            conditions,
            processed_dir,
            labeled_dir,
            task_df,
            decoder_keys,
            agent_keys,
            granularity=granularity,
            window_s=window_s,
            step_s=step_s,
            embargo_s=embargo_s,
            rate_hz=rate_hz,
            temporal_shift=float(lag),
            channels=channels,
            pairs=pairs,
        )
        if arrays is None:
            last_err = err if isinstance(err, dict) else {"error": str(err)}
            errors[float(lag)] = last_err
            continue
        prepared[float(lag)] = arrays
    return prepared, errors, last_err


def _window_episode_keys(arrays: dict[str, Any]) -> np.ndarray:
    span_keys = list(arrays.get("span_keys") or [])
    ep_i = np.asarray(arrays.get("ep_i", np.full(len(arrays["y"]), -1)), dtype=int)
    keys = np.empty(len(ep_i), dtype=object)
    for i, si in enumerate(ep_i):
        if si < 0 or si >= len(span_keys):
            keys[i] = None
        else:
            keys[i] = _as_episode_key(span_keys[si])
    return keys


def _decoder_episode_order(arrays: dict[str, Any], decoder_keys: set[tuple]) -> list[tuple]:
    """Decoder-train episode keys in absolute start-time order."""
    keys_n = {_as_episode_key(k) for k in decoder_keys}
    ep_keys = _window_episode_keys(arrays)
    T = _cv_time(arrays)
    starts: dict[tuple, float] = {}
    for key, t in zip(ep_keys, T):
        if key is None or key not in keys_n:
            continue
        prev = starts.get(key)
        if prev is None or float(t) < prev:
            starts[key] = float(t)
    return [k for k, _ in sorted(starts.items(), key=lambda kv: kv[1])]


def _episode_window_counts(arrays: dict[str, Any], keys: list[tuple]) -> list[int]:
    ep_keys = _window_episode_keys(arrays)
    is_dec = np.asarray(arrays["is_dec"], dtype=bool)
    counts = []
    for key in keys:
        n = 0
        for i, ep in enumerate(ep_keys):
            if is_dec[i] and ep == key:
                n += 1
        counts.append(n)
    return counts


def _episode_folds(
    keys: list[tuple],
    n_folds: int,
    *,
    window_counts: list[int] | None = None,
    min_windows: int = 12,
) -> list[list[tuple]]:
    """Contiguous episode folds with roughly equal decoder-train window counts."""
    n = len(keys)
    if n == 0:
        return []
    counts = list(window_counts) if window_counts is not None else [1] * n
    if len(counts) != n:
        counts = [1] * n
    counts = [max(int(c), 0) for c in counts]
    total = int(sum(counts))
    if n == 1:
        return [list(keys)]
    min_windows = max(1, int(min_windows))
    n_eff = max(2, min(int(n_folds), n, max(2, total // max(min_windows, 1) if total else 2)))
    if total and total < 50:
        n_eff = 2
    elif total and total < 200:
        n_eff = min(n_eff, 4)
    target = (total / n_eff) if total else 1.0
    folds: list[list[tuple]] = []
    start = 0
    cum = 0
    fold_idx = 1
    for i, c in enumerate(counts):
        cum += c
        remaining_eps = n - i - 1
        remaining_folds = n_eff - fold_idx
        if (
            fold_idx < n_eff
            and cum >= fold_idx * target
            and remaining_eps >= remaining_folds
            and (i + 1) > start
        ):
            folds.append(list(keys[start : i + 1]))
            start = i + 1
            fold_idx += 1
    if start < n:
        folds.append(list(keys[start:]))
    lookup = {k: c for k, c in zip(keys, counts)}
    merged: list[list[tuple]] = []
    for fold in folds:
        nwin = sum(lookup.get(k, 0) for k in fold)
        if merged and nwin < int(min_windows):
            merged[-1].extend(fold)
        else:
            merged.append(list(fold))
    if len(merged) >= 2 and sum(lookup.get(k, 0) for k in merged[-1]) < int(min_windows):
        merged[-2].extend(merged[-1])
        merged.pop()
    if len(merged) < 2 and n >= 2:
        mid = max(1, n // 2)
        merged = [list(keys[:mid]), list(keys[mid:])]
    return [f for f in merged if f]


def _mask_for_keys(arrays: dict[str, Any], keys: set[tuple], base: np.ndarray) -> np.ndarray:
    ep_keys = _window_episode_keys(arrays)
    wanted = {_as_episode_key(k) for k in keys}
    out = np.zeros(len(base), dtype=bool)
    for i, key in enumerate(ep_keys):
        if base[i] and key in wanted:
            out[i] = True
    return out


def _inner_holdout_metric(
    arrays: dict[str, Any],
    mask: np.ndarray,
    *,
    window_s: float,
    embargo_s: float,
) -> float | None:
    """Single purged split used when inner CV cannot run on a small window pool."""
    mask = np.asarray(mask, dtype=bool)
    if int(mask.sum()) < 12:
        return None
    T = _cv_time(arrays)
    idx = np.flatnonzero(mask)
    idx = idx[np.argsort(T[idx], kind="mergesort")]
    n_te = max(4, int(round(0.3 * len(idx))))
    Tm = T[idx]
    gap = float(window_s) + float(embargo_s)
    g = arrays["granularity"]
    y = arrays["y"][idx]
    F = arrays["F"][idx]
    for tail in (True, False):
        te_local = np.zeros(len(idx), dtype=bool)
        if tail:
            te_local[-n_te:] = True
        else:
            te_local[:n_te] = True
        tr_local = (~te_local) & _embargo_train_mask(Tm, te_local, gap)
        if int(tr_local.sum()) < 8 or int(te_local.sum()) < 4:
            continue
        if g != "continuous" and (len(np.unique(y[tr_local])) < 2 or len(np.unique(y[te_local])) < 2):
            continue
        if g == "continuous" and (np.std(y[tr_local]) == 0 or np.std(y[te_local]) == 0):
            continue
        try:
            primary, extra = fit_score(F[tr_local], y[tr_local], F[te_local], y[te_local], granularity=g)
        except Exception:
            continue
        metric = extra if g == "discrete" else primary
        if metric is None or not np.isfinite(metric):
            continue
        return float(metric)
    return None


def _inner_lag_metric(
    arrays: dict[str, Any],
    mask: np.ndarray,
    *,
    n_folds: int,
    window_s: float,
    embargo_s: float,
) -> float | None:
    metric = _score_mask_cv(
        arrays, mask, n_folds=n_folds, window_s=window_s, embargo_s=embargo_s
    )
    if metric is not None:
        return metric
    return _inner_holdout_metric(
        arrays, mask, window_s=window_s, embargo_s=embargo_s
    )


def _outer_metric(arrays: dict[str, Any], tr: np.ndarray, te: np.ndarray) -> float | None:
    g = arrays["granularity"]
    if int(te.sum()) < 6 or int(tr.sum()) < 10:
        return None
    if g != "continuous" and (len(np.unique(arrays["y"][tr])) < 2 or len(np.unique(arrays["y"][te])) < 2):
        return None
    if g == "continuous" and (np.std(arrays["y"][tr]) == 0 or np.std(arrays["y"][te]) == 0):
        return None
    try:
        primary, extra = fit_score(
            arrays["F"][tr], arrays["y"][tr], arrays["F"][te], arrays["y"][te], granularity=g
        )
    except Exception:
        return None
    # Match purged_oof: binary AUC, discrete macro-F1, continuous Spearman.
    if g == "discrete":
        metric = extra
    else:
        metric = primary
    if metric is None or not np.isfinite(metric):
        return None
    return float(metric)


def choose_lag_by_train_cv(
    pid,
    conditions: list[str],
    processed_dir: str,
    labeled_dir: str,
    task_df: pd.DataFrame,
    decoder_keys: set[tuple],
    agent_keys: set[tuple],
    *,
    granularity: str = "binary",
    window_s: float = 8.0,
    step_s: float = 1.0,
    embargo_s: float = 4.0,
    rate_hz: float = 5.2,
    default_shift: float = 0.0,
    channels: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    n_folds: int = 8,
    lag_candidates: list[float] | tuple[float, ...] | None = None,
) -> tuple[float | None, float | None, dict]:
    """Pick hemodynamic lag by purged CV on embargoed decoder-train windows."""
    lags = _candidate_lags(default_shift, lag_candidates)
    prepared, errors, last_err = _prepare_lag_arrays(
        pid,
        conditions,
        processed_dir,
        labeled_dir,
        task_df,
        decoder_keys,
        agent_keys,
        lags,
        granularity=granularity,
        window_s=window_s,
        step_s=step_s,
        embargo_s=embargo_s,
        rate_hz=rate_hz,
        channels=channels,
        pairs=pairs,
    )
    best_lag = None
    best_metric = None
    details = []
    for lag in lags:
        arrays = prepared.get(float(lag))
        if arrays is None:
            err = errors.get(float(lag), last_err)
            details.append({"lag": float(lag), "metric": None, "error": err.get("error")})
            continue
        metric = train_cv_metric(
            arrays, n_folds=n_folds, window_s=window_s, embargo_s=embargo_s
        )
        details.append({"lag": float(lag), "metric": metric})
        if metric is None:
            continue
        if best_metric is None or metric > best_metric:
            best_metric = metric
            best_lag = float(lag)
    if best_lag is None:
        # Fall back to the configured lag if CV cannot score, as long as windows exist.
        if float(default_shift) not in prepared:
            arrays, err = prepare_subject_eval_arrays(
                pid,
                conditions,
                processed_dir,
                labeled_dir,
                task_df,
                decoder_keys,
                agent_keys,
                granularity=granularity,
                window_s=window_s,
                step_s=step_s,
                embargo_s=embargo_s,
                rate_hz=rate_hz,
                temporal_shift=float(default_shift),
                channels=channels,
                pairs=pairs,
            )
            if arrays is None:
                return None, None, err if isinstance(err, dict) else last_err
        return float(default_shift), None, {"lag_cv": details, "fallback_lag": float(default_shift)}
    return best_lag, best_metric, {"lag_cv": details}


def nested_lag_cv_metric(
    pid,
    conditions: list[str],
    processed_dir: str,
    labeled_dir: str,
    task_df: pd.DataFrame,
    decoder_keys: set[tuple],
    agent_keys: set[tuple],
    *,
    granularity: str = "binary",
    window_s: float = 8.0,
    step_s: float = 1.0,
    embargo_s: float = 4.0,
    rate_hz: float = 5.2,
    default_shift: float = 0.0,
    channels: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    n_folds: int = 8,
    lag_candidates: list[float] | tuple[float, ...] | None = None,
) -> tuple[float | None, dict]:
    """Nested purged CV of the lag-selection procedure on decoder-train episodes.

    Outer folds hold out contiguous decoder-train episodes. Inner CV on the
    remaining decoder-train windows chooses the lag. The outer-fold score uses
    that inner-selected lag and never looks at RL-holdout episodes.
    """
    lags = _candidate_lags(default_shift, lag_candidates)
    prepared, errors, last_err = _prepare_lag_arrays(
        pid,
        conditions,
        processed_dir,
        labeled_dir,
        task_df,
        decoder_keys,
        agent_keys,
        lags,
        granularity=granularity,
        window_s=window_s,
        step_s=step_s,
        embargo_s=embargo_s,
        rate_hz=rate_hz,
        channels=channels,
        pairs=pairs,
    )
    if not prepared:
        return None, last_err if isinstance(last_err, dict) else {"error": "nested CV: no lag windows"}

    ref = prepared.get(float(default_shift)) or next(iter(prepared.values()))
    ordered = _decoder_episode_order(ref, decoder_keys)
    window_counts = _episode_window_counts(ref, ordered)
    folds = _episode_folds(
        ordered,
        n_folds,
        window_counts=window_counts,
        min_windows=8,
    )
    if len(folds) < 2:
        return None, {"error": "nested CV needs at least 2 decoder-train episode folds", "n_episodes": len(ordered)}

    gap = float(window_s) + float(embargo_s)
    fold_rows = []
    fold_metrics = []
    decoder_key_set = {_as_episode_key(k) for k in decoder_keys}

    for fold_i, test_keys in enumerate(folds):
        test_set = {_as_episode_key(k) for k in test_keys}
        inner_keys = decoder_key_set - test_set
        best_lag = None
        best_inner = None
        inner_details = []
        for lag in lags:
            arrays = prepared.get(float(lag))
            if arrays is None:
                inner_details.append({"lag": float(lag), "metric": None})
                continue
            is_dec = np.asarray(arrays["is_dec"], dtype=bool)
            te = _mask_for_keys(arrays, test_set, is_dec)
            inner_base = _mask_for_keys(arrays, inner_keys, is_dec)
            T = _cv_time(arrays)
            inner_mask = inner_base & _embargo_train_mask(T, te, gap) if te.any() else inner_base
            metric = _inner_lag_metric(
                arrays, inner_mask, n_folds=n_folds, window_s=window_s, embargo_s=embargo_s
            )
            inner_details.append({"lag": float(lag), "metric": metric})
            if metric is None:
                continue
            if best_inner is None or metric > best_inner:
                best_inner = metric
                best_lag = float(lag)
        if best_lag is None:
            fold_rows.append({"fold": fold_i, "lag": None, "metric": None, "inner": inner_details})
            continue
        arrays = prepared[best_lag]
        is_dec = np.asarray(arrays["is_dec"], dtype=bool)
        te = _mask_for_keys(arrays, test_set, is_dec)
        tr = _mask_for_keys(arrays, inner_keys, is_dec)
        T = _cv_time(arrays)
        if te.any():
            tr = tr & _embargo_train_mask(T, te, gap)
        metric = _outer_metric(arrays, tr, te)
        fold_rows.append(
            {
                "fold": fold_i,
                "lag": best_lag,
                "inner_metric": best_inner,
                "metric": metric,
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
                "inner": inner_details,
            }
        )
        if metric is not None:
            fold_metrics.append(metric)

    if not fold_metrics:
        return None, {"error": "nested CV produced no scored outer folds", "nested_cv": fold_rows}
    return float(np.mean(fold_metrics)), {
        "nested_cv": fold_rows,
        "n_outer_folds": len(folds),
        "n_outer_scored": len(fold_metrics),
        "nested_metric": float(np.mean(fold_metrics)),
    }


def train_subject_eval_decoder(
    pid,
    conditions: list[str],
    processed_dir: str,
    labeled_dir: str,
    task_df: pd.DataFrame,
    decoder_keys: set[tuple],
    agent_keys: set[tuple],
    *,
    feedback_keys: set[tuple] | None = None,
    granularity: str = "binary",
    window_s: float = 8.0,
    step_s: float = 1.0,
    embargo_s: float = 4.0,
    rate_hz: float = 5.2,
    temporal_shift: float = 0.0,
    channels: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    seed: int = 0,
    n_folds: int = 8,
    lag_candidates: list[float] | tuple[float, ...] | None = None,
    select_lag: bool = True,
) -> tuple[RobustWindowDecoder | None, dict]:
    """Fit one subject decoder on decoder-episode windows; score holdout split(s).

    Embargo drops train windows within ``window_s + embargo_s`` seconds of any
    holdout window (same units as eval purged CV).

    ``temporal_shift`` is the hemodynamic lag (seconds): brain at ``t`` trains
    against the label from ``t - temporal_shift``.

    When ``feedback_keys`` is set (three-way split), ``agent_keys`` is the
    *selection* split used for the pass/fail threshold, and ``feedback_keys``
    is scored separately and never used for selection.
    """
    cv_metric = None
    lag_selection_cv = None
    lag_report: dict = {}
    nested_report: dict = {}
    if select_lag:
        temporal_shift, lag_selection_cv, lag_report = choose_lag_by_train_cv(
            pid,
            conditions,
            processed_dir,
            labeled_dir,
            task_df,
            decoder_keys,
            agent_keys,
            granularity=granularity,
            window_s=window_s,
            step_s=step_s,
            embargo_s=embargo_s,
            rate_hz=rate_hz,
            default_shift=temporal_shift,
            channels=channels,
            pairs=pairs,
            n_folds=n_folds,
            lag_candidates=lag_candidates,
        )
        if temporal_shift is None:
            return None, lag_report
        cv_metric, nested_report = nested_lag_cv_metric(
            pid,
            conditions,
            processed_dir,
            labeled_dir,
            task_df,
            decoder_keys,
            agent_keys,
            granularity=granularity,
            window_s=window_s,
            step_s=step_s,
            embargo_s=embargo_s,
            rate_hz=rate_hz,
            default_shift=temporal_shift,
            channels=channels,
            pairs=pairs,
            n_folds=n_folds,
            lag_candidates=lag_candidates,
        )

    arrays, err = prepare_subject_eval_arrays(
        pid,
        conditions,
        processed_dir,
        labeled_dir,
        task_df,
        decoder_keys,
        agent_keys,
        feedback_keys=feedback_keys,
        granularity=granularity,
        window_s=window_s,
        step_s=step_s,
        embargo_s=embargo_s,
        rate_hz=rate_hz,
        temporal_shift=temporal_shift,
        channels=channels,
        pairs=pairs,
    )
    if arrays is None:
        return None, err
    cv_source = "nested" if select_lag else "fixed_lag"
    if cv_metric is None:
        cv_metric = train_cv_metric(
            arrays,
            n_folds=n_folds,
            window_s=window_s,
            embargo_s=embargo_s,
        )
        if select_lag:
            cv_source = "selected_lag_fallback"

    F, y, tr, is_sel, is_fb = (
        arrays["F"],
        arrays["y"],
        arrays["tr"],
        arrays["is_sel"],
        arrays["is_fb"],
    )
    g = arrays["granularity"]

    model = make_model(g)
    model.fit(F[tr], y[tr])

    # Selection (= agent_keys) is the gate used for pass/fail when feedback_keys
    # is provided; otherwise it remains the sole holdout (legacy two-way split).
    sel = _score_split(F, y, tr, is_sel, g)
    report: dict[str, Any] = {
        "n_train": int(tr.sum()),
        "n_holdout": int(is_sel.sum()),
        "n_embargo_dropped": int(arrays["is_dec"].sum() - tr.sum()),
        "gap_s": arrays["gap"],
        "temporal_shift": arrays["temporal_shift"],
        "window_s": arrays["window_s"],
        "holdout_metric": sel.get("metric"),
        "metric_name": sel.get("metric_name"),
        "selection_metric": sel.get("metric"),
        "selection_auc": sel.get("auc"),
        "n_selection": sel.get("n"),
        "cv_metric": cv_metric,
        "lag_selection_cv": lag_selection_cv,
        "soft_weight": soft_weight_from_cv(cv_metric, g),
        "lag_selected": float(temporal_shift),
        "cv_source": cv_source,
    }
    if lag_report:
        report["lag_cv"] = lag_report.get("lag_cv")
        if lag_report.get("fallback_lag") is not None:
            report["fallback_lag"] = lag_report.get("fallback_lag")
    if nested_report:
        report["nested_cv"] = nested_report.get("nested_cv")
        report["n_outer_folds"] = nested_report.get("n_outer_folds")
        report["n_outer_scored"] = nested_report.get("n_outer_scored")
        if nested_report.get("error"):
            report["nested_cv_error"] = nested_report.get("error")
    if g == "continuous":
        report["holdout_f1"] = None
        report["holdout_auc"] = None
    else:
        report["holdout_f1"] = sel.get("metric")
        report["holdout_auc"] = sel.get("auc")
    if sel.get("note"):
        report["note"] = sel["note"]

    if feedback_keys is not None:
        fb = _score_split(F, y, tr, is_fb, g)
        report["n_feedback"] = fb.get("n")
        report["feedback_metric"] = fb.get("metric")
        report["feedback_auc"] = fb.get("auc")
        if fb.get("note"):
            report["feedback_note"] = fb["note"]

    holdout_metric = report.get("holdout_metric")
    dec = RobustWindowDecoder(
        model=model,
        med=arrays["med"],
        mad=arrays["mad"],
        channels=list(arrays["channels"]),
        pairs=list(arrays["pairs"]),
        granularity=g,
        holdout_metric=holdout_metric,
        n_train=int(tr.sum()),
        n_holdout=int(is_sel.sum()),
        temporal_shift=float(arrays["temporal_shift"]),
    )
    return dec, report


def _perm_p(real: float | None, nulls: list[float]) -> float | None:
    if real is None or not np.isfinite(real) or not nulls:
        return None
    arr = np.asarray(nulls, dtype=float)
    return float((1.0 + np.sum(arr >= float(real))) / (1.0 + len(arr)))


def permutation_test_splits(
    pid,
    conditions: list[str],
    processed_dir: str,
    labeled_dir: str,
    task_df: pd.DataFrame,
    decoder_keys: set[tuple],
    agent_keys: set[tuple],
    feedback_keys: set[tuple],
    *,
    granularity: str = "binary",
    window_s: float = 8.0,
    step_s: float = 1.0,
    embargo_s: float = 4.0,
    rate_hz: float = 5.2,
    temporal_shift: float = 0.0,
    channels: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    n_perm: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Real selection/feedback metrics + label-shuffle nulls on both holdouts.

    Features and split masks stay fixed; labels are shuffled, the decoder is
    refit on train, and both selection and feedback are rescored. One-sided:

        p = (1 + #{null >= real}) / (1 + n_valid_null)

    Selection p-values are for gating; feedback p-values are report-only and
    must not be used to pick participants.
    """
    arrays, err = prepare_subject_eval_arrays(
        pid,
        conditions,
        processed_dir,
        labeled_dir,
        task_df,
        decoder_keys,
        agent_keys,
        feedback_keys=feedback_keys,
        granularity=granularity,
        window_s=window_s,
        step_s=step_s,
        embargo_s=embargo_s,
        rate_hz=rate_hz,
        temporal_shift=temporal_shift,
        channels=channels,
        pairs=pairs,
    )
    if arrays is None:
        out = dict(err)
        out["error"] = err.get("error", "prepare failed")
        return out

    F, y, tr, is_sel, is_fb = (
        arrays["F"],
        arrays["y"],
        arrays["tr"],
        arrays["is_sel"],
        arrays["is_fb"],
    )
    g = arrays["granularity"]

    sel = _score_split(F, y, tr, is_sel, g)
    fb = _score_split(F, y, tr, is_fb, g)
    real_sel = sel.get("metric")
    real_fb = fb.get("metric")

    rng = np.random.default_rng(seed)
    null_sel: list[float] = []
    null_fb: list[float] = []
    n_skipped = 0
    for _ in range(int(n_perm)):
        y_perm = rng.permutation(y)
        if g != "continuous" and len(np.unique(y_perm[tr])) < 2:
            n_skipped += 1
            continue
        m_sel = None
        m_fb = None
        if is_sel.any() and (
            g == "continuous" or len(np.unique(y_perm[is_sel])) >= 2
        ):
            m_sel = _score_split(F, y_perm, tr, is_sel, g).get("metric")
        if is_fb.any() and (
            g == "continuous" or len(np.unique(y_perm[is_fb])) >= 2
        ):
            m_fb = _score_split(F, y_perm, tr, is_fb, g).get("metric")
        if m_sel is not None and np.isfinite(m_sel):
            null_sel.append(float(m_sel))
        if m_fb is not None and np.isfinite(m_fb):
            null_fb.append(float(m_fb))
        if (m_sel is None or not np.isfinite(m_sel)) and (
            m_fb is None or not np.isfinite(m_fb)
        ):
            n_skipped += 1

    p_sel = _perm_p(real_sel, null_sel)
    p_fb = _perm_p(real_fb, null_fb)
    sel_arr = np.asarray(null_sel, dtype=float) if null_sel else np.asarray([], dtype=float)
    fb_arr = np.asarray(null_fb, dtype=float) if null_fb else np.asarray([], dtype=float)

    return {
        "n_train": int(tr.sum()),
        "n_selection": int(is_sel.sum()),
        "n_feedback": int(is_fb.sum()),
        "n_embargo_dropped": int(arrays["is_dec"].sum() - tr.sum()),
        "metric_name": sel.get("metric_name") or fb.get("metric_name"),
        "selection_metric": real_sel,
        "selection_auc": sel.get("auc"),
        "feedback_metric": real_fb,
        "feedback_auc": fb.get("auc"),
        "n_perm": int(n_perm),
        "n_perm_skipped": int(n_skipped),
        "n_perm_valid_selection": int(len(sel_arr)),
        "n_perm_valid_feedback": int(len(fb_arr)),
        "selection_null_mean": float(sel_arr.mean()) if len(sel_arr) else None,
        "selection_null_p95": float(np.percentile(sel_arr, 95)) if len(sel_arr) else None,
        "feedback_null_mean": float(fb_arr.mean()) if len(fb_arr) else None,
        "feedback_null_p95": float(np.percentile(fb_arr, 95)) if len(fb_arr) else None,
        "selection_p_value": p_sel,
        "feedback_p_value": p_fb,
        "selection_above_chance_p05": bool(p_sel is not None and p_sel <= 0.05),
        "feedback_above_chance_p05": bool(p_fb is not None and p_fb <= 0.05),
        # Back-compat aliases (feedback-focused)
        "p_value": p_fb,
        "null_mean": float(fb_arr.mean()) if len(fb_arr) else None,
        "null_p95": float(np.percentile(fb_arr, 95)) if len(fb_arr) else None,
        "above_chance_p05": bool(p_fb is not None and p_fb <= 0.05),
        "gap_s": arrays["gap"],
        "window_s": arrays["window_s"],
        "temporal_shift": arrays["temporal_shift"],
    }


def permutation_test_feedback(*args, **kwargs) -> dict[str, Any]:
    """Alias for ``permutation_test_splits`` (feedback + selection nulls)."""
    return permutation_test_splits(*args, **kwargs)


def benjamini_hochberg(
    p_values: list[float | None] | np.ndarray,
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """BH-FDR adjusted p-values and reject mask (None → not tested).

    Returns ``(p_adj, reject)`` aligned to the input. Missing p-values get
    ``p_adj=nan`` and ``reject=False``.
    """
    p = np.asarray(
        [np.nan if (v is None or not np.isfinite(v)) else float(v) for v in p_values],
        dtype=float,
    )
    n = len(p)
    p_adj = np.full(n, np.nan)
    reject = np.zeros(n, dtype=bool)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return p_adj, reject
    order = np.argsort(p[valid])
    ranked = p[valid][order]
    adj_ranked = np.minimum(1.0, ranked * m / np.arange(1, m + 1))
    # enforce monotonicity from the largest p upward
    for i in range(m - 2, -1, -1):
        adj_ranked[i] = min(adj_ranked[i], adj_ranked[i + 1])
    adj_full = np.empty(m)
    adj_full[order] = adj_ranked
    p_adj[valid] = adj_full
    reject[valid] = adj_full <= float(alpha)
    return p_adj, reject
