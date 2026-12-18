"""A7d decoder: within-subject pooled 14-feat DSI L2-LogReg + 60s causal centering.

Faithfully implements ``A7d_pool_all_14_lr_c60`` from OfflineNeuroML:
  - 4 intensity channels (``DSI_CHANNELS``: L_O_DSI, L_D_DSI, R_O_DSI, R_D_DSI)
  - Per-session median / MAD robust scaling clipped to [-10, 10]
  - 14 window features (``dsi_14``): 4 means + 4 stds + 4 OLS slopes + 2 bilateral sums
  - Within-subject pooling: target condition train split (``StandardScaler`` fit
    strictly on train, ``sample_weight=target_weight`` [default 2.0]) stacked with
    all other conditions from the same participant (each independently
    ``StandardScaler``-fit, ``sample_weight=aux_weight`` [default 1.0])
  - ``LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)``
  - Strictly causal exponential moving average score centering (``tau = 60.0 s``)
    for both holdout scoring and streaming RL inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.eval.channels import CONDS
from src.eval.data import _resolve_data_file, load_aligned, pid_key
from src.eval.features import _map_labels
from src.eval.settings import normalize_granularity
from src.models.eval_compatible import (
    _as_episode_key,
    _assign_windows_to_episodes,
    _embargo_train_mask,
    _episode_spans,
    _robust_stats,
)

DSI_CHANNELS: list[str] = ["L_O_DSI", "L_D_DSI", "R_O_DSI", "R_D_DSI"]
DSI_SUM_PAIRS: list[tuple[str, str]] = [("L_O_DSI", "R_O_DSI"), ("L_D_DSI", "R_D_DSI")]


def _ols_slopes(seg: np.ndarray, tt: np.ndarray) -> np.ndarray:
    """Vectorized OLS slope per channel inside one window."""
    tt_c = tt - tt.mean()
    denom = float(np.sum(tt_c ** 2))
    if denom <= 1e-12:
        return np.zeros(seg.shape[1], dtype=float)
    return ((seg - seg.mean(axis=0, keepdims=True)) * tt_c[:, None]).sum(axis=0) / denom


def featurize_dsi14(
    seg: np.ndarray,
    tt: np.ndarray,
    channels: list[str] | None = None,
    sum_pairs: list[tuple[str, str]] | None = None,
) -> np.ndarray:
    """Extract the 14 ``dsi_14`` features: 4 mean + 4 std + 4 slope + 2 bilateral sums."""
    ch = channels or DSI_CHANNELS
    pairs = sum_pairs if sum_pairs is not None else DSI_SUM_PAIRS
    means = seg.mean(axis=0)
    stds = seg.std(axis=0)
    slopes = _ols_slopes(seg, tt)
    ch_idx = {c: i for i, c in enumerate(ch)}
    sums = np.array(
        [means[ch_idx[a]] + means[ch_idx[b]] for a, b in pairs if a in ch_idx and b in ch_idx],
        dtype=float,
    )
    return np.nan_to_num(np.concatenate([means, stds, slopes, sums]).astype(np.float64))


def causal_ema(x: np.ndarray, times: np.ndarray, tau_s: float) -> np.ndarray:
    """Strictly causal EMA along axis 0 (supports 1D or 2D score arrays)."""
    arr = np.asarray(x, dtype=float)
    if len(arr) == 0:
        return arr.copy()
    out = np.empty_like(arr, dtype=float)
    out[0] = arr[0]
    tau = max(float(tau_s), 1e-3)
    for i in range(1, len(arr)):
        dt = max(float(times[i] - times[i - 1]), 1e-3)
        alpha = 1.0 - np.exp(-dt / tau)
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z_shift, -30.0, 30.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def _timestamp_to_seconds(timestamp) -> float | None:
    if timestamp is None:
        return None
    if isinstance(timestamp, (int, float, np.number)):
        val = float(timestamp)
        return val if np.isfinite(val) else None
    try:
        return float(pd.Timestamp(timestamp).value) * 1e-9
    except Exception:
        return None


def _build_dsi14_windows(
    ts: np.ndarray,
    Z: np.ndarray,
    tl: np.ndarray,
    y: np.ndarray,
    *,
    channels: list[str],
    granularity: str = "binary",
    window_s: float = 8.0,
    step_s: float = 1.0,
    rate: float = 5.2,
    ambig_lo: float = 0.25,
    ambig_hi: float = 0.75,
    min_majority: float = 0.5,
    min_windows: int = 20,
    min_per_class: int = 3,
    temporal_shift: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build sliding-window ``dsi_14`` features, labels, and event-aligned timestamps."""
    g = normalize_granularity(granularity)
    if g == "continuous":
        raise ValueError("A7dDecoder only supports binary or discrete/ternary granularity.")
    w = int(round(float(window_s) * float(rate)))
    st = max(int(round(float(step_s) * float(rate))), 1)
    shift = float(temporal_shift)
    yi = _map_labels(ts - shift, tl, y, continuous=False)

    F, L, T = [], [], []
    for s0 in range(0, len(Z) - w + 1, st):
        seg = Z[s0 : s0 + w]
        tt = ts[s0 : s0 + w] - ts[s0]
        labs = yi[s0 : s0 + w]

        if g == "discrete":
            vals, counts = np.unique(np.round(labs).astype(int), return_counts=True)
            maj = vals[np.argmax(counts)]
            if counts.max() / len(labs) < min_majority:
                continue
            lab = int(maj)
        else:  # binary
            m = float(labs.mean())
            if ambig_lo < m < ambig_hi:
                continue
            lab = int(m >= 0.5)

        F.append(featurize_dsi14(seg, tt, channels=channels))
        L.append(lab)
        T.append(float(ts[s0]) - shift)

    if len(F) < min_windows:
        return None
    y_arr = np.asarray(L, dtype=int)
    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) < 2 or counts.min() < min_per_class:
        return None
    return np.nan_to_num(np.asarray(F, dtype=np.float64)), y_arr, np.asarray(T, dtype=float)


@dataclass
class A7dDecoder:
    """Streaming-capable A7d decoder (14-feat DSI L2-LogReg + causal 60s centering)."""

    model: LogisticRegression
    scaler: StandardScaler
    med: np.ndarray
    mad: np.ndarray
    channels: list[str] = field(default_factory=lambda: list(DSI_CHANNELS))
    granularity: str = "binary"
    center_tau_s: float | None = 60.0
    default_step_s: float = 1.0
    stream_reset_gap_s: float = 120.0
    holdout_metric: float | None = None
    holdout_auc: float | None = None
    n_train: int = 0
    n_holdout: int = 0
    # Strictly causal streaming EMA state
    _ema_state: np.ndarray | None = field(default=None, init=False, repr=False)
    _ema_last_t: float | None = field(default=None, init=False, repr=False)
    _last_query_key: tuple[float | None, tuple[float, ...]] | None = field(
        default=None, init=False, repr=False
    )
    _last_result: tuple[np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False
    )

    def reset_stream(self) -> None:
        """Reset streaming causal EMA state (e.g., at the start of a new session)."""
        self._ema_state = None
        self._ema_last_t = None
        self._last_query_key = None
        self._last_result = None

    def _scale_raw(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.med) / self.mad, -10.0, 10.0)

    def featurize_raw(self, X: np.ndarray, sample_period_s: float = 1.0 / 5.2) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) < 2:
            raise ValueError("raw window must be [T, C] with T>=2")
        C = min(X.shape[1], len(self.channels))
        Z = self._scale_raw(X[:, :C])
        tt = np.arange(len(Z), dtype=float) * float(sample_period_s)
        return featurize_dsi14(Z, tt, channels=self.channels[:C])

    def _step_causal_center(
        self, raw_score: np.ndarray, timestamp=None
    ) -> np.ndarray:
        """Update strictly causal EMA and return centered score vector."""
        if self.center_tau_s is None or float(self.center_tau_s) <= 0.0:
            return raw_score

        t_s = _timestamp_to_seconds(timestamp)
        tau = max(float(self.center_tau_s), 1e-3)

        if self._ema_state is None:
            self._ema_state = raw_score.copy()
            self._ema_last_t = t_s
        else:
            if t_s is not None and self._ema_last_t is not None:
                dt = t_s - self._ema_last_t
                if dt < 0.0 or dt > float(self.stream_reset_gap_s):
                    # New session or backwards jump -> reset causal baseline
                    self._ema_state = raw_score.copy()
                    self._ema_last_t = t_s
                    return raw_score - self._ema_state
                dt = max(dt, 1e-3)
            else:
                dt = max(float(self.default_step_s), 1e-3)
            alpha = 1.0 - np.exp(-dt / tau)
            self._ema_state = alpha * raw_score + (1.0 - alpha) * self._ema_state
            if t_s is not None:
                self._ema_last_t = t_s

        return raw_score - self._ema_state

    def _scores_to_pred_proba(
        self, centered: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        classes = np.asarray(self.model.classes_)
        if len(classes) == 2:
            s = float(np.asarray(centered).ravel()[0])
            p1 = float(_sigmoid(s))
            p0 = 1.0 - p1
            proba = np.array([[p0, p1]], dtype=float)
            pred = np.array([int(classes[1] if s >= 0.0 else classes[0])], dtype=int)
            return pred, proba
        probs = _softmax(np.asarray(centered, dtype=float).ravel())
        pred = np.array([int(classes[int(np.argmax(probs))])], dtype=int)
        return pred, probs[None, :]

    def predict_and_proba_raw(
        self,
        X: np.ndarray,
        sample_period_s: float = 1.0 / 5.2,
        timestamp=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single-step streaming prediction + probability (idempotent per query)."""
        feat = self.featurize_raw(X, sample_period_s=sample_period_s)
        t_s = _timestamp_to_seconds(timestamp)
        q_key = (t_s, tuple(np.round(feat[:4], 6).tolist()))
        if self._last_query_key == q_key and self._last_result is not None:
            return self._last_result

        f_scaled = self.scaler.transform(feat[None, :])
        raw = np.asarray(self.model.decision_function(f_scaled), dtype=float).ravel()
        centered = self._step_causal_center(raw, timestamp=timestamp)
        res = self._scores_to_pred_proba(centered)
        self._last_query_key = q_key
        self._last_result = res
        return res

    def predict_raw(
        self, X: np.ndarray, sample_period_s: float = 1.0 / 5.2, timestamp=None
    ) -> np.ndarray:
        pred, _ = self.predict_and_proba_raw(
            X, sample_period_s=sample_period_s, timestamp=timestamp
        )
        return pred

    def predict_proba_raw(
        self, X: np.ndarray, sample_period_s: float = 1.0 / 5.2, timestamp=None
    ) -> np.ndarray:
        _, proba = self.predict_and_proba_raw(
            X, sample_period_s=sample_period_s, timestamp=timestamp
        )
        return proba

    def predict(self, F: np.ndarray) -> np.ndarray:
        F_scaled = self.scaler.transform(np.asarray(F, dtype=float))
        return self.model.predict(F_scaled)

    def predict_proba(self, F: np.ndarray) -> np.ndarray:
        F_scaled = self.scaler.transform(np.asarray(F, dtype=float))
        return self.model.predict_proba(F_scaled)

    @property
    def classes_(self):
        return getattr(self.model, "classes_", None)


def _score_centered_split(
    scores: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    classes: np.ndarray,
    granularity: str,
) -> dict[str, Any]:
    """Evaluate causally centered scores on a held-out mask."""
    g = normalize_granularity(granularity)
    out: dict[str, Any] = {"n": int(mask.sum()), "metric_name": "macroF1"}
    if mask.sum() < 10 or len(np.unique(y[mask])) < 2:
        out["metric"] = None
        out["auc"] = None
        out["note"] = "split too small or single-class"
        return out

    y_te = y[mask]
    s_te = scores[mask]
    if g == "binary" or len(classes) == 2:
        s1 = s_te.ravel()
        preds = np.where(s1 >= 0.0, int(classes[1]), int(classes[0]))
        out["auc"] = float(roc_auc_score(y_te, s1))
        out["metric"] = float(f1_score(y_te, preds, average="macro", zero_division=0))
        out["single_cls"] = int(len(np.unique(preds)) == 1)
    else:
        preds = classes[np.argmax(s_te, axis=1)]
        out["metric"] = float(f1_score(y_te, preds, average="macro", zero_division=0))
        out["single_cls"] = int(len(np.unique(preds)) == 1)
        try:
            probs = _softmax(s_te)
            out["auc"] = float(
                roc_auc_score(y_te, probs, multi_class="ovr", average="macro")
            )
        except Exception:
            out["auc"] = None
    return out


def train_subject_a7d_decoder(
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
    temporal_shift: float = 5.0,
    channels: list[str] | None = None,
    pool_other_conditions: bool = True,
    target_weight: float = 2.0,
    aux_weight: float = 1.0,
    center_tau_s: float | None = 60.0,
    C: float = 0.1,
    seed: int = 0,
) -> tuple[A7dDecoder | None, dict[str, Any]]:
    """Train one participant's A7d decoder with within-subject pooling and causal centering.

    Follows the exact episode-level train / selection / feedback split and purged
    embargo contract of ``train_subject_eval_decoder`` (zero holdout leakage).
    """
    ch = list(channels or DSI_CHANNELS)
    g = normalize_granularity(granularity)
    if g == "continuous":
        return None, {"error": "A7d decoder supports binary or discrete/ternary granularity"}

    pid_s = pid_key(pid)
    gap = float(window_s) + float(embargo_s)
    spans = _episode_spans(task_df, pid_s)
    if not spans:
        return None, {"error": "no episode spans"}

    F_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    T_chunks: list[np.ndarray] = []
    cond_ids: list[np.ndarray] = []
    ep_idx_chunks: list[np.ndarray] = []
    Zu_pool: list[np.ndarray] = []
    skip_reasons: list[str] = []

    for ci, cond in enumerate(conditions):
        raw, reason = load_aligned(
            pid_s,
            cond,
            processed_dir,
            labeled_dir,
            channels=ch,
            granularity=g,
            robust_scale=True,
            return_reason=True,
        )
        if raw is None:
            skip_reasons.append(f"{cond}: {reason}")
            continue
        ts, Z, tl, y = raw
        sp = _resolve_data_file(Path(processed_dir), pid_s, cond, "processed")
        if sp is None:
            skip_reasons.append(f"{cond}: processed file vanished after load")
            continue
        s = pd.read_csv(sp)
        s["time"] = pd.to_datetime(s["time"], utc=True)
        t0 = s["time"].iloc[0]

        built = _build_dsi14_windows(
            ts,
            Z,
            tl,
            y,
            channels=ch,
            granularity=g,
            window_s=window_s,
            step_s=step_s,
            rate=rate_hz,
            min_windows=20,
            min_per_class=3,
            temporal_shift=temporal_shift,
        )
        if built is None:
            skip_reasons.append(f"{cond}: too few valid windows or single-class")
            continue
        F_c, y_c, T_c = built

        raw_u, _ = load_aligned(
            pid_s,
            cond,
            processed_dir,
            labeled_dir,
            channels=ch,
            granularity=g,
            robust_scale=False,
            return_reason=True,
        )
        if raw_u is not None:
            Zu_pool.append(raw_u[1])

        assign = _assign_windows_to_episodes(T_c, t0, spans)
        F_chunks.append(F_c)
        y_chunks.append(y_c)
        T_chunks.append(T_c)
        cond_ids.append(np.full(len(y_c), ci, dtype=int))
        ep_idx_chunks.append(assign)

    if not F_chunks or not Zu_pool:
        detail = "; ".join(skip_reasons) if skip_reasons else "unknown"
        return None, {
            "error": "no windows",
            "detail": detail,
            "conditions": list(conditions),
            "pid": pid_s,
        }

    med_ref, mad_ref = _robust_stats(np.vstack(Zu_pool))
    F = np.vstack(F_chunks)
    y = np.concatenate(y_chunks)
    T = np.concatenate(T_chunks)
    cid = np.concatenate(cond_ids)
    ep_i = np.concatenate(ep_idx_chunks)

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
    # Apply purged embargo independently per condition stream
    tr = np.zeros(len(y), dtype=bool)
    for ci in np.unique(cid):
        cm = cid == ci
        c_dec = is_dec[cm]
        c_ho = holdout[cm]
        c_tr = c_dec & _embargo_train_mask(T[cm], c_ho, gap) if c_ho.any() else c_dec
        tr[cm] = c_tr

    if tr.sum() < 15:
        return None, {"error": f"too few train windows after embargo ({tr.sum()})"}
    if len(np.unique(y[tr])) < 2:
        return None, {"error": "train windows lack both classes"}

    # Fit target StandardScaler strictly on target training windows (zero holdout leakage)
    target_scaler = StandardScaler().fit(F[tr])
    X_parts = [target_scaler.transform(F[tr])]
    y_parts = [y[tr]]
    w_parts = [np.full(int(tr.sum()), float(target_weight), dtype=float)]

    # Within-subject pooling across all other conditions for this participant
    target_cond_set = {c.upper() for c in conditions}
    aux_conds_used: list[str] = []
    n_aux_windows = 0
    if pool_other_conditions:
        for other_cond in CONDS:
            if other_cond.upper() in target_cond_set:
                continue
            raw_o = load_aligned(
                pid_s,
                other_cond,
                processed_dir,
                labeled_dir,
                channels=ch,
                granularity=g,
                robust_scale=True,
                return_reason=False,
            )
            if raw_o is None:
                continue
            ts_o, Z_o, tl_o, y_o = raw_o
            built_o = _build_dsi14_windows(
                ts_o,
                Z_o,
                tl_o,
                y_o,
                channels=ch,
                granularity=g,
                window_s=window_s,
                step_s=step_s,
                rate=rate_hz,
                min_windows=20,
                min_per_class=3,
                temporal_shift=temporal_shift,
            )
            if built_o is None:
                continue
            F_o, y_o_w, _ = built_o
            # For discrete/ternary, only include auxiliary windows whose classes are in target train
            if g == "discrete":
                valid_cls = set(np.unique(y[tr]).tolist())
                keep_o = np.isin(y_o_w, list(valid_cls))
                if keep_o.sum() < 15 or len(np.unique(y_o_w[keep_o])) < 2:
                    continue
                F_o, y_o_w = F_o[keep_o], y_o_w[keep_o]
            X_parts.append(StandardScaler().fit_transform(F_o))
            y_parts.append(y_o_w)
            w_parts.append(np.full(len(y_o_w), float(aux_weight), dtype=float))
            aux_conds_used.append(other_cond)
            n_aux_windows += int(len(y_o_w))

    X_fit = np.vstack(X_parts)
    y_fit = np.concatenate(y_parts)
    w_fit = np.concatenate(w_parts)

    clf = LogisticRegression(
        C=float(C),
        class_weight="balanced",
        max_iter=1000,
        random_state=int(seed),
    )
    clf.fit(X_fit, y_fit, sample_weight=w_fit)

    # Strictly causal 60s score centering computed independently per target condition stream
    raw_all = np.asarray(clf.decision_function(target_scaler.transform(F)), dtype=float)
    centered_all = raw_all.copy()
    if center_tau_s is not None and float(center_tau_s) > 0.0:
        for ci in np.unique(cid):
            cm = cid == ci
            idx_c = np.flatnonzero(cm)
            order = np.argsort(T[idx_c])
            idx_sorted = idx_c[order]
            s_sorted = raw_all[idx_sorted]
            t_sorted = T[idx_sorted]
            ema_sorted = causal_ema(s_sorted, t_sorted, float(center_tau_s))
            centered_all[idx_sorted] = s_sorted - ema_sorted

    classes = np.asarray(clf.classes_)
    sel = _score_centered_split(centered_all, y, is_sel, classes, g)

    report: dict[str, Any] = {
        "decoder": "A7d_pool_all_14_lr_c60",
        "n_train": int(tr.sum()),
        "n_holdout": int(is_sel.sum()),
        "n_embargo_dropped": int(is_dec.sum() - tr.sum()),
        "n_aux_conditions": int(len(aux_conds_used)),
        "aux_conditions": aux_conds_used,
        "n_aux_windows": int(n_aux_windows),
        "gap_s": gap,
        "temporal_shift": float(temporal_shift),
        "window_s": float(window_s),
        "center_tau_s": float(center_tau_s) if center_tau_s is not None else None,
        "holdout_metric": sel.get("metric"),
        "metric_name": sel.get("metric_name"),
        "selection_metric": sel.get("metric"),
        "selection_auc": sel.get("auc"),
        "n_selection": sel.get("n"),
        "holdout_f1": sel.get("metric"),
        "holdout_auc": sel.get("auc"),
        "single_cls": sel.get("single_cls"),
    }
    if sel.get("note"):
        report["note"] = sel["note"]

    if feedback_keys is not None:
        fb = _score_centered_split(centered_all, y, is_fb, classes, g)
        report["n_feedback"] = fb.get("n")
        report["feedback_metric"] = fb.get("metric")
        report["feedback_auc"] = fb.get("auc")
        if fb.get("note"):
            report["feedback_note"] = fb["note"]

    dec = A7dDecoder(
        model=clf,
        scaler=target_scaler,
        med=med_ref,
        mad=mad_ref,
        channels=ch,
        granularity=g,
        center_tau_s=float(center_tau_s) if center_tau_s is not None else None,
        default_step_s=float(step_s),
        holdout_metric=report.get("holdout_metric"),
        holdout_auc=report.get("holdout_auc"),
        n_train=int(tr.sum()),
        n_holdout=int(is_sel.sum()),
    )
    return dec, report
