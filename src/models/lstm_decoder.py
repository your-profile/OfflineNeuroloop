"""Raw-window LSTM decoder with the same predict_raw API as RobustWindowDecoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score

from src.eval.channels import CHANNELS_8
from src.eval.data import load_aligned
from src.eval.features import _map_labels
from src.eval.settings import normalize_granularity
from src.models.decoder_bank import normalize_pid
from src.models.eval_compatible import (
    _assign_windows_to_episodes,
    _as_episode_key,
    _embargo_train_mask,
    _episode_spans,
)


class SmallLSTM(nn.Module):
    def __init__(self, n_ch: int = 8, hidden: int = 32, n_layers: int = 1, dropout: float = 0.2, n_classes: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_ch,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=0.0 if n_layers == 1 else dropout,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


@dataclass
class RawLSTMDecoder:
    """Sklearn-like wrapper: ``predict_raw`` / ``predict_proba_raw`` on [T, C]."""

    model: SmallLSTM
    channels: list[str]
    window_s: float
    rate_hz: float
    temporal_shift: float = 0.0
    device: torch.device | None = None
    holdout_metric: float | None = None
    n_train: int = 0
    n_holdout: int = 0
    classes_: np.ndarray | None = None

    def __post_init__(self):
        self.device = self.device or torch.device("cpu")
        self.model = self.model.to(self.device)
        self.model.eval()
        if self.classes_ is None:
            self.classes_ = np.asarray([0, 1])

    def _prep(self, X: np.ndarray) -> torch.Tensor:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("raw window must be [T, C]")
        C = min(X.shape[1], len(self.channels))
        T_need = max(2, int(round(self.window_s * self.rate_hz)))
        seg = X[:, :C]
        if len(seg) < T_need:
            pad = np.repeat(seg[:1], T_need - len(seg), axis=0)
            seg = np.concatenate([pad, seg], axis=0)
        elif len(seg) > T_need:
            seg = seg[-T_need:]
        return torch.tensor(seg[None, ...], dtype=torch.float32, device=self.device)

    def predict_raw(self, X: np.ndarray, sample_period_s: float = 1.0 / 5.2):
        with torch.no_grad():
            logits = self.model(self._prep(X))
            pred = int(logits.argmax(1).item())
        return np.asarray([pred])

    def predict_proba_raw(self, X: np.ndarray, sample_period_s: float = 1.0 / 5.2):
        with torch.no_grad():
            logits = self.model(self._prep(X))
            proba = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return np.asarray([proba])

    def predict(self, F):
        raise AttributeError("RawLSTMDecoder expects predict_raw on [T,C], not feature rows")

    def predict_proba(self, F):
        raise AttributeError("RawLSTMDecoder expects predict_proba_raw on [T,C], not feature rows")


def build_raw_sequences(
    ts,
    Z,
    tl,
    y,
    *,
    window_s: float,
    step_s: float,
    rate: float,
    temporal_shift: float = 0.0,
    granularity: str = "binary",
    ambig_lo: float = 0.25,
    ambig_hi: float = 0.75,
    min_majority: float = 0.5,
    min_windows: int = 20,
    min_per_class: int = 8,
):
    g = normalize_granularity(granularity)
    if g == "continuous":
        raise ValueError("RawLSTMDecoder supports binary or discrete/ternary granularity.")
    w = int(round(window_s * rate))
    st = max(int(round(step_s * rate)), 1)
    shift = float(temporal_shift)
    yi = _map_labels(ts - shift, tl, y, continuous=False)
    n = min(len(Z), len(ts), len(yi))
    X, L, T = [], [], []
    for s0 in range(0, n - w + 1, st):
        labs = yi[s0 : s0 + w]
        if g == "discrete":
            vals, counts = np.unique(np.round(labs).astype(int), return_counts=True)
            maj = int(vals[np.argmax(counts)])
            if counts.max() / len(labs) < min_majority:
                continue
            lab = maj
        else:
            m = float(labs.mean())
            if ambig_lo < m < ambig_hi:
                continue
            lab = int(m >= 0.5)
        X.append(np.ascontiguousarray(Z[s0 : s0 + w], dtype=np.float32))
        L.append(lab)
        T.append(float(ts[s0]) - shift)
    if len(X) < min_windows:
        return None
    y_arr = np.asarray(L)
    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) < 2 or counts.min() < min_per_class:
        return None
    return np.stack(X, axis=0), y_arr, np.asarray(T)


def _prepare_raw_arrays(
    pid,
    conditions: list[str],
    processed_dir: str,
    labeled_dir: str,
    task_df: pd.DataFrame,
    decoder_keys: set[tuple],
    agent_keys: set[tuple],
    *,
    feedback_keys: set[tuple] | None = None,
    window_s: float = 5.0,
    step_s: float = 0.5,
    embargo_s: float = 5.0,
    rate_hz: float = 5.2,
    temporal_shift: float = 0.0,
    channels: list[str] | None = None,
    granularity: str = "binary",
):
    channels = channels or list(CHANNELS_8)
    pid = normalize_pid(pid)
    g = normalize_granularity(granularity)
    gap = float(window_s) + float(embargo_s)
    spans = _episode_spans(task_df, pid)
    if not spans:
        return None, {"error": "no episode spans"}

    X_all, y_all, T_all, ep_all = [], [], [], []
    for cond in conditions:
        raw, reason = load_aligned(
            pid,
            cond,
            processed_dir,
            labeled_dir,
            channels=channels,
            granularity=g,
            robust_scale=True,
            return_reason=True,
        )
        if raw is None:
            continue
        ts, Z, tl, y = raw
        built = build_raw_sequences(
            ts,
            Z,
            tl,
            y,
            window_s=window_s,
            step_s=step_s,
            rate=rate_hz,
            temporal_shift=temporal_shift,
            granularity=g,
        )
        if built is None:
            continue
        X, yw, Tw = built
        from pathlib import Path
        from src.eval.data import _resolve_data_file

        sp = _resolve_data_file(Path(processed_dir), pid, cond, "processed")
        if sp is None:
            continue
        s = pd.read_csv(sp)
        s["time"] = pd.to_datetime(s["time"], utc=True)
        t0 = s["time"].iloc[0]
        assign = _assign_windows_to_episodes(Tw, t0, spans)
        X_all.append(X)
        y_all.append(yw)
        T_all.append(Tw)
        ep_all.append(assign)

    if not X_all:
        return None, {"error": "no windows"}

    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all)
    T = np.concatenate(T_all)
    ep_i = np.concatenate(ep_all)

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
    tr = is_dec & _embargo_train_mask(T, holdout, gap) if holdout.any() else is_dec
    if tr.sum() < 15:
        return None, {"error": f"too few train windows after embargo ({tr.sum()})"}
    if len(np.unique(y[tr])) < 2:
        return None, {"error": "train windows lack both classes"}

    return {
        "X": X,
        "y": y,
        "T": T,
        "tr": tr,
        "is_sel": is_sel,
        "is_fb": is_fb,
        "is_dec": is_dec,
        "gap": gap,
        "window_s": float(window_s),
        "temporal_shift": float(temporal_shift),
    }, {}


def _fit_lstm(
    X: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    *,
    hidden: int = 32,
    epochs: int = 80,
    patience: int = 12,
    lr: float = 1e-3,
    batch_size: int = 32,
    seed: int = 0,
    device: torch.device | None = None,
) -> SmallLSTM:
    device = device or torch.device("cpu")
    torch.manual_seed(seed)
    n_classes = int(max(2, int(np.max(y)) + 1))
    model = SmallLSTM(n_ch=X.shape[-1], hidden=hidden, n_classes=n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    counts = np.bincount(y[tr_idx].astype(int), minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    w = torch.tensor(counts.sum() / (float(n_classes) * counts), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)

    Xtr = torch.tensor(X[tr_idx], dtype=torch.float32, device=device)
    ytr = torch.tensor(y[tr_idx].astype(int), dtype=torch.long, device=device)
    n = len(tr_idx)
    n_val = max(5, int(0.15 * n)) if n >= 25 else 0
    if n_val:
        perm = torch.randperm(n)
        va, trb = perm[:n_val], perm[n_val:]
        Xva, yva = Xtr[va], ytr[va]
        Xfit, yfit = Xtr[trb], ytr[trb]
    else:
        Xfit, yfit = Xtr, ytr
        Xva = yva = None

    best_state, best, bad = None, -1.0, 0
    nf = len(Xfit)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(nf)
        for i in range(0, nf, batch_size):
            b = order[i : i + batch_size]
            opt.zero_grad()
            loss = crit(model(Xfit[b]), yfit[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            if Xva is not None:
                pred = model(Xva).argmax(1).cpu().numpy()
                score = float(f1_score(yva.cpu().numpy(), pred, average="macro", zero_division=0))
            else:
                pred = model(Xfit).argmax(1).cpu().numpy()
                score = float(f1_score(yfit.cpu().numpy(), pred, average="macro", zero_division=0))
        if score > best + 1e-4:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _score_raw(model: SmallLSTM, X, y, mask, T, device) -> dict[str, Any]:
    idx = np.flatnonzero(mask)
    out: dict[str, Any] = {"n": int(len(idx))}
    if len(idx) < 8 or len(np.unique(y[idx])) < 2:
        out["metric"] = None
        out["auc"] = None
        out["note"] = "split too small or single-class"
        return out
    idx = idx[np.argsort(T[idx])]
    with torch.no_grad():
        logits = model(torch.tensor(X[idx], dtype=torch.float32, device=device))
        pred = logits.argmax(1).cpu().numpy()
        proba = torch.softmax(logits, dim=1).cpu().numpy()
    y_true = y[idx].astype(int)
    out["metric"] = float(f1_score(y_true, pred, average="macro", zero_division=0))
    try:
        if proba.shape[1] == 2:
            out["auc"] = float(roc_auc_score(y_true, proba[:, 1]))
        else:
            out["auc"] = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    except Exception:
        out["auc"] = None
    out["metric_name"] = "macroF1"
    return out


def train_subject_lstm_decoder(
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
    window_s: float = 5.0,
    step_s: float = 0.5,
    embargo_s: float | None = None,
    rate_hz: float = 5.2,
    temporal_shift: float = 0.0,
    channels: list[str] | None = None,
    hidden: int = 32,
    seed: int = 0,
) -> tuple[RawLSTMDecoder | None, dict]:
    """Fit one subject LSTM on raw windows; score selection (and optional feedback)."""
    g = normalize_granularity(granularity)
    if g == "continuous":
        return None, {"error": "RawLSTMDecoder supports binary or discrete/ternary only"}
    channels = channels or list(CHANNELS_8)
    if embargo_s is None:
        embargo_s = float(temporal_shift)

    arrays, err = _prepare_raw_arrays(
        pid,
        conditions,
        processed_dir,
        labeled_dir,
        task_df,
        decoder_keys,
        agent_keys,
        feedback_keys=feedback_keys,
        window_s=window_s,
        step_s=step_s,
        embargo_s=float(embargo_s),
        rate_hz=rate_hz,
        temporal_shift=temporal_shift,
        channels=channels,
        granularity=g,
    )
    if arrays is None:
        return None, err

    X, y, T, tr = arrays["X"], arrays["y"], arrays["T"], arrays["tr"]
    is_sel, is_fb = arrays["is_sel"], arrays["is_fb"]
    device = torch.device("cpu")
    model = _fit_lstm(X, y, np.flatnonzero(tr), hidden=hidden, seed=seed, device=device)
    sel = _score_raw(model, X, y, is_sel, T, device)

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
        "holdout_f1": sel.get("metric"),
        "holdout_auc": sel.get("auc"),
        "decoder": "lstm",
        "hidden": hidden,
    }
    if sel.get("note"):
        report["note"] = sel["note"]
    if feedback_keys is not None:
        fb = _score_raw(model, X, y, is_fb, T, device)
        report["n_feedback"] = fb.get("n")
        report["feedback_metric"] = fb.get("metric")
        report["feedback_auc"] = fb.get("auc")

    dec = RawLSTMDecoder(
        model=model,
        channels=list(channels),
        window_s=float(window_s),
        rate_hz=float(rate_hz),
        temporal_shift=float(temporal_shift),
        device=device,
        holdout_metric=report.get("holdout_metric"),
        n_train=int(tr.sum()),
        n_holdout=int(is_sel.sum()),
        classes_=np.arange(int(max(2, int(np.max(y)) + 1))),
    )
    return dec, report
