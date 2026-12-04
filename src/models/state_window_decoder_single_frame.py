"""Single-frame two-stage state -> fNIRS window feature -> neural classification decoder.

Stage 1 regresses a **single-frame** environment state representation —
specifically ``np.concatenate([observation, desired_goal])`` (28 dims for
Robot / Fetch, or flat ``observation`` when ``desired_goal`` is absent) taken
at the end of each window's event span — via ``Ridge`` onto the 32-dim
eval-compatible window-level fNIRS feature vector ``F``
(``[mean, std, slope, pair_sum, pair_diff]``).

Stage 2 passes those predicted window feature vectors ``F_hat`` into a neural
decoder (e.g. ``RobustWindowDecoder`` or ``SubjectDecoderBank``) to predict
neural optimality classes and class probabilities.

For the full ``window_s``-duration state trajectory version, see
``src/models/state_window_decoder.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPRegressor

from src.eval.channels import CHANNELS_8, PAIRS_8
from src.eval.cv import fit_score, make_model
from src.eval.data import _resolve_data_file, load_aligned, pid_key
from src.eval.features import build_windows
from src.eval.settings import normalize_granularity
from src.models.decoder_bank import SubjectDecoderBank, normalize_pid
from src.models.eval_compatible import (
    RobustWindowDecoder,
    _assign_windows_to_episodes,
    _embargo_train_mask,
    _episode_spans,
    _robust_stats,
)


def _has_valid_goal(goal: Any) -> bool:
    """Return True when ``goal`` is a non-empty, all-finite vector (e.g. Fetch 3D goal)."""
    if goal is None:
        return False
    try:
        arr = np.asarray(goal, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return False
    return arr.size > 0 and bool(np.all(np.isfinite(arr)))


def extract_row_state(
    state_val: Any,
    desired_goal_val: Any = None,
    *,
    require_goal: bool = False,
) -> np.ndarray | None:
    """Extract a 1D single-frame state vector from a ``task_df`` row or Gymnasium step."""
    if state_val is None:
        return None

    if isinstance(state_val, dict):
        obs_raw = state_val.get("observation")
        if desired_goal_val is None:
            desired_goal_val = state_val.get("desired_goal")
    else:
        obs_raw = state_val

    try:
        observation = np.asarray(obs_raw, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None

    if observation.size == 0 or not np.all(np.isfinite(observation)):
        return None

    if _has_valid_goal(desired_goal_val):
        desired_goal = np.asarray(desired_goal_val, dtype=np.float64).ravel()
        return np.concatenate([observation, desired_goal]).astype(np.float64, copy=False)

    if require_goal:
        return None

    return observation.astype(np.float64, copy=False)


def format_state_representation(
    observation: Any,
    desired_goal: Any = None,
) -> np.ndarray:
    """Format single or batched single-frame observations (+ optional ``desired_goal``) as ``[N, D]``."""
    if isinstance(observation, dict):
        vec = extract_row_state(observation, desired_goal)
        if vec is None:
            raise ValueError("Invalid observation/desired_goal in dict input.")
        return vec[None, :]

    if isinstance(observation, (list, tuple)) and observation and isinstance(observation[0], dict):
        rows = []
        for i, item in enumerate(observation):
            g_i = None
            if desired_goal is not None:
                g_arr = np.asarray(desired_goal)
                g_i = desired_goal[i] if g_arr.ndim >= 2 else desired_goal
            vec = extract_row_state(item, g_i)
            if vec is None:
                raise ValueError(f"Invalid dict observation at index {i}.")
            rows.append(vec)
        return np.vstack(rows)

    if isinstance(observation, pd.Series) or (
        isinstance(observation, np.ndarray) and observation.dtype == object
    ):
        obs_list = list(observation)
        if desired_goal is not None and (
            isinstance(desired_goal, pd.Series)
            or (isinstance(desired_goal, np.ndarray) and desired_goal.dtype == object)
        ):
            goal_list = list(desired_goal)
        elif desired_goal is not None:
            g_arr = np.asarray(desired_goal, dtype=np.float64)
            goal_list = [g_arr[i] if g_arr.ndim >= 2 else g_arr for i in range(len(obs_list))]
        else:
            goal_list = [None] * len(obs_list)

        rows = []
        for i, (s_i, g_i) in enumerate(zip(obs_list, goal_list)):
            vec = extract_row_state(s_i, g_i)
            if vec is None:
                raise ValueError(f"Invalid state/desired_goal at row {i}.")
            rows.append(vec)
        return np.vstack(rows)

    obs_arr = np.asarray(observation, dtype=np.float64)
    if obs_arr.ndim == 1:
        obs_2d = obs_arr[None, :]
    elif obs_arr.ndim == 2:
        obs_2d = obs_arr
    else:
        obs_2d = obs_arr.reshape(len(obs_arr), -1)

    if desired_goal is None or not _has_valid_goal(desired_goal):
        return obs_2d

    goal_arr = np.asarray(desired_goal, dtype=np.float64)
    if goal_arr.ndim == 1:
        goal_2d = np.broadcast_to(goal_arr[None, :], (len(obs_2d), goal_arr.size)).copy()
    elif goal_arr.ndim == 2:
        if len(goal_arr) != len(obs_2d):
            raise ValueError(
                f"Batch size mismatch: observation has {len(obs_2d)} rows, "
                f"desired_goal has {len(goal_arr)} rows."
            )
        goal_2d = goal_arr
    else:
        goal_2d = goal_arr.reshape(len(goal_arr), -1)

    return np.concatenate([obs_2d, goal_2d], axis=1)


@dataclass
class StateToWindowDecoder:
    """Predicts 32-dim eval fNIRS window features from a single-frame state via Ridge or MLP, then classifies."""

    regressor_type: str = "ridge"
    ridge_alpha: float = 10.0
    hidden_layer_sizes: tuple[int, ...] = (128, 64)
    activation: str = "relu"
    mlp_alpha: float = 1e-3
    max_iter: int = 400
    early_stopping: bool = True
    seed: int = 42
    granularity: str = "binary"
    neural_clf: Any | None = None

    # Populated during .fit(...)
    feature_regressor: Any = field(default=None, init=False)
    state_mean: np.ndarray | None = field(default=None, init=False)
    state_std: np.ndarray | None = field(default=None, init=False)
    feat_mean: np.ndarray | None = field(default=None, init=False)
    feat_std: np.ndarray | None = field(default=None, init=False)
    state_dim: int = field(default=0, init=False)
    feature_dim: int = field(default=0, init=False)
    n_train: int = field(default=0, init=False)
    n_holdout: int = field(default=0, init=False)
    holdout_metric: float | None = field(default=None, init=False)

    def _make_regressor(self, n_samples: int):
        kind = str(self.regressor_type).lower().strip()
        if kind == "ridge":
            return Ridge(alpha=float(self.ridge_alpha))
        if kind == "mlp":
            use_es = bool(self.early_stopping) and n_samples >= 30
            return MLPRegressor(
                hidden_layer_sizes=tuple(int(h) for h in self.hidden_layer_sizes),
                activation=self.activation,
                alpha=float(self.mlp_alpha),
                solver="adam",
                max_iter=int(self.max_iter),
                early_stopping=use_es,
                random_state=int(self.seed),
            )
        raise ValueError(f"Unknown regressor_type {self.regressor_type!r}. Use 'ridge' or 'mlp'.")

    def _scale_state(self, S: np.ndarray) -> np.ndarray:
        if self.state_mean is None or self.state_std is None:
            raise RuntimeError("StateToWindowDecoder has not been fitted yet.")
        return np.clip((S - self.state_mean) / self.state_std, -10.0, 10.0)

    def _unscale_features(self, Z_feat: np.ndarray) -> np.ndarray:
        if self.feat_mean is None or self.feat_std is None:
            raise RuntimeError("StateToWindowDecoder has not been fitted yet.")
        if Z_feat.ndim == 1:
            Z_feat = Z_feat[:, None] if self.feature_dim == 1 else Z_feat[None, :]
        return Z_feat * self.feat_std + self.feat_mean

    def fit(
        self,
        observation: Any,
        F_targets: np.ndarray,
        *,
        desired_goal: Any = None,
        neural_clf: Any | None = None,
    ) -> "StateToWindowDecoder":
        """Fit Stage-1 ``single_frame_state -> window_features`` Ridge regressor."""
        S = format_state_representation(observation, desired_goal)
        F = np.asarray(F_targets, dtype=np.float64)
        if F.ndim == 1:
            F = F[:, None]
        if len(S) != len(F):
            raise ValueError(
                f"State count ({len(S)}) does not match target window count ({len(F)})."
            )
        if len(S) < 2:
            raise ValueError("Need at least 2 samples to fit StateToWindowDecoder.")

        self.state_dim = int(S.shape[1])
        self.feature_dim = int(F.shape[1])
        self.n_train = int(len(S))

        s_mean = S.mean(axis=0)
        s_std = S.std(axis=0)
        s_std[s_std < 1e-8] = 1.0
        self.state_mean = s_mean
        self.state_std = s_std

        f_mean = F.mean(axis=0)
        f_std = F.std(axis=0)
        f_std[f_std < 1e-8] = 1.0
        self.feat_mean = f_mean
        self.feat_std = f_std

        S_scaled = self._scale_state(S)
        F_scaled = (F - self.feat_mean) / self.feat_std

        reg = self._make_regressor(len(S))
        reg.fit(S_scaled, F_scaled if F_scaled.shape[1] > 1 else F_scaled.ravel())
        self.feature_regressor = reg

        if neural_clf is not None:
            self.neural_clf = neural_clf
        return self

    def predict_features(
        self,
        observation: Any,
        desired_goal: Any = None,
    ) -> np.ndarray:
        """Predict window feature matrix ``F_hat`` of shape ``[N, feature_dim]``."""
        if self.feature_regressor is None:
            raise RuntimeError("StateToWindowDecoder has not been fitted yet.")
        S = format_state_representation(observation, desired_goal)
        if S.shape[1] != self.state_dim:
            raise ValueError(
                f"Expected state_dim={self.state_dim}, got {S.shape[1]}. "
                "For Robot/Fetch pass both observation and desired_goal "
                "(or np.concatenate([observation, desired_goal]))."
            )
        S_scaled = self._scale_state(S)
        if isinstance(self.feature_regressor, Ridge) and hasattr(self.feature_regressor, "coef_"):
            coef = np.asarray(self.feature_regressor.coef_, dtype=np.float64)
            intercept = np.asarray(self.feature_regressor.intercept_, dtype=np.float64)
            pred_scaled = S_scaled @ coef.T + intercept
        else:
            pred_scaled = np.asarray(self.feature_regressor.predict(S_scaled), dtype=np.float64)
        return self._unscale_features(pred_scaled)

    def predict(
        self,
        observation: Any,
        desired_goal: Any = None,
        *,
        participant: Any = None,
    ) -> np.ndarray:
        """Two-stage prediction: ``state -> F_hat -> neural_clf.predict(F_hat)``."""
        if self.neural_clf is None:
            raise RuntimeError(
                "No neural_clf attached to StateToWindowDecoder; "
                "use predict_features(...) or attach neural_clf."
            )
        F_hat = self.predict_features(observation, desired_goal)
        if participant is not None and hasattr(self.neural_clf, "predict_for"):
            return np.asarray(self.neural_clf.predict_for(F_hat, participant))
        return np.asarray(self.neural_clf.predict(F_hat))

    def predict_proba(
        self,
        observation: Any,
        desired_goal: Any = None,
        *,
        participant: Any = None,
    ) -> np.ndarray:
        """Two-stage class probabilities: ``state -> F_hat -> neural_clf.predict_proba(F_hat)``."""
        if self.neural_clf is None:
            raise RuntimeError("No neural_clf attached to StateToWindowDecoder.")
        F_hat = self.predict_features(observation, desired_goal)
        if participant is not None and hasattr(self.neural_clf, "predict_proba_for"):
            return np.asarray(self.neural_clf.predict_proba_for(F_hat, participant))
        if not hasattr(self.neural_clf, "predict_proba"):
            raise AttributeError("Attached neural_clf does not support predict_proba.")
        return np.asarray(self.neural_clf.predict_proba(F_hat))

    def predict_with_features(
        self,
        observation: Any,
        desired_goal: Any = None,
        *,
        participant: Any = None,
    ) -> tuple[np.ndarray, np.ndarray | str, np.ndarray]:
        """Return ``(y_pred, proba_or_tag, F_hat)`` in one forward pass."""
        F_hat = self.predict_features(observation, desired_goal)
        if self.neural_clf is None:
            raise RuntimeError("No neural_clf attached to StateToWindowDecoder.")

        if participant is not None and hasattr(self.neural_clf, "predict_for"):
            y_pred = np.asarray(self.neural_clf.predict_for(F_hat, participant))
        else:
            y_pred = np.asarray(self.neural_clf.predict(F_hat))

        try:
            if participant is not None and hasattr(self.neural_clf, "predict_proba_for"):
                proba: np.ndarray | str = np.asarray(
                    self.neural_clf.predict_proba_for(F_hat, participant)
                )
            else:
                proba = np.asarray(self.neural_clf.predict_proba(F_hat))
        except Exception:
            proba = "regression"

        return y_pred, proba, F_hat

    @property
    def classes_(self):
        if self.neural_clf is None:
            return None
        return getattr(self.neural_clf, "classes_", None)

    @staticmethod
    def score_feature_predictions(F_true: np.ndarray, F_pred: np.ndarray) -> dict[str, float]:
        """Evaluate Stage-1 window feature reconstruction quality."""
        Ft = np.asarray(F_true, dtype=np.float64)
        Fp = np.asarray(F_pred, dtype=np.float64)
        mse = float(mean_squared_error(Ft, Fp))
        mae = float(np.mean(np.abs(Ft - Fp)))
        r2 = float(r2_score(Ft, Fp, multioutput="variance_weighted")) if len(Ft) >= 2 else float("nan")

        num = np.sum(Ft * Fp, axis=1)
        denom = np.linalg.norm(Ft, axis=1) * np.linalg.norm(Fp, axis=1)
        valid = denom > 1e-12
        cos = float(np.mean(num[valid] / denom[valid])) if np.any(valid) else float("nan")
        return {
            "feature_r2": r2,
            "feature_mse": mse,
            "feature_mae": mae,
            "feature_cosine_sim": cos,
        }

    def score_classification(
        self,
        observation: Any,
        y_true: np.ndarray,
        *,
        desired_goal: Any = None,
        F_true: np.ndarray | None = None,
        participant: Any = None,
    ) -> dict[str, Any]:
        """Evaluate Stage-2 neural classification (and Stage-1 features if ``F_true`` given)."""
        yt = np.asarray(y_true).ravel()
        F_hat = self.predict_features(observation, desired_goal)
        out: dict[str, Any] = {"n": int(yt.size)}

        if F_true is not None:
            out.update(self.score_feature_predictions(F_true, F_hat))

        if self.neural_clf is None or yt.size == 0:
            return out

        g = normalize_granularity(self.granularity)
        if participant is not None and hasattr(self.neural_clf, "predict_for"):
            yp = np.asarray(self.neural_clf.predict_for(F_hat, participant)).ravel()
        else:
            yp = np.asarray(self.neural_clf.predict(F_hat)).ravel()

        if g == "continuous":
            yt_f = yt.astype(float)
            yp_f = yp.astype(float)
            out["r2"] = float(r2_score(yt_f, yp_f)) if yt_f.size >= 2 else float("nan")
            out["mse"] = float(mean_squared_error(yt_f, yp_f))
            out["mae"] = float(np.mean(np.abs(yt_f - yp_f)))
            if yt_f.size >= 2 and np.std(yt_f) > 0 and np.std(yp_f) > 0:
                rho, _ = spearmanr(yt_f, yp_f)
                out["spearman"] = float(rho) if np.isfinite(rho) else None
            else:
                out["spearman"] = None
            out["holdout_metric"] = out["spearman"]
            out["metric_name"] = "Spearman"
            return out

        yt_i = yt.astype(int)
        yp_i = yp.astype(int)
        out["accuracy"] = float(accuracy_score(yt_i, yp_i))
        out["holdout_f1"] = float(f1_score(yt_i, yp_i, average="macro", zero_division=0))
        out["holdout_auc"] = _compute_clf_auc(self.neural_clf, F_hat, yt_i, g, participant=participant)
        out["holdout_metric"] = out["holdout_f1"]
        out["metric_name"] = "macroF1"
        return out


class SubjectStateDecoderBank(SubjectDecoderBank):
    """Per-subject / ensemble bank of single-frame ``StateToWindowDecoder`` models."""

    is_multi_step_state_decoder: bool = False

    def _ensemble_predict(self, S: np.ndarray) -> tuple[np.ndarray, np.ndarray | str]:
        if len(self.models) == 1:
            only = next(iter(self.models.values()))
            y_pred, proba, _ = only.predict_with_features(S)
            return y_pred, proba
        if self.granularity.startswith("c"):
            preds = np.column_stack([m.predict(S) for m in self.models.values()])
            return preds.mean(axis=1), "regression"
        if all(hasattr(m, "predict_proba") for m in self.models.values()):
            probas = []
            for m in self.models.values():
                p = m.predict_proba(S)
                if self.classes_ is not None and m.classes_ is not None:
                    aligned = np.zeros((len(S), len(self.classes_)), dtype=float)
                    for j, c in enumerate(m.classes_):
                        if c in self.classes_:
                            aligned[:, list(self.classes_).index(c)] = p[:, j]
                    probas.append(aligned)
                else:
                    probas.append(p)
            avg_proba = np.mean(probas, axis=0)
            return self.classes_[np.argmax(avg_proba, axis=1)], avg_proba
        votes = np.column_stack([m.predict(S).astype(int) for m in self.models.values()])
        out = [np.unique(row, return_counts=True)[0][np.argmax(np.unique(row, return_counts=True)[1])] for row in votes]
        return np.asarray(out), "regression"

    def predict_features_for(
        self,
        observation: Any,
        participant: Any,
        desired_goal: Any = None,
    ) -> np.ndarray:
        S = format_state_representation(observation, desired_goal)
        model, _ = self._resolve(participant)
        if model is not None:
            return model.predict_features(S)
        return self.predict_features(S)

    def predict_features(
        self,
        observation: Any,
        desired_goal: Any = None,
    ) -> np.ndarray:
        S = format_state_representation(observation, desired_goal)
        if len(self.models) == 1:
            return next(iter(self.models.values())).predict_features(S)
        if self.mode in ("single_subject", "matched", "per_subject") and self._active_pid in self.models:
            return self.models[self._active_pid].predict_features(S)
        preds = [m.predict_features(S) for m in self.models.values()]
        return np.mean(preds, axis=0)

    def predict_state_and_proba(
        self,
        observation: Any,
        desired_goal: Any = None,
        *,
        participant: Any = None,
    ) -> tuple[np.ndarray, np.ndarray | str]:
        """Single-pass prediction of ``(signal, proba)`` for offline or online RL."""
        S = format_state_representation(observation, desired_goal)
        if participant is not None:
            pid = normalize_pid(participant)
            if pid in self.models:
                y_pred, proba, _ = self.models[pid].predict_with_features(S)
                return y_pred, proba
            if self.mode in ("single_subject", "matched", "per_subject"):
                raise KeyError(
                    f"No decoder for participant {pid!r}. Available: {sorted(self.models)}"
                )
        return self._ensemble_predict(S)

    def predict_state(
        self,
        observation: Any,
        desired_goal: Any = None,
        *,
        participant: Any = None,
    ) -> np.ndarray:
        y_pred, _ = self.predict_state_and_proba(
            observation, desired_goal, participant=participant
        )
        return y_pred

    def predict_proba_state(
        self,
        observation: Any,
        desired_goal: Any = None,
        *,
        participant: Any = None,
    ) -> np.ndarray:
        _, proba = self.predict_state_and_proba(
            observation, desired_goal, participant=participant
        )
        if isinstance(proba, str):
            raise AttributeError("predict_proba_state unavailable for regression")
        return proba


def _compute_clf_auc(
    clf: Any,
    F: np.ndarray,
    y_true: np.ndarray,
    granularity: str,
    *,
    participant: Any = None,
) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    inner = getattr(clf, "model", clf)
    try:
        if granularity == "binary":
            if participant is None and hasattr(inner, "decision_function"):
                scores = inner.decision_function(F)
                return float(roc_auc_score(y_true, scores))
            if participant is not None and hasattr(clf, "predict_proba_for"):
                proba = clf.predict_proba_for(F, participant)[:, 1]
            else:
                proba = clf.predict_proba(F)[:, 1]
            return float(roc_auc_score(y_true, proba))
        if granularity == "discrete":
            if participant is not None and hasattr(clf, "predict_proba_for"):
                proba = clf.predict_proba_for(F, participant)
            else:
                proba = clf.predict_proba(F)
            return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    except Exception:
        return None
    return None


def _prepare_subject_task_rows(
    task_df: pd.DataFrame,
    pid: str,
    cond: str | None = None,
    *,
    require_goal: bool | None = None,
) -> pd.DataFrame:
    """Filter ``task_df`` to ``pid`` (+ optional ``cond``) and precompute valid state vectors."""
    df = task_df.copy()
    df["participantKey"] = df["participantKey"].astype(str)
    df["episode"] = pd.to_numeric(df["episode"], errors="coerce").astype("Int64")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df[df["participantKey"].map(normalize_pid) == normalize_pid(pid)]
    if cond is not None and "condition" in df.columns:
        df = df[df["condition"].astype(str).str.strip().str.upper() == str(cond).strip().upper()]
    df = df.dropna(subset=["episode", "time"]).sort_values("time").reset_index(drop=True)
    if df.empty:
        return df

    if require_goal is None:
        if cond is not None:
            require_goal = str(cond).upper().startswith("R")
        elif "condition" in df.columns and len(df):
            require_goal = str(df["condition"].iloc[0]).upper().startswith("R")
        else:
            require_goal = False

    has_goal_col = "desired_goal" in df.columns
    vecs: list[np.ndarray | None] = []
    for idx in range(len(df)):
        s_val = df["states"].iloc[idx]
        g_val = df["desired_goal"].iloc[idx] if has_goal_col else None
        vecs.append(extract_row_state(s_val, g_val, require_goal=bool(require_goal)))

    df = df.assign(_state_vec=vecs)
    df = df[df["_state_vec"].notna()].reset_index(drop=True)
    return df


def _match_windows_to_episode_states(
    Tw: np.ndarray,
    t0: pd.Timestamp,
    window_s: float,
    ep_indices: np.ndarray,
    spans: list[tuple[tuple, pd.Timestamp, pd.Timestamp]],
    subject_task_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Match each episode-assigned window to the single state at the end of its event span."""
    if subject_task_df.empty or len(Tw) == 0:
        return np.empty((0, 0), dtype=np.float64), np.zeros(len(Tw), dtype=bool)

    grouped_rows: dict[tuple[str, int], tuple[np.ndarray, list[np.ndarray]]] = {}
    for (pk, ep), g in subject_task_df.groupby(["participantKey", "episode"], sort=False):
        g_sorted = g.sort_values("time")
        t_ns = pd.DatetimeIndex(g_sorted["time"]).asi8.astype(np.int64, copy=False)
        s_vecs = list(g_sorted["_state_vec"])
        grouped_rows[(str(pk), int(ep))] = (t_ns, s_vecs)

    abs_start = pd.to_datetime(t0, utc=True) + pd.to_timedelta(Tw, unit="s")
    abs_end = abs_start + pd.to_timedelta(float(window_s), unit="s")
    end_ns = pd.DatetimeIndex(abs_end).asi8.astype(np.int64, copy=False)

    matched_states: list[np.ndarray] = []
    keep_mask = np.zeros(len(Tw), dtype=bool)
    expected_dim: int | None = None

    for i, si in enumerate(ep_indices):
        if si < 0 or si >= len(spans):
            continue
        span_key = spans[si][0]
        norm_key = (str(span_key[0]), int(span_key[1]))
        entry = grouped_rows.get(norm_key)
        if entry is None:
            continue
        t_ns, s_vecs = entry
        if len(t_ns) == 0:
            continue

        pos = int(np.searchsorted(t_ns, end_ns[i], side="right")) - 1
        pos = max(0, min(pos, len(s_vecs) - 1))
        vec = s_vecs[pos]

        if expected_dim is None:
            expected_dim = int(vec.size)
        elif vec.size != expected_dim:
            continue

        matched_states.append(vec)
        keep_mask[i] = True

    if not matched_states:
        return np.empty((0, 0), dtype=np.float64), np.zeros(len(Tw), dtype=bool)

    return np.vstack(matched_states), keep_mask


def build_subject_state_window_dataset(
    pid: Any,
    conditions: Sequence[str],
    processed_dir: str | Path,
    labeled_dir: str | Path,
    task_df: pd.DataFrame,
    *,
    granularity: str = "binary",
    window_s: float = 6.0,
    step_s: float = 1.0,
    rate_hz: float = 5.2,
    temporal_shift: float = 0.0,
    channels: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    require_goal: bool | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Build aligned single-frame ``(S, F, y, T, ep_i, spans, med, mad)`` arrays for one participant.

    - ``S`` has shape ``[N_windows, state_dim]`` (e.g. ``[N_windows, 28]`` for Robot/Fetch).
    - ``F`` has shape ``[N_windows, 3 * len(channels) + 2 * len(pairs)]`` (32 features for 8ch).
    """
    channels = list(channels or CHANNELS_8)
    pairs = list(pairs or PAIRS_8)
    g = normalize_granularity(granularity)
    pid_str = pid_key(pid)

    win = dict(
        granularity=g,
        window_s=float(window_s),
        step_s=float(step_s),
        rate=float(rate_hz),
        ambig_lo=0.25,
        ambig_hi=0.75,
        min_majority=0.5,
        min_windows=20,
        min_per_class=8,
        min_std=1e-6,
        temporal_shift=float(temporal_shift),
    )

    spans = _episode_spans(task_df, pid_str)
    if not spans:
        return None, {"error": "no episode spans", "pid": pid_str}

    S_all, F_all, y_all, T_all, ep_idx_all = [], [], [], [], []
    Zu_pool = []
    skip_reasons: list[str] = []

    for cond in conditions:
        raw, reason = load_aligned(
            pid_str,
            cond,
            processed_dir,
            labeled_dir,
            channels=channels,
            granularity=g,
            robust_scale=True,
            return_reason=True,
        )
        if raw is None:
            skip_reasons.append(f"{cond}: {reason}")
            continue
        ts, Z, tl, y = raw

        sp = _resolve_data_file(Path(processed_dir), pid_str, cond, "processed")
        if sp is None:
            skip_reasons.append(f"{cond}: processed file vanished after load")
            continue
        s_csv = pd.read_csv(sp)
        s_csv["time"] = pd.to_datetime(s_csv["time"], utc=True)
        t0 = s_csv["time"].iloc[0]

        built = build_windows(ts, Z, tl, y, channels=channels, pairs=pairs, **win)
        if built is None:
            skip_reasons.append(f"{cond}: build_windows returned None")
            continue
        F_cond, y_cond, T_cond = built

        assign = _assign_windows_to_episodes(T_cond, t0, spans)
        subj_task = _prepare_subject_task_rows(
            task_df, pid_str, cond=cond, require_goal=require_goal
        )
        S_cond, matched_mask = _match_windows_to_episode_states(
            T_cond, t0, float(window_s), assign, spans, subj_task
        )
        if not matched_mask.any():
            skip_reasons.append(f"{cond}: no windows matched valid task states")
            continue

        raw_u, _ = load_aligned(
            pid_str,
            cond,
            processed_dir,
            labeled_dir,
            channels=channels,
            granularity=g,
            robust_scale=False,
            return_reason=True,
        )
        if raw_u is not None:
            Zu_pool.append(raw_u[1])

        S_all.append(S_cond)
        F_all.append(F_cond[matched_mask])
        y_all.append(y_cond[matched_mask])
        T_all.append(T_cond[matched_mask])
        ep_idx_all.append(assign[matched_mask])

    if not S_all or not Zu_pool:
        detail = "; ".join(skip_reasons) if skip_reasons else "unknown"
        return None, {
            "error": "no aligned state-window samples",
            "detail": detail,
            "pid": pid_str,
            "conditions": list(conditions),
        }

    med_ref, mad_ref = _robust_stats(np.vstack(Zu_pool))
    bundle = {
        "S": np.vstack(S_all),
        "F": np.vstack(F_all),
        "y": np.concatenate(y_all),
        "T": np.concatenate(T_all),
        "ep_i": np.concatenate(ep_idx_all),
        "spans": spans,
        "med": med_ref,
        "mad": mad_ref,
        "channels": channels,
        "pairs": pairs,
        "granularity": g,
    }
    return bundle, {"status": "ok"}


def train_subject_state_window_decoder(
    pid: Any,
    conditions: Sequence[str],
    processed_dir: str | Path,
    labeled_dir: str | Path,
    task_df: pd.DataFrame,
    decoder_keys: set[tuple],
    agent_keys: set[tuple] | None = None,
    *,
    granularity: str = "binary",
    window_s: float = 6.0,
    step_s: float = 1.0,
    embargo_s: float = 2.0,
    rate_hz: float = 5.2,
    temporal_shift: float = 5.0,
    channels: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    regressor_type: str = "ridge",
    ridge_alpha: float = 10.0,
    hidden_layer_sizes: Sequence[int] = (128, 64),
    mlp_alpha: float = 1e-3,
    max_iter: int = 400,
    early_stopping: bool = True,
    neural_clf: RobustWindowDecoder | None = None,
    require_goal: bool | None = None,
    seed: int = 42,
) -> tuple[StateToWindowDecoder | None, dict[str, Any]]:
    """Fit a per-subject single-frame two-stage ``StateToWindowDecoder`` with purged embargo."""
    agent_keys = agent_keys or set()
    bundle, status = build_subject_state_window_dataset(
        pid,
        conditions,
        processed_dir,
        labeled_dir,
        task_df,
        granularity=granularity,
        window_s=window_s,
        step_s=step_s,
        rate_hz=rate_hz,
        temporal_shift=temporal_shift,
        channels=channels,
        pairs=pairs,
        require_goal=require_goal,
    )
    if bundle is None:
        return None, status

    S = bundle["S"]
    F = bundle["F"]
    y = bundle["y"]
    T = bundle["T"]
    ep_i = bundle["ep_i"]
    spans = bundle["spans"]
    g = bundle["granularity"]
    gap = float(window_s) + float(embargo_s)

    def _as_key(k):
        return (str(k[0]), int(k[1]))

    span_keys = [sp[0] for sp in spans]
    decoder_keys_n = {_as_key(k) for k in decoder_keys}
    agent_keys_n = {_as_key(k) for k in agent_keys}

    is_dec = np.zeros(len(y), dtype=bool)
    is_te = np.zeros(len(y), dtype=bool)
    for i, si in enumerate(ep_i):
        if si < 0:
            continue
        key = _as_key(span_keys[si])
        if key in decoder_keys_n:
            is_dec[i] = True
        if key in agent_keys_n:
            is_te[i] = True

    tr = is_dec & _embargo_train_mask(T, is_te, gap) if is_te.any() else is_dec
    te = is_te

    if tr.sum() < 15:
        return None, {"error": f"too few train state-windows after embargo ({int(tr.sum())})"}
    if g != "continuous" and len(np.unique(y[tr])) < 2:
        return None, {"error": "train windows lack both classes"}

    if neural_clf is None:
        stage2_est = make_model(g)
        stage2_est.fit(F[tr], y[tr])
        neural_clf = RobustWindowDecoder(
            model=stage2_est,
            med=bundle["med"],
            mad=bundle["mad"],
            channels=bundle["channels"],
            pairs=bundle["pairs"],
            granularity=g,
            n_train=int(tr.sum()),
            n_holdout=int(te.sum()),
        )

    decoder = StateToWindowDecoder(
        regressor_type=regressor_type,
        ridge_alpha=float(ridge_alpha),
        hidden_layer_sizes=tuple(int(h) for h in hidden_layer_sizes),
        mlp_alpha=float(mlp_alpha),
        max_iter=int(max_iter),
        early_stopping=bool(early_stopping),
        seed=int(seed),
        granularity=g,
        neural_clf=neural_clf,
    )
    decoder.fit(S[tr], F[tr])
    decoder.n_holdout = int(te.sum())

    report: dict[str, Any] = {
        "pid": pid_key(pid),
        "state_dim": decoder.state_dim,
        "feature_dim": decoder.feature_dim,
        "regressor_type": regressor_type,
        "ridge_alpha": float(ridge_alpha),
        "n_train": int(tr.sum()),
        "n_holdout": int(te.sum()),
        "n_embargo_dropped": int(is_dec.sum() - tr.sum()),
        "gap_s": gap,
        "temporal_shift": float(temporal_shift),
        "window_s": float(window_s),
    }

    if te.sum() >= 10 and (g == "continuous" or len(np.unique(y[te])) >= 2):
        te_scores = decoder.score_classification(S[te], y[te], F_true=F[te])
        report.update(te_scores)
        decoder.holdout_metric = te_scores.get("holdout_metric")

        oracle_primary, oracle_extra = fit_score(F[tr], y[tr], F[te], y[te], granularity=g)
        if g == "continuous":
            report["oracle_neural_spearman"] = (
                float(oracle_primary) if oracle_primary == oracle_primary else None
            )
        else:
            report["oracle_neural_auc"] = (
                float(oracle_primary) if oracle_primary == oracle_primary else None
            )
            report["oracle_neural_f1"] = (
                float(oracle_extra) if oracle_extra == oracle_extra else None
            )
    else:
        if te.sum() >= 2:
            F_hat_te = decoder.predict_features(S[te])
            report.update(decoder.score_feature_predictions(F[te], F_hat_te))
        report["holdout_metric"] = None
        report["holdout_f1"] = None
        report["holdout_auc"] = None
        report["note"] = "holdout too small or single-class"

    return decoder, report
