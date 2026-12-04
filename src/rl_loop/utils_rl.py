""" Utilities for the RL loop """

import csv
import datetime
import json
import os

import numpy as np
import torch

_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Calculates the TD error for the PER buffer
def td_priority(agent, algorithm, reward, action, state, next_state, done=None, goal=None, q_augmentation=0.0, buffer_type="PER"):
    """TD error magnitude for PER (matches the stored Bellman target, including q_aug)."""

    # Set priority to 1.0 for ER buffers (uniform sampling)
    if buffer_type != "PER":
        return 1.0

    q_aug = float(q_augmentation)
    # Calculate TD error for DQN or DDPG
    with torch.no_grad():
        if algorithm.upper() == "DQN":  # DQN
            action = int(action)
            s = torch.from_numpy(np.asarray(state, dtype=np.float32)).float().unsqueeze(0).to(_device)
            ns = torch.from_numpy(np.asarray(next_state, dtype=np.float32)).float().unsqueeze(0).to(_device)
            q_eval = agent.policy_net(s).squeeze(0)[action]
            # Match DQN.learn: y = r + q_aug + gamma * max Q' * (1 - done)
            if done is not None and bool(np.asarray(done).item()):
                target = float(reward) + q_aug
            else:
                target = (
                    float(reward)
                    + q_aug
                    + agent.gamma * agent.target_net(ns).squeeze(0).max().item()
                )
            return abs(target - q_eval.item())

        # DDPG TD error
        dev = agent.device
        state_n = agent.state_normalizer.normalize(np.asarray(state, dtype=np.float32))
        next_state_n = agent.state_normalizer.normalize(np.asarray(next_state, dtype=np.float32))
        goal_n = agent.goal_normalizer.normalize(np.asarray(goal, dtype=np.float32))
        sg = torch.tensor(np.concatenate([state_n, goal_n]), dtype=torch.float32, device=dev).unsqueeze(0)
        nsg = torch.tensor(np.concatenate([next_state_n, goal_n]), dtype=torch.float32, device=dev).unsqueeze(0)
        a = torch.tensor(np.asarray(action, dtype=np.float32), device=dev).unsqueeze(0)
        q = agent.critic(sg, a).squeeze()
        tq = agent.critic_target(nsg, agent.actor_target(nsg)).squeeze()
        target = torch.clamp(
            torch.tensor(float(reward), device=dev) + agent.gamma * tq + q_aug,
            -1 / (1 - agent.gamma),
            0,
        )
        return float(torch.abs(target - q).item())


class Results():
    '''
    Results: Saving hyperparameters and final results for experiments
    '''
    def save_results(
        episodes,
        total_rewards,
        success_rate,
        steps,
        experiment_list,
        index_of_interest,
        save_to_csv=False,
        filepath=None,
        *,
        offline_metrics=None,
        decoder_fit_reports=None,
        model_hyperparameters=None,
    ):
        import datetime as _dt

        if filepath is None:
            Exception("Filename missing")

        print(f"Len Total Rewards: {len(total_rewards)}, Len Success Rate: {len(success_rate)}, Len Steps: {len(steps)}, Episodes: {episodes}")

        row = {
            "date": _dt.date.today(),
            "time": _dt.datetime.now(),
            "experiment_list": experiment_list,
            "episodes": episodes,
            "total_reward": json.dumps(list(map(float, total_rewards))),
            "success_rate": json.dumps(list(map(float, success_rate))),
            "steps": json.dumps(list(map(float, steps))),
            "index_of_interest": index_of_interest,
        }

        # Flatten a few scalar offline metrics for easy CSV filtering; keep full JSON too.
        om = offline_metrics or {}
        row["offline_metrics_json"] = json.dumps(om, default=_json_default)
        for key in (
            "n",
            "granularity",
            "accuracy",
            "macro_f1",
            "auc",
            "r2",
            "mse",
            "mae",
            "spearman",
            "spearman_p",
            "error",
        ):
            if key in om:
                row[f"offline_{key}"] = om[key]

        if decoder_fit_reports is not None:
            row["decoder_fit_reports_json"] = json.dumps(
                decoder_fit_reports, default=_json_default
            )
            holdouts = []
            if isinstance(decoder_fit_reports, dict):
                for pid, rep in decoder_fit_reports.items():
                    if not isinstance(rep, dict):
                        continue
                    hm = rep.get("holdout_metric")
                    if hm is not None and hm == hm:
                        holdouts.append(float(hm))
                        row[f"decoder_holdout_{pid}"] = float(hm)
                        if rep.get("metric_name"):
                            row[f"decoder_metric_name_{pid}"] = rep["metric_name"]
                        if "n_train" in rep:
                            row[f"decoder_n_train_{pid}"] = rep["n_train"]
                        if "n_holdout" in rep:
                            row[f"decoder_n_holdout_{pid}"] = rep["n_holdout"]
            if holdouts:
                row["decoder_holdout_mean"] = float(np.mean(holdouts))
                row["decoder_holdout_std"] = float(np.std(holdouts))

        if model_hyperparameters is not None:
            row["model_hyperparameters_json"] = json.dumps(
                model_hyperparameters, default=_json_default
            )

        if save_to_csv:
            write_header = not os.path.exists(filepath)

            with open(filepath, mode='a', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=row.keys())

                if write_header:
                    writer.writeheader()

                writer.writerow(row)

        return row


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    return str(obj)


def summarize_offline_decoder(ml, classes_truth, classes_pred, granularity, flags) -> dict:
    """Print and return structured offline decoder metrics (empty if Baseline)."""
    if 0 in flags:
        return {}
    yt = np.asarray(classes_truth)
    yp = np.asarray(classes_pred)
    if len(yt) == 0 or len(yp) == 0:
        print("OFFLINE: no scoreable windows collected (n=0)")
        return {"n": 0, "error": "no samples", "granularity": str(granularity).lower()}
    metrics = ml.score_predictions(yt, yp, granularity)
    report = ml.get_report(yt, yp, (str(granularity)[0].lower() != "c"))
    print("OFFLINE (eval-aligned windows only, n=%d):\n" % len(yt), report)
    if metrics.get("auc") is not None:
        print(
            f"OFFLINE AUC={metrics['auc']:.3f}  "
            f"macroF1={metrics.get('macro_f1', float('nan')):.3f}"
        )
    elif metrics.get("spearman") is not None:
        print(
            f"OFFLINE Spearman={metrics['spearman']:.3f}  "
            f"R2={metrics.get('r2', float('nan')):.3f}  "
            f"MAE={metrics.get('mae', float('nan')):.3f}"
        )
    return metrics


def adjust_signal(
    reward: float,
    neural_signal: int | float,
    clf_probs=None,
    means: tuple[float, float, float] = (1.0, -0.1, -1.0),
    beta: float = 1.0,
):
    """Adjust reward based on neural signal and classification probabilities.

    Classification uses the predicted class only: ``P(ŷ) μ_ŷ``, not ``Σ_c P(c) μ_c``.
    """

    # for continuous output
    if isinstance(clf_probs, str):
        # Reverse error to mean optimality: 1 - error = optimality
        optimal_neural_value = (1 - neural_signal)

        # shift distribution to be between -1 and 1
        optimal_neural_value = (optimal_neural_value - 0.5) * 2

        # adjust reward based on the optimal neural value
        return float((reward + optimal_neural_value * means[0]) * beta)

    elif clf_probs is not None and not np.isscalar(clf_probs):
        probs = np.asarray(clf_probs, dtype=np.float64).ravel()
        means_array = np.asarray(means, dtype=np.float64).ravel()

        k = int(min(len(probs), len(means_array)))

        if k > 0:
            probs = probs[:k]
            means_array = means_array[:k]

            p_sum = float(probs.sum())
            if p_sum > 0.0:
                probs = probs / p_sum
                # weight means by probabilities
                means_array = probs * means_array

                # return weighted mean associated with the neural signal classification
                idx = int(neural_signal)
                idx = int(np.clip(idx, 0, k - 1))
                return float((reward + means_array[idx]) * beta)

    idx = int(neural_signal)
    means_array = np.asarray(means, dtype=np.float64).ravel()
    idx = int(np.clip(idx, 0, max(len(means_array) - 1, 0)))
    return float((reward + means_array[idx]) * beta)


def neuro_augment_transition(
    reward,
    *,
    neural_signal,
    clf_probs,
    means,
    beta,
    flags,
    agent,
    algorithm,
    action,
    state,
    next_state,
    done=None,
    goal=None,
    buffer_type="PER",
):
    """Apply reward / Q / priority flags; TD priority uses the final stored values.

    Order: reward aug → Q-aug → TD(|y−Q|) → optional neural priority nudge.
    Only reward uses domain expected-reward ``means`` (class-conditional).
    Q-aug and priority use the default class offsets ``(1.0, -0.1, -1.0)``.
    """
    q_augmentation = 0.0
    if 1 in flags:
        reward = adjust_signal(
            reward, neural_signal, clf_probs=clf_probs, means=means, beta=beta
        )
    if 3 in flags:
        q_augmentation = adjust_signal(
            0.0, neural_signal, clf_probs=clf_probs, beta=beta
        )

    priority = td_priority(
        agent,
        algorithm,
        reward,
        action,
        state,
        next_state,
        done=done,
        goal=goal,
        q_augmentation=q_augmentation,
        buffer_type=buffer_type,
    )
    if 2 in flags:
        priority = adjust_signal(
            abs(float(priority)),
            neural_signal,
            clf_probs=clf_probs,
            beta=beta,
        )
        priority = abs(float(priority))

    return float(reward), float(priority), float(q_augmentation)

def get_neural_signal(clf, features=None, participant=None, raw_window=None):
    """Get neural signal and classification probabilities.

    Prefer ``raw_window`` [T, C] when ``clf`` is an eval-compatible
    ``RobustWindowDecoder`` / ``SubjectDecoderBank`` so robust scaling +
    features match the within-subject eval pipeline.
    """
    if participant is not None and hasattr(clf, "set_participant"):
        clf.set_participant(participant)

    if raw_window is not None:
        Xraw = np.asarray(raw_window, dtype=float)
        if participant is not None and hasattr(clf, "predict_raw_for"):
            classification = clf.predict_raw_for(Xraw, participant)[0]
            try:
                probs = clf.predict_proba_raw_for(Xraw, participant)[0]
            except Exception:
                probs = "regression"
            return classification, probs
        if hasattr(clf, "predict_raw"):
            classification = clf.predict_raw(Xraw)[0]
            try:
                probs = clf.predict_proba_raw(Xraw)[0]
            except Exception:
                probs = "regression"
            return classification, probs

    if features is None:
        return 0.0, 0.0

    X = np.asarray(features)[None, :] if np.ndim(features) == 1 else np.asarray(features)

    if participant is not None and hasattr(clf, "predict_for"):
        classification = clf.predict_for(X, participant)[0]
        try:
            probs = clf.predict_proba_for(X, participant)[0]
        except Exception:
            probs = "regression"
        return classification, probs

    classification = clf.predict(X)[0]
    try:
        probs = clf.predict_proba(X)[0]
    except Exception:
        probs = "regression"

    return classification, probs


def classify_fnirs_at_time(
    clf,
    processor,
    timestamp,
    *,
    participant=None,
    window_duration_s: float = 8.0,
    fnirs_channels=None,
    granularity: str = "binary",
    buffer=None,
    shift: float = 0.0,
):
    """Eval-aligned classify with hemodynamic lag.

    For an event at ``timestamp``, features and pre-shifted labels are read from
    the window ending at ``timestamp + shift`` (brain at ``t`` ↔ label at
    ``t - shift``, matching ``build_windows`` / ``shift_labels_for_delay``).

    Returns
    -------
    neural_signal, clf_probs, y_true, scoreable
        ``scoreable`` is False when the window is incomplete or the label would
        be dropped under eval ambiguity rules (do not count toward OFFLINE F1).
    """
    from src.eval.channels import CHANNELS_8
    from src.models.decoder_bank import normalize_pid

    # Prefer channels the decoder was trained with (e.g. intensity-only / no DSphi).
    if fnirs_channels is not None:
        channels = list(fnirs_channels)
    elif hasattr(clf, "channels"):
        channels = list(clf.channels)
    elif hasattr(clf, "models") and participant is not None:
        m = clf.models.get(normalize_pid(participant))
        channels = list(getattr(m, "channels", None) or CHANNELS_8)
    else:
        channels = list(CHANNELS_8)

    lag = float(shift)
    raw_window = None
    if hasattr(processor, "get_fnirs_window"):
        raw_window = processor.get_fnirs_window(
            timestamp,
            window_duration_s=window_duration_s,
            fnirs_channels=channels,
            temporal_shift=lag,
        )

    # keep streaming buffer in sync for credit/smoothing (same delayed sample)
    if buffer is not None:
        fnirs_sample = processor.get_fnirs_sample(
            timestamp=timestamp, temporal_shift=lag, fnirs_channels=channels
        )
        buffer.add_sample(timestamp=timestamp, x=fnirs_sample, classification=0.0)

    if raw_window is None:
        return 0.0, 0.0, None, False

    neural_signal, clf_probs = get_neural_signal(
        features=None, clf=clf, participant=participant, raw_window=raw_window
    )
    if buffer is not None and len(buffer.classifications):
        buffer.classifications[-1] = neural_signal

    y_true, valid = processor.get_window_label(
        timestamp,
        window_duration_s=window_duration_s,
        granularity=granularity,
        temporal_shift=lag,
    )
    return neural_signal, clf_probs, y_true, bool(valid)


VALID_STATE_DECODER_SOURCES = {
    "state_window",
    "state_window_summary",
    "state_window_flatten",
    "state_window_mlp",
    "state_window_summary_mlp",
    "state_window_flatten_mlp",
    "state_window_single_frame",
    "state_window_single_frame_mlp",
}


def is_state_decoder_source(decoder_source: str | None) -> bool:
    """Return True when ``decoder_source`` selects a ``StateToWindowDecoder`` variant."""
    if decoder_source is None:
        return False
    src = str(decoder_source).lower().strip()
    return src in VALID_STATE_DECODER_SOURCES


def parse_state_decoder_config(decoder_source: str | None, cfg: dict | None = None) -> dict:
    """Parse ``experiment.decoder_source`` and Stage-1 options from ``cfg``.

    Supported ``experiment.decoder_source`` values:
      - ``fnirs`` (default): real fNIRS window decoder (holdout episodes only)
      - ``state_window``: multi-step ``StateToWindowDecoder`` (uses
        ``experiment.state_window_mode`` / ``mlp.window_mode``, default ``summary``)
      - ``state_window_summary`` / ``state_window_flatten``: multi-step Ridge
      - ``state_window_mlp`` / ``state_window_summary_mlp`` / ``state_window_flatten_mlp``: multi-step MLP
      - ``state_window_single_frame`` / ``state_window_single_frame_mlp``: single-frame Ridge / MLP
    """
    src = str(decoder_source or "fnirs").lower().strip()
    if src == "fnirs":
        return {
            "is_state": False,
            "single_frame": False,
            "window_mode": "summary",
            "regressor_type": "ridge",
            "hidden_layer_sizes": (128, 64),
        }
    if src not in VALID_STATE_DECODER_SOURCES:
        raise ValueError(
            f"Unknown experiment.decoder_source={decoder_source!r}. "
            f"Valid options: 'fnirs' or one of {sorted(VALID_STATE_DECODER_SOURCES)}."
        )

    exp_cfg = (cfg or {}).get("experiment", {})
    mlp_cfg = (cfg or {}).get("mlp", {})

    single_frame = "single_frame" in src
    if "summary" in src:
        window_mode = "summary"
    elif "flatten" in src:
        window_mode = "flatten"
    else:
        window_mode = str(
            exp_cfg.get("state_window_mode")
            or mlp_cfg.get("window_mode")
            or "summary"
        ).lower().strip()

    if src.endswith("_mlp") or "_mlp_" in src:
        regressor_type = "mlp"
    else:
        regressor_type = str(
            exp_cfg.get("state_regressor_type")
            or mlp_cfg.get("state_regressor_type")
            or "ridge"
        ).lower().strip()

    raw_hidden = mlp_cfg.get("state_hidden_layer_sizes", (128, 64))
    hidden_layer_sizes = tuple(int(h) for h in raw_hidden)
    return {
        "is_state": True,
        "single_frame": single_frame,
        "window_mode": window_mode,
        "regressor_type": regressor_type,
        "hidden_layer_sizes": hidden_layer_sizes,
    }


def _is_multi_step_state_clf(clf, decoder_source: str | None = None) -> bool:
    flag = getattr(clf, "is_multi_step_state_decoder", None)
    if flag is not None:
        return bool(flag)
    ws = getattr(clf, "window_steps", 0)
    if ws and int(ws) > 1:
        return True
    if decoder_source is not None and is_state_decoder_source(decoder_source):
        return "single_frame" not in str(decoder_source).lower()
    return False


def estimate_task_step_dt_s(task_df, default_dt_s: float = 0.106) -> float:
    """Estimate median positive intra-episode step period (seconds) from ``task_df``."""
    try:
        import pandas as pd

        if task_df is None or len(task_df) == 0 or "time" not in task_df.columns:
            return float(default_dt_s)
        sub = task_df[["participantKey", "episode", "time"]].dropna()
        if len(sub) < 2:
            return float(default_dt_s)
        t_col = pd.to_datetime(sub["time"], utc=True)
        tmp = sub.assign(_t=t_col).sort_values(["participantKey", "episode", "_t"])
        diffs = tmp.groupby(["participantKey", "episode"], sort=False)["_t"].diff().dt.total_seconds()
        pos = diffs[(diffs > 1e-4) & (diffs < 5.0)]
        if len(pos) > 0:
            return float(pos.median())
    except Exception:
        pass
    return float(default_dt_s)


def build_state_window_from_history(
    state_vecs: list[np.ndarray] | np.ndarray,
    times_s: list[float] | np.ndarray,
    *,
    window_s: float = 6.0,
    rate_hz: float = 5.2,
) -> np.ndarray:
    """Resample an episode's state history up to current step onto ``[window_steps, state_dim]``.

    Matches ``_match_windows_to_episode_state_windows`` in ``src/models/state_window_decoder.py``:
    samples ``window_steps = round(window_s * rate_hz)`` uniform grid points over
    ``[t_end - window_s, t_end)`` using zero-order hold and left-clamping to step 0.
    """
    ep_mat = np.asarray(state_vecs, dtype=np.float64)
    if ep_mat.ndim == 1:
        ep_mat = ep_mat[None, :]
    t_arr = np.asarray(times_s, dtype=np.float64).ravel()
    window_steps = max(2, int(round(float(window_s) * float(rate_hz))))
    if len(ep_mat) == 1 or len(t_arr) <= 1:
        return np.repeat(ep_mat[:1], window_steps, axis=0)

    t_end = float(t_arr[-1])
    grid_t = (t_end - float(window_s)) + (np.arange(window_steps, dtype=np.float64) / float(rate_hz))
    pos = np.searchsorted(t_arr, grid_t, side="right") - 1
    pos = np.clip(pos, 0, len(ep_mat) - 1)
    return ep_mat[pos]


def build_episode_state_windows(
    state_vecs: list[np.ndarray] | np.ndarray,
    times_s: list[float] | np.ndarray,
    *,
    window_s: float = 6.0,
    rate_hz: float = 5.2,
) -> np.ndarray:
    """Vectorized ``[T_ep, window_steps, state_dim]`` state-window builder for a full episode."""
    ep_mat = np.asarray(state_vecs, dtype=np.float64)
    if ep_mat.ndim == 1:
        ep_mat = ep_mat[None, :]
    t_arr = np.asarray(times_s, dtype=np.float64).ravel()
    n_steps = len(ep_mat)
    window_steps = max(2, int(round(float(window_s) * float(rate_hz))))
    offsets = np.arange(window_steps, dtype=np.float64) / float(rate_hz)
    # [T_ep, window_steps]
    grid_t = (t_arr[:, None] - float(window_s)) + offsets[None, :]
    pos = np.searchsorted(t_arr, grid_t, side="right") - 1
    max_idx = np.arange(n_steps, dtype=np.int64)[:, None]
    pos = np.clip(pos, 0, max_idx)
    return ep_mat[pos]


def _predict_state_clf_batch(clf, state_input: np.ndarray, *, participant=None):
    """Run ``clf`` in one pass on ``state_input`` (``[N, D]`` or ``[N, W, D]``)."""
    if participant is not None and hasattr(clf, "set_participant"):
        clf.set_participant(participant)
    if hasattr(clf, "predict_state_and_proba"):
        return clf.predict_state_and_proba(state_input, participant=participant)
    if hasattr(clf, "predict_with_features"):
        y_pred, proba, _ = clf.predict_with_features(state_input, participant=participant)
        return y_pred, proba
    if hasattr(clf, "predict_state"):
        signals = clf.predict_state(state_input, participant=participant)
        try:
            probs = clf.predict_proba_state(state_input, participant=participant)
        except Exception:
            probs = "regression"
        return signals, probs
    signals = clf.predict(state_input, participant=participant)
    try:
        probs = clf.predict_proba(state_input, participant=participant)
    except Exception:
        probs = "regression"
    return signals, probs


def classify_state_at_time(
    clf,
    *,
    rows,
    step_idx,
    processor,
    timestamp,
    decoder_source: str = "state_window",
    participant=None,
    window_duration_s: float = 8.0,
    fnirs_rate_hz: float = 5.2,
    fnirs_channels=None,
    granularity: str = "binary",
    buffer=None,
    shift: float = 0.0,
    require_goal: bool | None = None,
):
    """Eval-aligned classification with either single-frame or multi-step ``StateToWindowDecoder``.

    - For ``state_window_single_frame*``: feeds the ``[state_dim]`` state at ``step_idx``.
    - For ``state_window*`` (summary / flatten): resamples the episode's ``[0 .. step_idx]``
      state trajectory onto ``[window_steps, state_dim]`` matching training.

    Returns ``(signal, probs, y_true, scoreable)`` matching :func:`classify_fnirs_at_time`.
    """
    import pandas as pd
    from src.models.state_window_decoder_single_frame import extract_row_state

    if rows is None or step_idx is None:
        raise ValueError("classify_state_at_time requires rows and step_idx")

    has_goal = "desired_goal" in rows.columns
    if require_goal is None:
        cond = rows["condition"].iloc[step_idx] if "condition" in rows.columns else None
        require_goal = cond is not None and str(cond).strip().upper().startswith("R")

    multi_step = _is_multi_step_state_clf(clf, decoder_source)
    if multi_step:
        valid_vecs: list[np.ndarray] = []
        valid_t_s: list[float] = []
        t0_ts = None
        for k in range(int(step_idx) + 1):
            s_k = rows["states"].iloc[k]
            g_k = rows["desired_goal"].iloc[k] if has_goal else None
            v_k = extract_row_state(s_k, g_k, require_goal=bool(require_goal))
            if v_k is None:
                continue
            t_k = pd.to_datetime(rows["time"].iloc[k], utc=True)
            if pd.isna(t_k):
                continue
            if t0_ts is None:
                t0_ts = t_k
            valid_vecs.append(v_k)
            valid_t_s.append(float((t_k - t0_ts).total_seconds()))
        if not valid_vecs:
            return 0.0, 0.0, None, False
        win_s = float(getattr(clf, "window_s", window_duration_s))
        rate = float(getattr(clf, "rate_hz", fnirs_rate_hz))
        state_win = build_state_window_from_history(
            valid_vecs, valid_t_s, window_s=win_s, rate_hz=rate
        )
        state_input = state_win[None, :, :]
    else:
        s_val = rows["states"].iloc[step_idx]
        g_val = rows["desired_goal"].iloc[step_idx] if has_goal else None
        state_vec = extract_row_state(s_val, g_val, require_goal=bool(require_goal))
        if state_vec is None:
            return 0.0, 0.0, None, False
        state_input = state_vec[None, :]

    signals, probs_batch = _predict_state_clf_batch(
        clf, state_input, participant=participant
    )
    signal = signals[0]
    probs = probs_batch if isinstance(probs_batch, str) else probs_batch[0]

    # Keep the smoothing buffer in sync (same delayed sample fNIRS path uses).
    if buffer is not None:
        from src.eval.channels import CHANNELS_8

        channels = list(fnirs_channels) if fnirs_channels else list(CHANNELS_8)
        sample = processor.get_fnirs_sample(
            timestamp=timestamp, temporal_shift=shift, fnirs_channels=channels
        )
        if hasattr(buffer, "channels"):
            missing = [c for c in buffer.channels if c not in sample.index]
            if missing:
                sample = sample.reindex(list(buffer.channels))
        buffer.add_sample(timestamp=timestamp, x=sample, classification=0.0)
        if len(buffer.classifications):
            buffer.classifications[-1] = signal

    y_true, valid = processor.get_window_label(
        timestamp,
        window_duration_s=window_duration_s,
        granularity=granularity,
        temporal_shift=shift,
    )
    return signal, probs, y_true, bool(valid)


def classify_online_state_step(
    clf,
    *,
    state,
    desired_goal=None,
    ep_state_history: list[np.ndarray],
    ep_time_history: list[float],
    step_time_s: float,
    decoder_source: str = "state_window",
    window_duration_s: float = 6.0,
    fnirs_rate_hz: float = 5.2,
    buffer=None,
):
    """Classify a single online RL simulator step using ``StateToWindowDecoder``."""
    s_arr = np.asarray(state, dtype=np.float64).ravel()
    if desired_goal is not None:
        g_arr = np.asarray(desired_goal, dtype=np.float64).ravel()
        step_vec = np.concatenate([s_arr, g_arr])
    else:
        step_vec = s_arr

    ep_state_history.append(step_vec)
    ep_time_history.append(float(step_time_s))

    if _is_multi_step_state_clf(clf, decoder_source):
        win_s = float(getattr(clf, "window_s", window_duration_s))
        rate = float(getattr(clf, "rate_hz", fnirs_rate_hz))
        state_win = build_state_window_from_history(
            ep_state_history, ep_time_history, window_s=win_s, rate_hz=rate
        )
        state_input = state_win[None, :, :]
    else:
        state_input = step_vec[None, :]

    signals, probs_batch = _predict_state_clf_batch(
        clf, state_input, participant=None
    )
    signal = signals[0]
    probs = probs_batch if isinstance(probs_batch, str) else probs_batch[0]

    if buffer is not None:
        buffer.classifications.append(signal)
    return signal, probs


def augment_online_robot_episode(
    online_ep: dict,
    *,
    clf,
    ml,
    agent,
    flags: list,
    means: tuple,
    beta: float,
    granularity: str,
    buffer,
    smoothing_window_size: int = 1,
    noise: float = 0.0,
    buffer_type: str = "PER",
    decoder_source: str = "state_window",
    window_duration_s: float = 6.0,
    fnirs_rate_hz: float = 5.2,
    step_dt_s: float = 0.106,
) -> float:
    """Batch-predict neural signals across an online Fetch episode and apply neuro-augmentation."""
    n_steps = len(online_ep["state"])
    if n_steps == 0 or 0 in flags:
        return float(sum(online_ep["reward"]))

    state_vecs = np.hstack(
        [
            np.asarray(online_ep["state"], dtype=np.float64),
            np.asarray(online_ep["desired_goal"], dtype=np.float64),
        ]
    )
    times_s = np.arange(n_steps, dtype=np.float64) * float(step_dt_s)

    if _is_multi_step_state_clf(clf, decoder_source):
        win_s = float(getattr(clf, "window_s", window_duration_s))
        rate = float(getattr(clf, "rate_hz", fnirs_rate_hz))
        batch_input = build_episode_state_windows(
            state_vecs, times_s, window_s=win_s, rate_hz=rate
        )
    else:
        batch_input = state_vecs

    signals, probs_batch = _predict_state_clf_batch(
        clf, batch_input, participant=None
    )
    is_cont = str(granularity)[0].lower() == "c"

    if buffer is not None:
        buffer.clear()

    total_reward = 0.0
    for t in range(n_steps):
        sig_t = signals[t]
        if is_cont or isinstance(probs_batch, str):
            probs_t = "regression"
        else:
            probs_t = probs_batch[t]

        if buffer is not None:
            buffer.classifications.append(sig_t)
            smoothed_sig = buffer.get_neural_credit(
                granularity=granularity, X=max(1, int(smoothing_window_size))
            )
        else:
            smoothed_sig = float(sig_t) if is_cont else int(sig_t)

        if noise > 0.0 and ml is not None:
            smoothed_sig = ml.noisy_output(
                clf, smoothed_sig, granularity, flip_rate=noise
            )

        rew_t, prio_t, q_aug_t = neuro_augment_transition(
            float(online_ep["reward"][t]),
            neural_signal=smoothed_sig,
            clf_probs=probs_t,
            means=means,
            beta=beta,
            flags=flags,
            agent=agent,
            algorithm="DDPG",
            action=online_ep["action"][t],
            state=online_ep["state"][t],
            next_state=online_ep["next_state"][t],
            done=online_ep["done"][t],
            goal=online_ep["desired_goal"][t],
            buffer_type=buffer_type,
        )
        online_ep["reward"][t] = rew_t
        online_ep["transition_priority"][t] = prio_t
        online_ep["q_augmentation"][t] = q_aug_t
        total_reward += rew_t

    return total_reward


def classify_neural_at_time(
    clf,
    *,
    decoder_source: str,
    processor,
    timestamp,
    rows=None,
    step_idx=None,
    participant=None,
    window_duration_s: float = 8.0,
    fnirs_rate_hz: float = 5.2,
    fnirs_channels=None,
    granularity: str = "binary",
    buffer=None,
    shift: float = 0.0,
    require_goal: bool | None = None,
):
    """Dispatch to the fNIRS-window or state-to-window decoder path."""
    if is_state_decoder_source(decoder_source):
        return classify_state_at_time(
            clf,
            rows=rows,
            step_idx=step_idx,
            processor=processor,
            timestamp=timestamp,
            decoder_source=decoder_source,
            participant=participant,
            window_duration_s=window_duration_s,
            fnirs_rate_hz=fnirs_rate_hz,
            fnirs_channels=fnirs_channels,
            granularity=granularity,
            buffer=buffer,
            shift=shift,
            require_goal=require_goal,
        )
    return classify_fnirs_at_time(
        clf,
        processor,
        timestamp,
        participant=participant,
        window_duration_s=window_duration_s,
        fnirs_channels=fnirs_channels,
        granularity=granularity,
        buffer=buffer,
        shift=shift,
    )


# Evaluates the agent on the Lunar nad Flappy environments
def evaluate(env, agent, steps=600, episodes=20, domain_key=None, random_seed=0):
    """
    Agent evaluation function
    """
    rewards = []
    successes = 0
    np.random.seed(random_seed)
    seed =np.random.randint(0, 1000000)
    for i in range(episodes):

        ep_reward = 0.0

        if domain_key == "F":
            state, _  = env.reset(seed=seed)
        else:
            state = env.reset(seed=seed)

        final_win = False
        for idx_step in range(steps):
            action, _ = agent.chooseAction(state, epsilon=0)

            if domain_key == "F":
                state, reward, done, win, info = env.step(action)
                if info['score'] >= 10:
                    #done = True
                    final_win = True
            else:
                state, reward, done, win = env.step(action)
                final_win = win
            
            ep_reward += reward
            if done or idx_step == steps-1:
                if final_win:
                    successes += 1
                break
        
        seed += 1
        rewards.append(ep_reward)
    return np.array(rewards), successes/episodes

# Evaluates the DDPG agent on the Fetch environment
def evaluate_fetch(env, agent, steps=50, episodes=20, random_seed=0):
    """Evaluate DDPG on a goal-conditioned Fetch env (dict observations)."""
    successes = 0
    np.random.seed(random_seed)
    seed = np.random.randint(0, 1000000)
    rewards = []

    for _ in range(episodes):
        obs, _ = env.reset(seed=seed)
        ep_reward = 0.0
        for _ in range(steps):
            action = agent.choose_action(
                obs["observation"],
                obs["desired_goal"],
                train_mode=False,
            )
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            if terminated or truncated:
                break
        successes += int(float(info.get("is_success", 0.0)))
        seed += 1
        rewards.append(ep_reward)
    return successes / max(episodes, 1), np.array(rewards)
    
# Loads the checkpoint for the agent
def torch_load_checkpoint(path: str, map_location=None):
    kwargs = {}
    if map_location is not None:
        kwargs["map_location"] = map_location
    try:
        return torch.load(path, weights_only=False, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)