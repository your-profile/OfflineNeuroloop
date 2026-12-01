#!/usr/bin/env python3
"""65/35 train-only lag pick with Elastic Net logistic regression.

embargo_s = temporal_shift; lags 1–10s; metric = macro-F1; ±0.5s check.
Also reports which window features have the largest |coefficients|.
"""

from __future__ import annotations

import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from trial import (  # noqa: E402
    _episode_table,
    _keys,
    _resolve_data_roots,
    _split_per_subject,
)
from src.eval.channels import CHANNELS_8, PAIRS_8  # noqa: E402
from src.eval.data import list_pids  # noqa: E402
from src.models.decoder_bank import normalize_pid  # noqa: E402
from src.models.eval_compatible import prepare_subject_eval_arrays  # noqa: E402
from src.neural.loader import DataLoader  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_DATA = "/Users/juliasantaniello/Desktop/fNIRS-2-RL/Experiment/ParticipantData"
FRAC, WIN, STEP, SEED = 0.65, 8.0, 1.0, 42
INNER_FRAC = 0.70
LAG_GRID = [round(x * 0.5, 1) for x in range(2, 21)]  # 1.0 .. 10.0


def feature_names(channels=CHANNELS_8, pairs=PAIRS_8) -> list[str]:
    names = []
    names += [f"mean:{c}" for c in channels]
    names += [f"sd:{c}" for c in channels]
    names += [f"slope:{c}" for c in channels]
    names += [f"hs:{a}+{b}" for a, b in pairs]
    names += [f"hd:{a}-{b}" for a, b in pairs]
    return names


FEATURE_NAMES = feature_names()


def make_elasticnet():
    # Elastic Net = L1 + L2; coefficients comparable after StandardScaler
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    penalty="elasticnet",
                    solver="saga",
                    l1_ratio=0.5,
                    C=1.0,
                    max_iter=5000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def split_eps(task_df, fraction, seed):
    return _split_per_subject(_episode_table(task_df), fraction, seed, task_df=task_df)


def inner_train_tune_keys(dec_eps_pid, task_df, inner_frac):
    g = dec_eps_pid.copy()
    if len(g) < 2:
        return _keys(g), set()
    starts = []
    for _, row in g.iterrows():
        m = (
            (task_df["participantKey"].astype(str) == str(row["participantKey"]))
            & (pd.to_numeric(task_df["episode"], errors="coerce") == int(row["episode"]))
        )
        t = pd.to_datetime(task_df.loc[m, "time"], utc=True)
        starts.append(t.min() if len(t) else pd.NaT)
    g = g.assign(_start=starts).sort_values("_start")
    n_fit = max(1, min(int(round(len(g) * inner_frac)), len(g) - 1))
    return _keys(g.iloc[:n_fit]), _keys(g.iloc[n_fit:])


def score_and_coefs(arrays):
    F, y, T, tr, sel = arrays["F"], arrays["y"], arrays["T"], arrays["tr"], arrays["is_sel"]
    if tr.sum() < 15 or len(np.unique(y[tr])) < 2:
        return None
    if sel.sum() < 8 or len(np.unique(y[sel])) < 2:
        return None
    if F.shape[1] != len(FEATURE_NAMES):
        # still score, but skip named coefs
        names = [f"f{i}" for i in range(F.shape[1])]
    else:
        names = FEATURE_NAMES

    idx = np.flatnonzero(sel)
    idx = idx[np.argsort(T[idx])]
    yt = y[idx].astype(int)
    model = make_elasticnet()
    model.fit(F[tr], y[tr].astype(int))
    yp = model.predict(F[idx]).astype(int)
    f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    coef = model.named_steps["clf"].coef_.ravel()
    return dict(
        f1=f1,
        n_tr=int(tr.sum()),
        n_te=int(sel.sum()),
        coef=coef,
        feature_names=names,
    )


def eval_lag(pid, condition, processed, labeled, task_df, fit_keys, te_keys, lag, want_coef=False):
    lag = float(lag)
    arrays, err = prepare_subject_eval_arrays(
        pid,
        [condition],
        processed,
        labeled,
        task_df,
        fit_keys,
        te_keys,
        granularity="binary",
        window_s=WIN,
        step_s=STEP,
        embargo_s=lag,
        rate_hz=5.2,
        temporal_shift=lag,
        channels=list(CHANNELS_8),
        pairs=list(PAIRS_8),
    )
    if arrays is None:
        return None
    out = score_and_coefs(arrays)
    if out is None:
        return None
    if not want_coef:
        out = {k: v for k, v in out.items() if k not in ("coef", "feature_names")}
    return out


def pick_lag_train_only(pid, condition, processed, labeled, task_df, dec_eps):
    grp = dec_eps[dec_eps.pid == pid]
    if len(grp) < 2:
        return None, {}
    fit_keys, tune_keys = inner_train_tune_keys(grp, task_df, INNER_FRAC)
    if not tune_keys:
        return None, {}
    scores = {}
    best_lag, best_f1 = None, -np.inf
    for lag in LAG_GRID:
        r = eval_lag(pid, condition, processed, labeled, task_df, fit_keys, tune_keys, lag)
        if r is None or r["f1"] != r["f1"]:
            continue
        scores[lag] = r
        if r["f1"] > best_f1:
            best_f1, best_lag = r["f1"], lag
    return best_lag, scores


def main() -> int:
    data_path = os.environ.get("DATA_PATH", DEFAULT_DATA)
    processed, labeled, task_dir = _resolve_data_roots(data_path)

    print(
        "Protocol: ElasticNet logistic | 65/35 | window=8s | lags 1–10 | "
        "embargo=temporal_shift | metric=macro-F1"
    )
    print("Lag pick: argmax tune F1 on inner 70/30 of TRAIN; ±0.5s on outer selection\n")

    rows = []
    coef_rows = []

    for task, condition in (("Passive", "RW"), ("Active", "RP")):
        all_pids = [normalize_pid(p) for p in list_pids(processed, labeled, condition)]
        loader = DataLoader(
            fnirs_data_source_path=processed,
            task_data_source_path=task_dir,
            labeled_data_source_path=labeled,
            participant_list=[int(p) if str(p).isdigit() else p for p in all_pids],
            conditions_list=[condition],
        )
        task_df = loader.load_task()
        dec, sel = split_eps(task_df, FRAC, SEED)

        print("=" * 92)
        print(f"Robot {task} ({condition}) — Elastic Net macro-F1")
        print("=" * 92)
        print(
            f"{'pid':>4}  {'lag*':>5}  {'tune_F1':>8}  {'sel_F1':>8}  "
            f"{'L-0.5':>5}  {'F1-0.5':>8}  {'L+0.5':>5}  {'F1+0.5':>8}  "
            f"{'≥0.55':>5}  {'±ok':>6}"
        )

        for pid in all_pids:
            lag, tune_scores = pick_lag_train_only(
                pid, condition, processed, labeled, task_df, dec
            )
            if lag is None:
                print(f"{int(pid):4d}  skip (cannot pick lag on train)")
                continue

            fit_keys = _keys(dec[dec.pid == pid])
            sel_keys = _keys(sel[sel.pid == pid])
            lag_m = max(1.0, round(lag - 0.5, 1))
            lag_p = min(10.0, round(lag + 0.5, 1))

            sel_r = eval_lag(
                pid, condition, processed, labeled, task_df, fit_keys, sel_keys, lag, want_coef=True
            )
            sel_m = eval_lag(
                pid, condition, processed, labeled, task_df, fit_keys, sel_keys, lag_m
            )
            sel_p = eval_lag(
                pid, condition, processed, labeled, task_df, fit_keys, sel_keys, lag_p
            )

            def ff(r):
                return "    —   " if (r is None or r.get("f1") != r.get("f1")) else f"{r['f1']:8.3f}"

            flag = "—"
            if sel_r and sel_r["f1"] == sel_r["f1"]:
                flag = "YES" if sel_r["f1"] >= 0.55 else "no"

            pm_ok = "—"
            if sel_r and sel_r["f1"] == sel_r["f1"]:
                neigh = []
                if sel_m and sel_m["f1"] == sel_m["f1"] and lag_m != lag:
                    neigh.append(sel_m["f1"])
                if sel_p and sel_p["f1"] == sel_p["f1"] and lag_p != lag:
                    neigh.append(sel_p["f1"])
                if neigh:
                    spike = all(sel_r["f1"] > n + 0.10 for n in neigh)
                    pm_ok = "spike" if spike else "smooth"
                else:
                    pm_ok = "n/a"

            print(
                f"{int(pid):4d}  {lag:5.1f}  {tune_scores[lag]['f1']:8.3f}  {ff(sel_r)}  "
                f"{lag_m:5.1f}  {ff(sel_m)}  {lag_p:5.1f}  {ff(sel_p)}  {flag:>5}  {pm_ok:>6}"
            )

            rows.append(
                dict(
                    task=task,
                    pid=int(pid),
                    model="ElasticNetLogistic",
                    chosen_lag=lag,
                    embargo_eq_shift=True,
                    tune_f1=tune_scores[lag]["f1"],
                    sel_f1=None if not sel_r else sel_r["f1"],
                    lag_m=lag_m,
                    lag_m_f1=None if not sel_m else sel_m["f1"],
                    lag_p=lag_p,
                    lag_p_f1=None if not sel_p else sel_p["f1"],
                    pass_055=flag,
                    pm_check=pm_ok,
                )
            )

            if sel_r is not None and "coef" in sel_r:
                for name, c in zip(sel_r["feature_names"], sel_r["coef"]):
                    coef_rows.append(
                        dict(
                            task=task,
                            pid=int(pid),
                            chosen_lag=lag,
                            feature=name,
                            coef=float(c),
                            abs_coef=float(abs(c)),
                        )
                    )

        # per-task top features by mean |coef| across subjects (at chosen lag)
        cdf = pd.DataFrame([r for r in coef_rows if r["task"] == task])
        if not cdf.empty:
            ranked = (
                cdf.groupby("feature")["abs_coef"]
                .agg(["mean", "median", "std", "count"])
                .sort_values("mean", ascending=False)
            )
            print(f"\nTop features by mean |coef| across {task} subjects (chosen lag, scaled feats):")
            for i, (feat, r) in enumerate(ranked.head(12).iterrows(), 1):
                # mean signed coef for direction
                signed = cdf.loc[cdf.feature == feat, "coef"].mean()
                print(
                    f"  {i:2d}. {feat:28s}  mean|β|={r['mean']:.3f}  "
                    f"mean β={signed:+.3f}  n={int(r['count'])}"
                )

    df = pd.DataFrame(rows)
    coef_df = pd.DataFrame(coef_rows)

    print("\n" + "=" * 92)
    print("SUMMARY — Elastic Net, embargo=shift, macro-F1")
    print("=" * 92)
    for task, g in df.groupby("task"):
        ok = g.dropna(subset=["sel_f1"])
        print(f"\n{task}: preferred lags")
        print("  " + ", ".join(f"{int(r.pid)}:{r.chosen_lag:.1f}s" for r in g.itertuples()))
        print(f"  lag mean={g['chosen_lag'].mean():.2f}s  median={g['chosen_lag'].median():.1f}s")
        print(f"  mean tune_F1={g['tune_f1'].mean():.3f}  mean sel_F1={ok['sel_f1'].mean():.3f}")
        print(f"  pass sel_F1≥0.55: {(ok['sel_f1']>=0.55).sum()}/{len(ok)}")
        print(
            f"  ±0.5s mean sel_F1: -0.5={ok['lag_m_f1'].mean():.3f}  "
            f"center={ok['sel_f1'].mean():.3f}  +0.5={ok['lag_p_f1'].mean():.3f}"
        )

    if not coef_df.empty:
        print("\nOverall top features (Passive+Active pooled, mean |β|):")
        ranked = (
            coef_df.groupby("feature")["abs_coef"]
            .mean()
            .sort_values(ascending=False)
        )
        for i, (feat, m) in enumerate(ranked.head(15).items(), 1):
            signed = coef_df.loc[coef_df.feature == feat, "coef"].mean()
            print(f"  {i:2d}. {feat:28s}  mean|β|={m:.3f}  mean β={signed:+.3f}")

    out = REPO_ROOT / "results" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"train_only_lag_pick_65_35_ElasticNet_F1_Robot_{stamp}.csv"
    coef_path = out / f"elasticnet_feature_coefs_Robot_{stamp}.csv"
    df.to_csv(path, index=False)
    coef_df.to_csv(coef_path, index=False)
    print(f"\nSaved → {path}")
    print(f"Coefs → {coef_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
