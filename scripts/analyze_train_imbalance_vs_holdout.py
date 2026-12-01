#!/usr/bin/env python3
"""Correlate train class size / imbalance with 65–35 holdout selection score.

For each Robot Passive (RW) / Active (RP) participant:
  - time-ordered 65% decoder / 35% selection holdout (same as screen_rw_holdout)
  - fit binary LDA on train windows after embargo
  - record train class counts + imbalance, vs holdout macro-F1

Reports Pearson / Spearman correlations of selection F1 with:
  n_train, n_min, n_maj, minority_frac, imbalance_ratio (= maj/min).

Example:
  python scripts/analyze_train_imbalance_vs_holdout.py
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from trial import (  # noqa: E402
    _episode_table,
    _holdout_f1,
    _keys,
    _resolve_data_roots,
    _split_per_subject,
)
from src.eval.channels import CHANNELS_8, PAIRS_8  # noqa: E402
from src.eval.data import list_pids  # noqa: E402
from src.models.decoder_bank import normalize_pid  # noqa: E402
from src.models.eval_compatible import (  # noqa: E402
    prepare_subject_eval_arrays,
    train_subject_eval_decoder,
)
from src.neural.loader import DataLoader  # noqa: E402

DEFAULT_DATA = "/Users/juliasantaniello/Desktop/fNIRS-2-RL/Experiment/ParticipantData"

TASKS = (
    ("Passive", "RW"),
    ("Active", "RP"),
)


def _class_stats(y: np.ndarray) -> dict:
    y = np.asarray(y)
    vals, counts = np.unique(y, return_counts=True)
    # binary labels expected 0/1; fall back to sorted unique
    count_map = {float(v): int(c) for v, c in zip(vals, counts)}
    n0 = int(count_map.get(0.0, 0))
    n1 = int(count_map.get(1.0, 0))
    if n0 + n1 == 0 and len(counts) >= 2:
        n0, n1 = int(counts[0]), int(counts[1])
    n_min = min(n0, n1) if (n0 + n1) else 0
    n_maj = max(n0, n1) if (n0 + n1) else 0
    n = n0 + n1
    minority_frac = (n_min / n) if n else np.nan
    # maj/min; 1.0 = balanced; large = imbalanced. undefined if n_min==0
    imbalance_ratio = (n_maj / n_min) if n_min > 0 else np.nan
    return dict(
        n_class0=n0,
        n_class1=n1,
        n_min=n_min,
        n_maj=n_maj,
        minority_frac=minority_frac,
        imbalance_ratio=imbalance_ratio,
        abs_balance_dev=abs(0.5 - minority_frac) if n else np.nan,
    )


def _corr(x, y, name: str) -> dict:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return dict(feature=name, n=int(m.sum()), pearson_r=np.nan, pearson_p=np.nan,
                    spearman_r=np.nan, spearman_p=np.nan)
    pr, pp = pearsonr(x[m], y[m])
    sr, sp = spearmanr(x[m], y[m])
    return dict(
        feature=name,
        n=int(m.sum()),
        pearson_r=float(pr),
        pearson_p=float(pp),
        spearman_r=float(sr),
        spearman_p=float(sp),
    )


def run_task(
    *,
    task: str,
    condition: str,
    data_path: str,
    fraction: float,
    window_s: float,
    step_s: float,
    shift_s: float,
    embargo_s: float,
    seed: int,
) -> pd.DataFrame:
    processed, labeled, task_dir = _resolve_data_roots(data_path)
    all_pids = [normalize_pid(pid) for pid in list_pids(processed, labeled, condition)]
    if not all_pids:
        print(f"[{task}] no pids for {condition}")
        return pd.DataFrame()

    print(
        f"\n=== {task} ({condition})  train_frac={fraction}  "
        f"window={window_s} step={step_s} shift={shift_s} embargo={embargo_s} ==="
    )
    loader = DataLoader(
        fnirs_data_source_path=processed,
        task_data_source_path=task_dir,
        labeled_data_source_path=labeled,
        participant_list=[int(pid) if str(pid).isdigit() else pid for pid in all_pids],
        conditions_list=[condition],
    )
    task_df = loader.load_task()
    episode_ids = _episode_table(task_df)
    dec_eps, agent_eps = _split_per_subject(
        episode_ids, fraction, seed, task_df=task_df
    )

    rows: list[dict] = []
    for pid in all_pids:
        grp = dec_eps[dec_eps.pid == pid]
        agrp = agent_eps[agent_eps.pid == pid]
        n_dec, n_rl = int(len(grp)), int(len(agrp))
        base = dict(
            domain="Robot",
            task=task,
            condition=condition,
            pid=pid,
            decoder_fraction=fraction,
            n_decoder_episodes=n_dec,
            n_rl_episodes=n_rl,
        )
        if grp.empty:
            rows.append({**base, "error": "no decoder episodes"})
            continue

        decoder_keys = _keys(grp)
        agent_keys = _keys(agrp) if n_rl else set()

        arrays, err = prepare_subject_eval_arrays(
            pid,
            [condition],
            processed,
            labeled,
            task_df,
            decoder_keys,
            agent_keys,
            granularity="binary",
            window_s=window_s,
            step_s=step_s,
            embargo_s=embargo_s,
            rate_hz=5.2,
            temporal_shift=shift_s,
            channels=list(CHANNELS_8),
            pairs=list(PAIRS_8),
        )
        if arrays is None:
            rows.append({**base, "error": str(err.get("error", err))})
            print(f"  pid={pid} skip: {err.get('error', err)}")
            continue

        y_tr = arrays["y"][arrays["tr"]]
        y_sel = arrays["y"][arrays["is_sel"]]
        stats = _class_stats(y_tr)
        sel_stats = _class_stats(y_sel)
        sel_stats = {f"holdout_{k}": v for k, v in sel_stats.items()}

        clf, report = train_subject_eval_decoder(
            pid,
            [condition],
            processed,
            labeled,
            task_df,
            decoder_keys=decoder_keys,
            agent_keys=agent_keys,
            granularity="binary",
            window_s=window_s,
            step_s=step_s,
            embargo_s=embargo_s,
            rate_hz=5.2,
            temporal_shift=shift_s,
            channels=list(CHANNELS_8),
            pairs=list(PAIRS_8),
            seed=seed,
        )
        if clf is None:
            rows.append({**base, **stats, **sel_stats, "error": str(report.get("error", report))})
            print(f"  pid={pid} skip: {report.get('error', report)}")
            continue

        f1 = _holdout_f1(report)
        auc = report.get("holdout_auc")
        row = {
            **base,
            **stats,
            **sel_stats,
            "n_train": report.get("n_train"),
            "n_holdout": report.get("n_holdout"),
            "n_embargo_dropped": report.get("n_embargo_dropped"),
            "holdout_f1": f1,
            "holdout_auc": auc,
            "poor_lt_055": (f1 is not None and f1 < 0.55),
            "error": None,
        }
        rows.append(row)
        print(
            f"  pid={pid}  n_train={row['n_train']}  "
            f"n0={stats['n_class0']} n1={stats['n_class1']}  "
            f"min_frac={stats['minority_frac']:.3f}  imb={stats['imbalance_ratio']:.2f}  "
            f"F1={f1:.3f}" if f1 is not None else
            f"  pid={pid}  n_train={row['n_train']}  F1=None"
        )

    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, label: str) -> pd.DataFrame:
    ok = df[df["holdout_f1"].notna()].copy()
    print(f"\n----- {label}: n_scored={len(ok)} / {len(df)} -----")
    if ok.empty:
        print("  no scored participants")
        return pd.DataFrame()

    print(
        ok[
            [
                "pid",
                "n_train",
                "n_class0",
                "n_class1",
                "n_min",
                "minority_frac",
                "imbalance_ratio",
                "holdout_f1",
                "poor_lt_055",
            ]
        ]
        .sort_values("holdout_f1")
        .to_string(index=False)
    )

    y = ok["holdout_f1"].to_numpy(dtype=float)
    features = [
        "n_train",
        "n_min",
        "n_maj",
        "n_class0",
        "n_class1",
        "minority_frac",
        "imbalance_ratio",
        "abs_balance_dev",
    ]
    corr_rows = []
    print("\nCorrelations with holdout_f1 (higher F1 = better selection):")
    print(f"{'feature':20s}  {'n':>3s}  {'Pearson r':>10s}  {'p':>8s}  {'Spearman ρ':>10s}  {'p':>8s}")
    for feat in features:
        if feat not in ok.columns:
            continue
        x = ok[feat].to_numpy(dtype=float)
        c = _corr(x, y, feat)
        corr_rows.append(c)
        print(
            f"{c['feature']:20s}  {c['n']:3d}  "
            f"{c['pearson_r']:10.3f}  {c['pearson_p']:8.4f}  "
            f"{c['spearman_r']:10.3f}  {c['spearman_p']:8.4f}"
        )

    # poor vs good group comparison
    poor = ok[ok["poor_lt_055"] == True]  # noqa: E712
    good = ok[ok["poor_lt_055"] == False]  # noqa: E712
    print(f"\nGroup means: poor F1<0.55 (n={len(poor)}) vs pass F1≥0.55 (n={len(good)})")
    for feat in ("n_train", "n_min", "minority_frac", "imbalance_ratio"):
        if poor.empty or good.empty:
            break
        print(
            f"  {feat:18s}  poor={poor[feat].mean():.3f}  "
            f"pass={good[feat].mean():.3f}"
        )

    out = pd.DataFrame(corr_rows)
    out.insert(0, "subset", label)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-path", default=os.environ.get("DATA_PATH", DEFAULT_DATA))
    p.add_argument("--fraction", type=float, default=0.65)
    p.add_argument("--window-s", type=float, default=6.0)
    p.add_argument("--step-s", type=float, default=1.0)
    p.add_argument("--shift-s", type=float, default=6.0)
    p.add_argument("--embargo-s", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    frames = []
    corr_frames = []
    for task, condition in TASKS:
        df = run_task(
            task=task,
            condition=condition,
            data_path=args.data_path,
            fraction=args.fraction,
            window_s=args.window_s,
            step_s=args.step_s,
            shift_s=args.shift_s,
            embargo_s=args.embargo_s,
            seed=args.seed,
        )
        if df.empty:
            continue
        frames.append(df)
        corr_frames.append(summarize(df, f"{task}"))

    if not frames:
        print("No results.")
        return 1

    all_df = pd.concat(frames, ignore_index=True)
    corr_all = summarize(all_df[all_df["holdout_f1"].notna()], "Passive+Active pooled")
    if not corr_all.empty:
        corr_frames.append(corr_all)

    out_dir = REPO_ROOT / "results" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"train_imbalance_vs_holdout_Robot_{stamp}.csv"
    corr_path = out_dir / f"train_imbalance_vs_holdout_corrs_Robot_{stamp}.csv"
    all_df.to_csv(path, index=False)
    if corr_frames:
        pd.concat(corr_frames, ignore_index=True).to_csv(corr_path, index=False)
    print(f"\nSaved → {path}")
    print(f"Corrs  → {corr_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
