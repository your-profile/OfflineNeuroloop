"""
Experiment: Decoder Learning Curve

Retrain the matched within-subject LDA (classification) or Ridge (continuous)
decoder on 10%..90% prefixes of each participant's full time-ordered episode
sequence, then score the later remaining episodes.

Classification figures plot accuracy, macro-F1, and AUC.
Continuous figures plot Spearman rho, matching the RL decoder.

The x-axis is percent of all participant data. 100% is omitted because no
later episodes would remain for testing. Participants who cannot be fit or
scored at every plotted percent are dropped so every point uses the same people.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.eval.channels import CHANNELS_DSI, PAIRS_DSI
from src.eval.data import list_pids
from src.eval.settings import channel_setup, normalize_granularity
from src.models.decoder_bank import normalize_pid
from src.models.eval_compatible import (
    prepare_subject_eval_arrays,
    train_subject_eval_decoder,
)
from src.neural.loader import DataLoader
from src.utils import get_conditions
from trial import _episode_table, _keys, _order_episodes, data_roots

FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CLASS_METRICS = ("accuracy", "f1", "auc")
CONT_METRICS = ("spearman",)
DECODER_NAME = "eval"
DOMAIN_YAML = {
    "flappy": _REPO_ROOT / "configs/domains/flappy.yaml",
    "lunar": _REPO_ROOT / "configs/domains/lunar.yaml",
    "robot": _REPO_ROOT / "configs/domains/robot_passive.yaml",
}


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _domain_cfg(domain: str, task: str) -> dict:
    key = str(domain).strip().lower()
    if key.startswith("r") and str(task).lower().startswith("a"):
        path = _REPO_ROOT / "configs/domains/robot_active.yaml"
    elif key.startswith("f"):
        path = DOMAIN_YAML["flappy"]
    elif key.startswith("l"):
        path = DOMAIN_YAML["lunar"]
    elif key.startswith("r"):
        path = DOMAIN_YAML["robot"]
    else:
        return {}
    if not Path(path).is_file():
        return {}
    return _load_yaml(Path(path))


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, scores))
    except Exception:
        return None


def _classification_metrics(y_true, y_pred, scores) -> dict[str, float | None]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc": _safe_auc(y_true, scores),
        "n_holdout": int(len(y_true)),
    }


def _ordered_subject_episodes(
    episode_ids: pd.DataFrame, pid, task_df: pd.DataFrame, seed: int
) -> pd.DataFrame:
    grp = episode_ids[episode_ids["pid"] == pid]
    return _order_episodes(grp, task_df, seed).reset_index(drop=True)


def _prefix_and_remainder(episodes: pd.DataFrame, fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the earliest ``fraction`` of all episodes; test on the later remainder."""
    if episodes is None or len(episodes) == 0:
        empty = episodes.iloc[0:0] if episodes is not None else episodes
        return empty, empty
    n = max(1, int(round(len(episodes) * float(fraction))))
    n = min(n, len(episodes) - 1)
    return episodes.iloc[:n].copy(), episodes.iloc[n:].copy()


def _split_scorable(y: np.ndarray, mask: np.ndarray, granularity: str) -> bool:
    if mask is None or int(np.asarray(mask).sum()) == 0:
        return False
    g = normalize_granularity(granularity)
    vals = np.asarray(y)[np.asarray(mask)]
    if g == "continuous":
        return int(np.isfinite(vals).sum()) >= 8 and float(np.nanstd(vals)) > 1e-8
    return len(np.unique(vals)) >= 2


def participant_has_scorable_windows(
    pid,
    conditions: list[str],
    processed_dir: str,
    labeled_dir: str,
    task_df: pd.DataFrame,
    decoder_keys: set[tuple],
    agent_keys: set[tuple],
    *,
    granularity: str,
    proto: dict[str, Any],
) -> tuple[bool, str]:
    """True when train and test windows can be scored for this granularity."""
    arrays, err = prepare_subject_eval_arrays(
        pid,
        conditions,
        processed_dir,
        labeled_dir,
        task_df,
        decoder_keys,
        agent_keys,
        granularity=granularity,
        window_s=float(proto["window_s"]),
        step_s=float(proto["step_s"]),
        embargo_s=float(proto["embargo_s"]),
        rate_hz=float(proto["rate_hz"]),
        temporal_shift=float(proto["temporal_shift"]),
        channels=list(proto["channels"]),
        pairs=list(proto["pairs"]),
    )
    if arrays is None:
        reason = err.get("error", err) if isinstance(err, dict) else str(err)
        return False, str(reason)
    if not _split_scorable(arrays["y"], arrays["tr"], granularity):
        return False, "train windows are not scorable"
    if not _split_scorable(arrays["y"], arrays["is_sel"], granularity):
        return False, "test windows are not scorable"
    return True, "ok"


def _successful_fractions(results: pd.DataFrame, pid, decoder: str, granularity: str) -> set[float]:
    sub = results[(results["pid"] == pid) & (results["decoder"] == decoder)]
    if "error" in sub.columns:
        sub = sub[sub["error"].isna()]
    metric = "spearman" if normalize_granularity(granularity) == "continuous" else "f1"
    scored = sub.dropna(subset=[metric])
    return {round(float(v), 5) for v in scored["fraction"].tolist()}


def figure_cohort(results: pd.DataFrame, granularity: str) -> tuple[list, list[float]]:
    """Largest complete cohort: every kept participant is scored at every plotted percent."""
    if results is None or results.empty or "fraction" not in results.columns:
        return [], []
    from itertools import combinations

    decoders = []
    for decoder in results["decoder"].unique():
        scored_any = False
        for pid in results["pid"].unique():
            if _successful_fractions(results, pid, decoder, granularity):
                scored_any = True
                break
        if scored_any:
            decoders.append(decoder)
    if not decoders:
        return [], []

    pid_fracs = {}
    for pid in results["pid"].unique():
        pid_fracs[pid] = set.intersection(
            *[_successful_fractions(results, pid, decoder, granularity) for decoder in decoders]
        )

    pids = list(pid_fracs)
    best_pids: list = []
    best_fracs: list[float] = []
    best_key = (-1, -1)
    for r in range(1, len(pids) + 1):
        for combo in combinations(pids, r):
            shared = set.intersection(*[pid_fracs[pid] for pid in combo])
            if len(shared) < 2:
                continue
            key = (len(shared), len(combo))
            if key > best_key:
                best_key = key
                best_pids = list(combo)
                best_fracs = sorted(shared)
    return best_pids, best_fracs


def score_eval_holdout(
    decoder,
    pid,
    conditions: list[str],
    processed_dir: str,
    labeled_dir: str,
    task_df: pd.DataFrame,
    decoder_keys: set[tuple],
    agent_keys: set[tuple],
    *,
    granularity: str,
    proto: dict[str, Any],
    temporal_shift: float,
) -> dict[str, Any]:
    arrays, err = prepare_subject_eval_arrays(
        pid,
        conditions,
        processed_dir,
        labeled_dir,
        task_df,
        decoder_keys,
        agent_keys,
        granularity=granularity,
        window_s=float(proto["window_s"]),
        step_s=float(proto["step_s"]),
        embargo_s=float(proto["embargo_s"]),
        rate_hz=float(proto["rate_hz"]),
        temporal_shift=float(temporal_shift),
        channels=list(proto["channels"]),
        pairs=list(proto["pairs"]),
    )
    if arrays is None:
        return {"error": err.get("error", err) if isinstance(err, dict) else str(err)}

    mask = arrays["is_sel"]
    g = normalize_granularity(granularity)
    if not _split_scorable(arrays["y"], mask, granularity):
        return {"error": "holdout split too small or not scorable"}

    y_true = arrays["y"][mask]
    Fte = arrays["F"][mask]
    pred = np.asarray(decoder.predict(Fte)).ravel()
    out: dict[str, Any] = {"n_holdout": int(len(y_true)), "n_train": int(arrays["tr"].sum())}
    if g == "continuous":
        rho = spearmanr(y_true, pred).correlation
        out["spearman"] = float(rho) if rho == rho and np.isfinite(rho) else None
        return out

    if hasattr(decoder, "predict_proba"):
        proba = np.asarray(decoder.predict_proba(Fte))
        if proba.ndim == 2 and proba.shape[1] == 2:
            scores = proba[:, 1]
        elif proba.ndim == 2:
            scores = proba
        else:
            scores = pred
    else:
        scores = pred
    if np.asarray(scores).ndim == 1:
        out.update(_classification_metrics(y_true, pred, scores))
    else:
        out.update(
            {
                "accuracy": float(accuracy_score(np.asarray(y_true).astype(int), pred.astype(int))),
                "f1": float(
                    f1_score(np.asarray(y_true).astype(int), pred.astype(int), average="macro", zero_division=0)
                ),
                "auc": None,
                "n_holdout": int(len(y_true)),
            }
        )
        try:
            out["auc"] = float(roc_auc_score(y_true, scores, multi_class="ovr", average="macro"))
        except Exception:
            out["auc"] = None
    return out


def run_learning_curve(
    *,
    data_path: str,
    domain: str,
    task: str,
    granularity: str = "binary",
    participants: list | None = None,
    decoder_fraction: float | None = None,
    seed: int = 42,
    rate_hz: float = 5.2,
    max_pids: int | None = None,
    out_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    domain_cfg = _domain_cfg(domain, task)
    exp_cfg = domain_cfg.get("experiment", {})
    neural_cfg = domain_cfg.get("neural", {})
    mlp_cfg = domain_cfg.get("mlp", {})
    g = normalize_granularity(granularity)
    domain = str(domain).strip()
    task = str(task).strip()

    if participants is None:
        participants = list(exp_cfg.get("participant_list") or [])
    seed = int(exp_cfg.get("random_state", seed) if seed == 42 else seed)
    rate_hz = float(neural_cfg.get("fnirs_rate_hz", rate_hz))

    conditions = get_conditions(domain, task)
    filtered_dir, labeled_dir, task_dir = data_roots(data_path)

    available = set()
    for cond in conditions:
        available.update(list_pids(filtered_dir, labeled_dir, cond))
    if participants:
        wanted = [normalize_pid(p) for p in participants]
        pids = [p for p in wanted if p in available]
    else:
        pids = sorted(available)
    if max_pids is not None:
        pids = pids[: int(max_pids)]
    if not pids:
        raise RuntimeError(f"No participants found for {domain} {task} ({conditions})")

    loader = DataLoader(
        fnirs_data_source_path=filtered_dir,
        task_data_source_path=task_dir,
        labeled_data_source_path=labeled_dir,
        participant_list=pids,
        conditions_list=conditions,
    )
    task_df = loader.load_task()
    task_df = task_df.copy()
    task_df["participantKey"] = task_df["participantKey"].astype(str)
    task_df["episode"] = pd.to_numeric(task_df["episode"], errors="coerce").astype("Int64")

    episode_ids = _episode_table(task_df)
    channels, pairs, _ = channel_setup(exp_cfg)
    proto = {
        "window_s": float(neural_cfg.get("window_size_s", mlp_cfg.get("window_s", 8.0))),
        "step_s": float(neural_cfg.get("step_size_s", 1.0)),
        "temporal_shift": float(neural_cfg.get("temporal_shift", 2.0)),
        "embargo_s": float(mlp_cfg.get("embargo_s", 4.0)),
        "rate_hz": rate_hz,
        "channels": list(channels or CHANNELS_DSI),
        "pairs": list(pairs or PAIRS_DSI),
        "n_folds": int(mlp_cfg.get("n_folds", 8)),
    }

    eligible: list[str] = []
    subject_eps: dict[str, pd.DataFrame] = {}
    for pid in pids:
        pid_eps = _ordered_subject_episodes(episode_ids, pid, task_df, int(seed))
        if len(pid_eps) < 2:
            print(f"skip pid={pid}: fewer than 2 episodes")
            continue
        screen_train, screen_test = _prefix_and_remainder(pid_eps, 0.5)
        ok, reason = participant_has_scorable_windows(
            pid,
            conditions,
            filtered_dir,
            labeled_dir,
            task_df,
            _keys(screen_train),
            _keys(screen_test),
            granularity=granularity,
            proto=proto,
        )
        if not ok:
            print(f"skip pid={pid}: {reason}")
            continue
        eligible.append(pid)
        subject_eps[pid] = pid_eps

    if not eligible:
        raise RuntimeError("No participants have scorable windows in the full session")

    print(
        f"Eligible participants ({len(eligible)}): {eligible} | "
        f"data percents={[int(round(100 * f)) for f in FRACTIONS]}"
    )

    rows: list[dict[str, Any]] = []
    for pid in eligible:
        pid_eps = subject_eps[pid]
        print(f"pid={pid} episodes={len(pid_eps)} conditions={conditions}")
        for frac in FRACTIONS:
            sub_eps, hold_eps = _prefix_and_remainder(pid_eps, frac)
            decoder_keys = _keys(sub_eps)
            agent_keys = _keys(hold_eps)
            try:
                decoder, report = train_subject_eval_decoder(
                    pid,
                    conditions,
                    filtered_dir,
                    labeled_dir,
                    task_df,
                    decoder_keys,
                    agent_keys,
                    granularity=granularity,
                    window_s=float(proto["window_s"]),
                    step_s=float(proto["step_s"]),
                    embargo_s=float(proto["embargo_s"]),
                    rate_hz=float(proto["rate_hz"]),
                    temporal_shift=float(proto["temporal_shift"]),
                    channels=list(proto["channels"]),
                    pairs=list(proto["pairs"]),
                    seed=seed,
                    n_folds=int(proto["n_folds"]),
                    select_lag=True,
                )
            except Exception as exc:
                decoder, report = None, {"error": f"{type(exc).__name__}: {exc}"}
            lag = float(
                report.get("lag_selected", proto["temporal_shift"])
                if isinstance(report, dict)
                else proto["temporal_shift"]
            )
            row = {
                "pid": pid,
                "domain": domain,
                "task": task,
                "condition": ",".join(conditions),
                "granularity": granularity,
                "decoder": DECODER_NAME,
                "fraction": float(frac),
                "n_train_episodes": int(len(sub_eps)),
                "n_test_episodes": int(len(hold_eps)),
                "n_episodes": int(len(pid_eps)),
                "n_train": None if not isinstance(report, dict) else report.get("n_train"),
                "lag_selected": lag,
                "cv_metric": None if not isinstance(report, dict) else report.get("cv_metric"),
                "accuracy": None,
                "f1": None,
                "auc": None,
                "spearman": None,
                "n_holdout": None,
                "error": None,
            }
            if decoder is None:
                err = report.get("error", report) if isinstance(report, dict) else report
                row["error"] = str(err)
                print(f"  {DECODER_NAME} {frac:.0%}: skip ({row['error']})")
                rows.append(row)
                continue
            scored = score_eval_holdout(
                decoder,
                pid,
                conditions,
                filtered_dir,
                labeled_dir,
                task_df,
                decoder_keys,
                agent_keys,
                granularity=granularity,
                proto=proto,
                temporal_shift=lag,
            )
            if scored.get("error"):
                row["error"] = str(scored["error"])
                print(f"  {DECODER_NAME} {frac:.0%}: score skip ({row['error']})")
            else:
                row.update(
                    {
                        "accuracy": scored.get("accuracy"),
                        "f1": scored.get("f1"),
                        "auc": scored.get("auc"),
                        "spearman": scored.get("spearman"),
                        "n_holdout": scored.get("n_holdout"),
                        "n_train": scored.get("n_train", row["n_train"]),
                    }
                )
                if g == "continuous":
                    print(f"  {DECODER_NAME} {frac:.0%}: spearman={row['spearman']}")
                else:
                    print(
                        f"  {DECODER_NAME} {frac:.0%}: "
                        f"acc={row['accuracy']:.3f} f1={row['f1']:.3f} auc={row['auc']}"
                    )
            rows.append(row)

    results = pd.DataFrame(rows)
    kept, plot_fracs = figure_cohort(results, granularity)
    dropped = [pid for pid in eligible if pid not in kept]
    if dropped:
        print(f"Dropping participants who do not contribute at every plotted percent: {dropped}")
    print(f"Figure cohort ({len(kept)}): {kept} | percents={plot_fracs}")
    rounded = results["fraction"].map(lambda v: round(float(v), 5))
    # Plot every successful score. A complete-cohort subset is recorded for reference.
    results["included_in_figure"] = results["error"].isna() if "error" in results.columns else True
    results["complete_cohort"] = results["pid"].isin(kept) & rounded.isin(plot_fracs)
    out_dir = Path(out_dir or (_REPO_ROOT / "src/results/decoder_learning_curve"))
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{domain}_{task}_{granularity}".replace(" ", "")
    csv_path = out_dir / f"learning_curve_{tag}.csv"
    results.to_csv(csv_path, index=False)
    plot_path = out_dir / f"learning_curve_{tag}.png"
    plot_learning_curve(results, plot_path, title=f"{domain} {task} {granularity}", granularity=granularity)
    print(f"Wrote {csv_path}")
    print(f"Wrote {plot_path}")
    return results, plot_path


def plot_learning_curve(
    results: pd.DataFrame, out_path: Path | str, *, title: str = "", granularity: str = "binary"
) -> Path:
    out_path = Path(out_path)
    g = normalize_granularity(granularity)
    fig, ax = plt.subplots(1, 1, figsize=(5.6, 3.8))
    if g == "continuous":
        metrics = CONT_METRICS
        metric_colors = {"spearman": "#1f77b4"}
        metric_labels = {"spearman": "Spearman"}
        decoder_title = "Ridge"
        ax.axhline(0.0, color="0.7", ls="--", lw=1)
        ax.set_ylim(-0.2, 1.02)
    else:
        metrics = CLASS_METRICS
        metric_colors = {"accuracy": "#1f77b4", "f1": "#ff7f0e", "auc": "#2ca02c"}
        metric_labels = {"accuracy": "Accuracy", "f1": "Macro-F1", "auc": "AUC"}
        decoder_title = "LDA"
        ax.axhline(0.5, color="0.7", ls="--", lw=1)
        ax.set_ylim(0.0, 1.02)

    ok = results[results["error"].isna()] if "error" in results.columns else results

    xticks = (
        sorted({int(round(100.0 * float(v))) for v in ok["fraction"].unique()})
        if not ok.empty
        else [int(round(100.0 * f)) for f in FRACTIONS]
    )
    grp = ok
    for metric in metrics:
        xs, means, sems = [], [], []
        for frac, sub in grp.groupby("fraction"):
            vals = pd.to_numeric(sub[metric], errors="coerce").dropna()
            if vals.empty:
                continue
            xs.append(100.0 * float(frac))
            means.append(float(vals.mean()))
            sems.append(float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
            ax.annotate(
                str(len(vals)),
                (100.0 * float(frac), float(vals.mean())),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=7,
                color=metric_colors[metric],
            )
        if not xs:
            continue
        order = np.argsort(xs)
        xs = [xs[i] for i in order]
        means = [means[i] for i in order]
        sems = [sems[i] for i in order]
        ax.errorbar(
            xs,
            means,
            yerr=sems,
            marker="o",
            capsize=3,
            color=metric_colors[metric],
            label=metric_labels[metric],
        )
    ax.set_title(decoder_title)
    ax.set_xlabel("Participant data (%)")
    ax.set_xticks(xticks)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    ax.set_ylabel("Held-out score")
    if title:
        fig.suptitle(title, y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LDA/Ridge decoder learning curves")
    p.add_argument("--data-path", default="", help="ParticipantData root")
    p.add_argument("--domain", default="Flappy", help="Flappy | Lunar | Robot")
    p.add_argument("--task", default="Passive", help="Passive | Active | Pooled")
    p.add_argument("--granularity", default="binary", help="binary | ternary | continuous")
    p.add_argument("--participants", nargs="+", default=None)
    p.add_argument("--decoder-fraction", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-pids", type=int, default=None)
    p.add_argument(
        "--out-dir",
        default=str(_REPO_ROOT / "src/results/decoder_learning_curve"),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_learning_curve(
        data_path=args.data_path,
        domain=args.domain,
        task=args.task,
        granularity=args.granularity,
        participants=args.participants,
        decoder_fraction=args.decoder_fraction,
        seed=args.seed,
        max_pids=args.max_pids,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
