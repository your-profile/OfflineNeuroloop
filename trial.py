"""Run a finetune RL trial with matched within-subject LDA/Ridge decoders."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import pandas as pd
import src.utils as utils
from src.models.decoder_bank import SubjectDecoderBank, normalize_pid
from src.models.model_training import ModelTrainer
from src.neural.loader import DataLoader
from src.neural.preprocessing import DatasetProcessor
from src.seed_utils import set_global_seed

_REPO_ROOT = Path(__file__).resolve().parent


def _count_offline_train_steps(task_df: pd.DataFrame, domain: str) -> int:
    """Count offline transitions the finetune loops actually consume."""
    if task_df is None or len(task_df) == 0:
        return 0
    domain_key = str(domain)[0].upper()
    n_steps = 0
    for _, episode_df in task_df.groupby(["participantKey", "episode"]):
        n = len(episode_df)
        n_steps += max(n - 1, 0) if domain_key in ("F", "L") else n
    return n_steps


def _resolve_upperbound(cfg: dict, task_df: pd.DataFrame) -> tuple[bool, int]:
    """Return (enabled, step_budget) for oracle-label pretraining.

    ``experiment.upperbound`` may be:
      - missing / False / 0: disabled
      - True: use ``upperbound_steps`` if set, else all available offline steps
      - number >= 1: absolute labeled-step / trajectory cap
    """
    exp = cfg.get("experiment", {})
    raw = exp.get("upperbound", 0)
    steps_cfg = exp.get("upperbound_steps")

    enabled = False
    step_from_flag = None

    if isinstance(raw, bool):
        enabled = raw
    else:
        if isinstance(raw, str):
            token = raw.strip().lower()
            if token in ("true", "yes", "on"):
                raw = True
                enabled = True
            elif token in ("false", "no", "off", ""):
                raw = 0
        if not enabled:
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = 0.0
            if val >= 1.0:
                enabled = True
                step_from_flag = int(val)

    if not enabled:
        return False, 0

    available = _count_offline_train_steps(task_df, exp.get("domain", ""))
    if step_from_flag is not None:
        budget = step_from_flag
    elif steps_cfg not in (None, ""):
        budget = int(steps_cfg)
    else:
        budget = available
    if available > 0:
        budget = min(int(budget), available)
    return True, max(int(budget), 0)


def _upperbound_enabled(cfg: dict) -> bool:
    """True when ``experiment.upperbound`` requests oracle-label pretraining."""
    enabled, _ = _resolve_upperbound(cfg, pd.DataFrame())
    return enabled


class LabelOracleBank:
    """Stand-in decoder bank for upper-bound trials that read window labels."""

    def __init__(self, pids, temporal_shift: float = 0.0):
        self.models = {normalize_pid(p): None for p in pids}
        self.temporal_shift = float(temporal_shift)

    def reset_streams(self) -> None:
        return None

    def reset_stream(self) -> None:
        return None

    def soft_weight_for(self, participant=None) -> float:
        return 1.0

    def temporal_shift_for(self, participant=None) -> float:
        return float(self.temporal_shift)

    def __repr__(self) -> str:
        return f"LabelOracleBank(n={len(self.models)})"


def has_processed_csvs(folder: str) -> bool:
    """True if folder has ``{pid}_processed_{COND}.csv`` (reprocessed naming)."""
    if not os.path.isdir(folder):
        return False
    for name in os.listdir(folder):
        if name.endswith(".csv") and "_processed_" in name:
            return True
    return False


def participant_data_roots(data_path: str | None = None):
    """Resolve ParticipantData root for LabeledData + TaskData."""
    preferred = []
    for key in ("DATA_PATH", "NEUROLOOP_DATA_ROOT"):
        val = os.environ.get(key)
        if val:
            preferred.append(os.path.abspath(os.path.expanduser(val)))
    if data_path:
        preferred.append(os.path.abspath(os.path.expanduser(str(data_path))))
    preferred = list(set(preferred))

    if preferred:
        for participant in preferred:
            if os.path.isdir(os.path.join(participant, "fNIRS", "LabeledData")) and os.path.isdir(
                os.path.join(participant, "TaskData")
            ):
                return participant
        failure_message = "\n  ".join(preferred)
        raise FileNotFoundError(
            "Could not find ParticipantData (need ``fNIRS/LabeledData`` and ``TaskData``).\n"
            f"Tried:\n  {failure_message}"
        )

    local_default = "/Users/juliasantaniello/Desktop/fNIRS-2-RL/Experiment/ParticipantData"
    if os.path.isdir(os.path.join(local_default, "fNIRS", "LabeledData")) and os.path.isdir(
        os.path.join(local_default, "TaskData")
    ):
        return local_default

    raise FileNotFoundError(
        "Could not find ParticipantData (need ``fNIRS/LabeledData`` and ``TaskData``).\n"
        "Set environment variable DATA_PATH to the ParticipantData root."
    )


def data_roots(data_path: str):
    """FilteredData / LabeledData / TaskData directories."""
    data_path = participant_data_roots(data_path)
    labeled = os.path.join(data_path, "fNIRS", "LabeledData")
    task = os.path.join(data_path, "TaskData")
    under_data = os.path.join(data_path, "fNIRS", "FilteredData")
    repo_filtered = str(_REPO_ROOT / "data" / "fNIRS" / "FilteredData")
    env_filtered = os.environ.get("NEUROLOOP_FILTERED_ROOT")

    if env_filtered and os.path.isdir(env_filtered):
        filtered = os.path.abspath(env_filtered)
        src = "NEUROLOOP_FILTERED_ROOT"
    elif has_processed_csvs(repo_filtered):
        filtered = repo_filtered
        src = "repo/data/fNIRS/FilteredData"
    else:
        filtered = under_data
        src = "data_path/fNIRS/FilteredData"

    print(f"Data roots: ParticipantData={data_path}")
    print(f"            filtered={filtered} ({src})")
    print(f"            labeled={labeled}")
    print(f"            task={task}")
    return filtered, labeled, task


def _episode_table(task_df: pd.DataFrame) -> pd.DataFrame:
    episode_cols = ["participantKey", "episode"]
    return (
        task_df[episode_cols]
        .assign(
            participantKey=lambda d: d["participantKey"].astype(str),
            episode=lambda d: pd.to_numeric(d["episode"], errors="coerce").astype("Int64"),
            pid=lambda d: d["participantKey"].map(normalize_pid),
        )
        .dropna(subset=["episode"])
        .drop_duplicates(subset=episode_cols)
        .reset_index(drop=True)
    )


def _order_episodes(grp: pd.DataFrame, task_df: pd.DataFrame | None, seed: int) -> pd.DataFrame:
    g = grp.copy()
    if task_df is not None and len(g) >= 2:
        starts = []
        for _, row in g.iterrows():
            m = (task_df["participantKey"].astype(str) == str(row["participantKey"])) & (
                pd.to_numeric(task_df["episode"], errors="coerce") == int(row["episode"])
            )
            t = pd.to_datetime(task_df.loc[m, "time"], utc=True)
            starts.append(t.min() if len(t) else pd.NaT)
        return g.assign(_start=starts).sort_values("_start").drop(columns="_start")
    return g.sample(frac=1.0, random_state=seed) if len(g) else g


def _split_per_subject(
    episode_ids: pd.DataFrame,
    fraction: float,
    seed: int,
    task_df: pd.DataFrame | None = None,
):
    """Within each participant, hold out later episodes for RL (time-ordered)."""
    decoder_parts, agent_parts = [], []
    for pid, grp in episode_ids.groupby("pid", sort=True):
        g = _order_episodes(grp, task_df, seed)
        if len(g) < 2:
            if fraction >= 1.0:
                decoder_parts.append(g)
            else:
                agent_parts.append(g)
            continue
        n_dec = max(1, int(round(len(g) * fraction)))
        n_dec = min(n_dec, len(g) - 1)
        decoder_parts.append(g.iloc[:n_dec])
        agent_parts.append(g.iloc[n_dec:])
    decoder_eps = pd.concat(decoder_parts, ignore_index=True) if decoder_parts else episode_ids.iloc[0:0]
    agent_eps = pd.concat(agent_parts, ignore_index=True) if agent_parts else episode_ids.iloc[0:0]
    return decoder_eps, agent_eps


def _split_triple(
    episode_ids: pd.DataFrame,
    train_frac: float,
    gate_frac: float,
    seed: int,
    task_df: pd.DataFrame | None = None,
):
    """Time-ordered per-subject train / gate(selection) / feedback split."""
    tr_parts, gate_parts, fb_parts = [], [], []
    empty = episode_ids.iloc[0:0]
    for pid, grp in episode_ids.groupby("pid", sort=True):
        g = _order_episodes(grp, task_df, seed)
        n = len(g)
        if n == 0:
            continue
        if n == 1:
            tr_parts.append(g)
            continue
        if n == 2:
            tr_parts.append(g.iloc[:1])
            fb_parts.append(g.iloc[1:])
            continue
        n_tr = max(1, int(round(n * train_frac)))
        n_gate = max(1, int(round(n * gate_frac)))
        if n_tr + n_gate >= n:
            overflow = n_tr + n_gate - (n - 1)
            take = min(overflow, n_gate - 1) if n_gate > 1 else 0
            n_gate -= take
            overflow -= take
            if overflow > 0 and n_tr > 1:
                n_tr = max(1, n_tr - overflow)
        n_tr = min(n_tr, n - 2)
        n_gate = min(n_gate, n - n_tr - 1)
        tr_parts.append(g.iloc[:n_tr])
        gate_parts.append(g.iloc[n_tr : n_tr + n_gate])
        fb_parts.append(g.iloc[n_tr + n_gate :])
    return (
        pd.concat(tr_parts, ignore_index=True) if tr_parts else empty,
        pd.concat(gate_parts, ignore_index=True) if gate_parts else empty,
        pd.concat(fb_parts, ignore_index=True) if fb_parts else empty,
    )


def soft_gate_table(path: str | Path, task: str | None = None) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        cand = _REPO_ROOT / p
        if cand.is_file():
            p = cand
    df = pd.read_csv(p)
    if task and "task" in df.columns:
        df = df[df["task"].astype(str).str.lower() == str(task).lower()].copy()
    if "pid" not in df.columns:
        raise ValueError(f"soft_weight CSV missing pid column: {path}")
    df["pid"] = df["pid"].map(normalize_pid)
    return df.reset_index(drop=True)


def _keys(eps: pd.DataFrame) -> set[tuple]:
    return set(map(tuple, eps[["participantKey", "episode"]].to_numpy()))


def _holdout_f1(report) -> float | None:
    if not isinstance(report, dict):
        return None
    for key in ("holdout_f1", "holdout_metric"):
        val = report.get(key)
        if val is not None and val == val:
            return float(val)
    return None


def _normalize_decoder_mode(raw: str) -> str:
    mode = str(raw or "single_subject").lower().strip()
    if mode in ("per_subject", "matched", "single_subject", "ensemble"):
        # RL inference is always the matched subject decoder.
        return "single_subject"
    raise ValueError(
        f"Unsupported decoder_mode={raw!r}. Use single_subject."
    )


def _save_decoder_screen(rows: list[dict], results_path: str, cfg: dict) -> Path:
    """Write kept/skipped participant holdout scores for RL cohort analysis."""
    out_dir = Path(results_path) / "results" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    domain = str(cfg.get("experiment", {}).get("domain", "domain"))
    task = str(cfg.get("experiment", {}).get("task", "task"))
    stamp = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"decoder_holdout_screen_{domain}_{task}_{stamp}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Decoder screen saved → {path}")
    return path


def _screen_row(
    *,
    pid,
    used: bool,
    reason: str,
    decoder_fraction: float,
    n_dec_eps: int,
    n_rl_eps: int,
    soft_weight=None,
    report=None,
    pid_shift=None,
    cfg=None,
    mlp_cfg=None,
) -> dict:
    report = report if isinstance(report, dict) else {}
    return dict(
        pid=str(pid),
        used=used,
        reason=reason,
        decoder_fraction=decoder_fraction,
        n_decoder_episodes=n_dec_eps,
        n_rl_episodes=n_rl_eps,
        soft_weight=soft_weight,
        n_train=report.get("n_train"),
        n_holdout=report.get("n_holdout"),
        holdout_f1=_holdout_f1(report) if report else None,
        holdout_auc=report.get("holdout_auc"),
        feedback_f1=report.get("feedback_metric"),
        window_s=report.get("window_s") or (cfg or {}).get("neural", {}).get("window_size_s"),
        temporal_shift=report.get("temporal_shift", pid_shift),
        step_s=(cfg or {}).get("neural", {}).get("step_size_s", 1.0),
        embargo_s=(mlp_cfg or {}).get("embargo_s"),
    )


def run(
    cfg,
    run_name="test",
    verbose=False,
    DATA_PATH=".",
    RESULTS_PATH=".",
    RESULTS_FILE_NAME="trial_results.csv",
    inverse=False,
):
    trial_seed = int(cfg["experiment"]["random_state"])
    set_global_seed(trial_seed)

    integration = str(cfg["experiment"].get("integration_type", "finetune")).lower().strip()
    if integration != "finetune":
        raise ValueError(f"Only finetune is supported (got integration_type={integration!r})")
    print("Finetune")
    from src.training_loop_finetuning import train, train_robot
    from src.training_loop_upperbound import train as train_upper, train_robot as train_robot_upper

    dense_reward = bool(cfg.get("experiment", {}).get("dense_reward", False))
    utils.set_fetch_reward_type("dense" if dense_reward else "sparse")
    import src.rl_loop.utils_rl as utils_rl

    utils_rl.set_dense_reward(dense_reward)
    env = utils.load_domain(cfg["experiment"]["domain"], cfg["rl"]["steps"])
    raw_per_beta = cfg.get("rl", {}).get("per_beta", 0.4)
    per_beta = 0.4 if raw_per_beta in (None, "") else float(raw_per_beta)
    cfg.setdefault("rl", {})["per_beta"] = per_beta
    agent = utils.load_agent(
        cfg["rl"]["algorithm"],
        cfg["rl"]["buffer_type"],
        filename=RESULTS_PATH,
        space=(cfg["rl"]["observation_space"], cfg["rl"]["action_space"]),
        pretrained_success_rate=cfg["experiment"]["pretrained_success_rate"],
        seed=trial_seed,
        verbose=verbose,
        per_beta=per_beta,
    )
    means = utils.get_expected_reward(cfg["experiment"]["domain"].lower())

    filtered_dir, labeled_dir, task_dir = data_roots(DATA_PATH)
    condition_list = utils.get_conditions(
        cfg["experiment"]["domain"], cfg["experiment"]["task"], verbose=verbose
    )

    loader = DataLoader(
        fnirs_data_source_path=filtered_dir,
        task_data_source_path=task_dir,
        labeled_data_source_path=labeled_dir,
        participant_list=cfg["experiment"]["participant_list"],
        conditions_list=condition_list,
    )
    fnirs_df = loader.load_fnirs()
    task_df = loader.load_task()
    labels_df = loader.load_labels()

    processor = DatasetProcessor(verbose=verbose)
    from src.eval.settings import channel_setup

    decoder_type = "ridge" if str(cfg["experiment"]["model_granularity"]).lower().startswith("c") else "lda"
    cfg.setdefault("mlp", {})["type"] = decoder_type
    decoder_channels, decoder_pairs, ch_tag = channel_setup(cfg.get("experiment", {}))
    aligned_df, fnirs_channels = processor.align_streams(
        fnirs_df,
        task_df,
        labels_df,
        resample_rate_hz=cfg["neural"]["fnirs_rate_hz"],
        neural_channels=list(decoder_channels),
    )

    decoder_mode = _normalize_decoder_mode(cfg["experiment"].get("decoder_mode", "single_subject"))
    decoder_fraction = float(cfg.get("experiment", {}).get("decoder_episode_fraction", 0.45))

    raw_auc_flag = cfg.get("neural", {}).get(
        "use_auc_score", cfg.get("experiment", {}).get("use_auc_score", False)
    )
    if isinstance(raw_auc_flag, str):
        use_auc_score = raw_auc_flag.strip().lower() in ("true", "1", "yes", "on")
    else:
        use_auc_score = bool(raw_auc_flag)
    oracle_labels = _upperbound_enabled(cfg)
    if oracle_labels:
        use_auc_score = False
        cfg.setdefault("neural", {})["use_auc_score"] = False
        print("Upperbound: window labels are the neural classification; decoder fit/screen skipped")

    episode_ids = _episode_table(task_df)
    decoder_eps, agent_eps = _split_per_subject(episode_ids, decoder_fraction, trial_seed, task_df=task_df)
    rl_keys = _keys(agent_eps)
    print(
        f"Decoder mode={decoder_mode} type={decoder_type} | "
        f"{len(decoder_eps)} decoder episodes / {len(agent_eps)} RL holdout episodes "
        f"({decoder_fraction:.0%} decoder)"
    )
    if oracle_labels:
        print(
            f"Upperbound offline pool: {len(agent_eps)} later RL-holdout episodes "
            "(same split as decoder trials)"
        )

    mlp_cfg = dict(cfg.get("mlp", {}))
    mlp_cfg.setdefault("window_s", cfg["neural"]["window_size_s"])
    mlp_cfg.setdefault("type", decoder_type)
    granularity = cfg["experiment"]["model_granularity"]

    if cfg["experiment"].get("experiment_list") is None:
        cfg["experiment"]["experiment_list"] = [1, 2, 3]

    modelTrainer = ModelTrainer(cfg=mlp_cfg, seed=trial_seed, verbose=verbose)

    models, reports = {}, {}
    screen_rows: list[dict] = []

    if oracle_labels:
        oracle_pids = sorted({normalize_pid(p) for p in episode_ids["pid"]})
        classifier = LabelOracleBank(
            oracle_pids, temporal_shift=float(cfg["neural"].get("temporal_shift", 0.0))
        )
        for pid in oracle_pids:
            n_dec_eps = int((decoder_eps["pid"] == pid).sum())
            n_rl_eps = int((agent_eps["pid"] == pid).sum())
            screen_rows.append(
                _screen_row(
                    pid=pid,
                    used=n_rl_eps > 0,
                    reason="upperbound_label_oracle",
                    decoder_fraction=decoder_fraction,
                    n_dec_eps=n_dec_eps,
                    n_rl_eps=n_rl_eps,
                    cfg=cfg,
                    mlp_cfg=mlp_cfg,
                )
            )
        models = dict(classifier.models)

    from src.models.eval_compatible import train_subject_eval_decoder

    n_folds = int(mlp_cfg.get("n_folds", 8))
    lag_candidates = mlp_cfg.get("lag_candidates")
    decoder_groups = [] if oracle_labels else decoder_eps.groupby("pid", sort=True)
    for pid, grp in decoder_groups:
        agent_grp = agent_eps[agent_eps["pid"] == pid]
        n_dec_eps = int(len(grp))
        n_rl_eps = int(len(agent_grp))
        default_shift = float(cfg["neural"].get("temporal_shift", 0.0))

        clf_i, report_i = train_subject_eval_decoder(
            pid,
            condition_list,
            filtered_dir,
            labeled_dir,
            task_df,
            decoder_keys=_keys(grp),
            agent_keys=_keys(agent_grp) if len(agent_grp) else set(),
            granularity=granularity,
            window_s=float(cfg["neural"]["window_size_s"]),
            step_s=float(cfg["neural"].get("step_size_s", 1.0)),
            embargo_s=float(mlp_cfg.get("embargo_s", 4.0)),
            rate_hz=float(cfg["neural"]["fnirs_rate_hz"]),
            temporal_shift=default_shift,
            channels=list(decoder_channels),
            pairs=list(decoder_pairs),
            seed=trial_seed,
            n_folds=n_folds,
            lag_candidates=lag_candidates,
            select_lag=True,
        )
        pid_shift = float(
            report_i.get("lag_selected", default_shift) if isinstance(report_i, dict) else default_shift
        )
        pid_soft_w = report_i.get("soft_weight") if isinstance(report_i, dict) else None

        if clf_i is None:
            err = report_i.get("error", report_i) if isinstance(report_i, dict) else report_i
            detail = report_i.get("detail") if isinstance(report_i, dict) else None
            msg = f"  skip pid={pid}: {err}"
            if detail:
                msg += f" | {detail}"
            print(msg)
            screen_rows.append(
                _screen_row(
                    pid=pid,
                    used=False,
                    reason=str(err),
                    decoder_fraction=decoder_fraction,
                    n_dec_eps=n_dec_eps,
                    n_rl_eps=n_rl_eps,
                    soft_weight=pid_soft_w,
                    pid_shift=pid_shift,
                    cfg=cfg,
                    mlp_cfg=mlp_cfg,
                )
            )
            continue

        f1 = _holdout_f1(report_i)
        auc = report_i.get("holdout_auc") if isinstance(report_i, dict) else None
        print(
            f"  fitted pid={pid} eval-{decoder_type} | train={report_i.get('n_train')} "
            f"holdout={report_i.get('n_holdout')} shift={pid_shift}s "
            f"| holdout F1={f1} AUC={auc} nested_cv={report_i.get('cv_metric')} "
            f"lag_cv={report_i.get('lag_selection_cv')} soft_w={pid_soft_w}"
        )

        models[pid] = clf_i
        reports[pid] = report_i
        screen_rows.append(
            _screen_row(
                pid=pid,
                used=True,
                reason="kept",
                decoder_fraction=decoder_fraction,
                n_dec_eps=n_dec_eps,
                n_rl_eps=n_rl_eps,
                soft_weight=pid_soft_w,
                report=report_i if isinstance(report_i, dict) else None,
                pid_shift=pid_shift,
                cfg=cfg,
                mlp_cfg=mlp_cfg,
            )
        )

    screen_path = _save_decoder_screen(screen_rows, RESULTS_PATH, cfg)
    kept = [r for r in screen_rows if r.get("used")]
    skipped = [r for r in screen_rows if not r.get("used")]
    print(
        f"Decoder fit: kept {len(kept)} / {len(screen_rows)} fittable participants "
        f"(data-quality only, decoder_fraction={decoder_fraction}) → {screen_path}"
    )
    for r in kept:
        print(
            f"  keep {r['pid']} F1={r.get('holdout_f1')} AUC={r.get('holdout_auc')} "
            f"soft_w={r.get('soft_weight')}"
        )
    for r in skipped:
        print(f"  drop {r['pid']} {r.get('reason')}")

    if not models:
        outcomes = (
            "\n".join(
                f"  pid={r.get('pid')} used={r.get('used')} reason={r.get('reason')} "
                f"F1={r.get('holdout_f1')} AUC={r.get('holdout_auc')}"
                for r in screen_rows
            )
            or "  (no decoder episodes — TaskData empty for this participant_list × condition)"
        )
        raise RuntimeError(
            "No per-subject decoders could be fit "
            f"(task={cfg['experiment'].get('task')} conditions={condition_list} "
            f"decoder_fraction={decoder_fraction}).\n"
            f"Per-subject outcomes:\n{outcomes}\n"
            f"processed={filtered_dir} exists={Path(filtered_dir).is_dir()}; "
            f"labeled={labeled_dir} exists={Path(labeled_dir).is_dir()}."
        )

    delay_by_pid = {}
    default_shift = float(cfg["neural"].get("temporal_shift", 0.0))
    for pid in episode_ids["pid"].map(normalize_pid).unique():
        delay_by_pid[normalize_pid(pid)] = default_shift
    if not oracle_labels:
        for pid, rep in reports.items():
            if isinstance(rep, dict):
                delay_by_pid[normalize_pid(pid)] = float(
                    rep.get("lag_selected", rep.get("temporal_shift", default_shift))
                )
    processor.shift_labels_for_delay(
        aligned_df,
        delay_s=default_shift,
        verbose=verbose,
        delay_by_pid=delay_by_pid,
        decoder_keys=_keys(decoder_eps),
    )

    if oracle_labels:
        decoder_fit_reports = {}
        print(f"Decoder bank: {classifier}")
    else:
        bank_weights = {
            normalize_pid(pid): float(reports[pid].get("soft_weight", 1.0))
            for pid in models
            if isinstance(reports.get(pid), dict) and reports[pid].get("soft_weight") is not None
        }
        classifier = SubjectDecoderBank(
            models,
            mode="single_subject",
            granularity=granularity,
            reports=reports,
            soft_weights=bank_weights or None,
        )
        print(f"Decoder bank: {classifier}")
        if bank_weights:
            print(f"Soft weights in bank: { {k: round(v, 3) for k, v in sorted(bank_weights.items())} }")
        for pid, rep in reports.items():
            print(f"--- pid {pid} ---\n{rep}")
        decoder_fit_reports = {str(k): v for k, v in reports.items()}

    model_hyperparameters = {
        "decoder_mode": decoder_mode,
        "decoder_type": decoder_type,
        "decoder_channels": list(decoder_channels),
        "channel_tag": ch_tag,
        "mlp": dict(mlp_cfg),
        "neural": dict(cfg.get("neural", {})),
        "rl": {
            k: cfg.get("rl", {}).get(k)
            for k in ("algorithm", "buffer_type", "per_beta", "n_episodes", "steps")
            if k in cfg.get("rl", {}) or k == "per_beta"
        },
        "experiment": {
            k: cfg["experiment"].get(k)
            for k in (
                "domain",
                "task",
                "model_granularity",
                "participant_list",
                "decoder_mode",
                "condition",
                "integration_type",
                "mlp_episode_fraction",
                "decoder_episode_fraction",
                "dense_reward",
                "finetune_threshold",
                "random_state",
                "upperbound",
                "upperbound_steps",
            )
            if k in cfg.get("experiment", {}) or k == "decoder_mode"
        },
        "decoder_screen_path": str(screen_path),
        "participants_used": sorted(normalize_pid(p) for p in models),
        "participants_skipped": [r["pid"] for r in skipped],
    }
    model_hyperparameters["experiment"]["decoder_mode"] = decoder_mode
    model_hyperparameters["experiment"]["decoder_episode_fraction"] = decoder_fraction
    model_hyperparameters["experiment"]["screen_metric"] = "data_quality"
    model_hyperparameters["experiment"]["dense_reward"] = dense_reward
    model_hyperparameters["neural"]["use_auc_score"] = use_auc_score

    task_df = task_df.copy()
    task_df["participantKey"] = task_df["participantKey"].astype(str)
    task_df["episode"] = pd.to_numeric(task_df["episode"], errors="coerce").astype("Int64")
    ok_pids = set(classifier.models)
    task_df = task_df[
        task_df["participantKey"].map(normalize_pid).isin(ok_pids)
        & task_df[["participantKey", "episode"]].apply(tuple, axis=1).isin(rl_keys)
    ].reset_index(drop=True)
    print(f"RL task rows after holdout filter: {len(task_df)}")
    print(f"Participants in RL loop: {sorted(ok_pids)}")
    print(cfg)

    train_kwargs = dict(
        env=env,
        processor=processor,
        task_df=task_df,
        agent=agent,
        flags=cfg["experiment"]["experiment_list"],
        granularity=granularity,
        means=means,
        episodes_num=cfg["rl"]["n_episodes"],
        clf=classifier,
        ml=modelTrainer,
        fnirs_channel_names=fnirs_channels,
        smoothing_window_size=cfg["neural"]["smoothing_window_size"],
        window_duration_s=cfg["neural"]["window_size_s"],
        shift=cfg["neural"]["temporal_shift"],
        fnirs_rate_hz=cfg["neural"]["fnirs_rate_hz"],
        beta=cfg["neural"]["beta"],
        noise=cfg["mlp"]["model_noise"],
        seed=trial_seed,
        buffer_type=cfg["rl"]["buffer_type"],
        steps=cfg["rl"]["steps"],
        save_results=True,
        save_to_csv=False,
        verbose=verbose,
        finetune_threshold=cfg["experiment"]["finetune_threshold"],
        save_agent=False,
        eval_update=cfg["experiment"]["eval_update"],
        decoder_fit_reports=decoder_fit_reports,
        model_hyperparameters=model_hyperparameters,
        use_auc_score=use_auc_score,
    )

    upperbound_on, upperbound_steps = _resolve_upperbound(cfg, task_df)
    if upperbound_on:
        print(
            f"Upperbound oracle pretraining: {upperbound_steps} labeled steps, "
            "then online post-training"
        )
        train_kwargs["upperbound_steps"] = upperbound_steps
        train_kwargs["use_auc_score"] = False
        cfg.setdefault("experiment", {})["upperbound_steps"] = upperbound_steps
        cfg.setdefault("neural", {})["use_auc_score"] = False

    if cfg["experiment"]["domain"][0].lower() in ("l", "f") and upperbound_on:
        results_dictionary = train_upper(**train_kwargs, success_save_threshold=0.0)
    elif cfg["experiment"]["domain"][0].lower() in ("l", "f"):
        results_dictionary = train(**train_kwargs, success_save_threshold=0.0)
    elif upperbound_on:
        results_dictionary = train_robot_upper(**train_kwargs, success_save_threshold=0.0)
    else:
        results_dictionary = train_robot(**train_kwargs, success_save_threshold=0.5)

    trial_dict = {"parameters": cfg, "results": results_dictionary or {}}

    def flatten_dict(d, parent_key="", sep="_"):
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    flat_trial = flatten_dict(trial_dict)
    csv_path = os.path.join(RESULTS_PATH, "src/results/", RESULTS_FILE_NAME)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    create_results_csv(csv_path, flat_trial)


def create_results_csv(csv_path: str, row: dict) -> None:
    """Append a row, expanding the header if new columns appear."""
    row = {k: ("" if v is None else v) for k, v in row.items()}
    if not os.path.exists(csv_path):
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        old_fields = list(reader.fieldnames or [])
        existing = list(reader)

    fields = list(dict.fromkeys(old_fields + list(row.keys())))
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for prev in existing:
            writer.writerow(prev)
        writer.writerow(row)
