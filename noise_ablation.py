#!/usr/bin/env python3
"""Two-stage noise ablation.

Stage 1 is the original beta sweep at model_noise=0.
Stage 2 reads those results, picks the best Beta for each
domain / task / granularity / condition, then builds a noise sweep
on those locked parameters.

python noise_ablation.py --results src/results/trial_results_finetuning.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from experiment_sweep import (
    REPO_ROOT,
    finalize_specs,
    iter_trial_specs,
    load_sweep,
    write_manifest,
)
DEFAULT_METRIC = "results_success_rate"
NOISE_VALS = [0.0, 0.5, 1.0]


def _parse_metric(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text or text.lower() in ("nan", "none"):
        return None
    if text.startswith("[") or "," in text:
        try:
            arr = pd.Series(eval(text, {"__builtins__": {}}, {})).astype(float)
            if arr.empty:
                return None
            return float(arr.iloc[-1])
        except Exception:
            pass
    try:
        return float(text)
    except ValueError:
        return None


def _param_col(df: pd.DataFrame, name: str) -> str | None:
    for cand in (f"parameters_{name}", name):
        if cand in df.columns:
            return cand
    return None


def select_best_betas(
    results: pd.DataFrame,
    *,
    metric: str = DEFAULT_METRIC,
) -> pd.DataFrame:
    """Return one row per domain/task/granularity/condition with the winning beta."""
    df = results.copy()
    metric_col = metric if metric in df.columns else _param_col(df, metric)
    if metric_col is None:
        raise ValueError(f"Metric column {metric!r} not found in results")

    domain_col = _param_col(df, "experiment_domain") or _param_col(df, "domain")
    task_col = _param_col(df, "experiment_task")
    gran_col = _param_col(df, "experiment_model_granularity")
    cond_col = _param_col(df, "experiment_condition")
    beta_col = _param_col(df, "neural_beta")
    noise_col = _param_col(df, "mlp_model_noise")
    dense_col = _param_col(df, "experiment_dense_reward")
    required = [domain_col, task_col, gran_col, cond_col, beta_col]
    if any(c is None for c in required):
        raise ValueError(
            "Results CSV is missing parameter columns needed to pick best beta: "
            f"{required}"
        )

    df["_metric"] = df[metric_col].map(_parse_metric)
    df = df[df["_metric"].notna()].copy()
    if noise_col is not None:
        noise = pd.to_numeric(df[noise_col], errors="coerce").fillna(0.0)
        df = df[noise == 0.0].copy()
    df[beta_col] = pd.to_numeric(df[beta_col], errors="coerce")
    df = df[df[beta_col].notna()].copy()

    group_cols = [domain_col, task_col, gran_col, cond_col]
    if dense_col is not None:
        group_cols.append(dense_col)

    rows = []
    for keys, grp in df.groupby(group_cols, dropna=False):
        means = grp.groupby(beta_col)["_metric"].mean()
        if means.empty:
            continue
        best_beta = float(means.idxmax())
        rec = {
            "domain": keys[0],
            "task": keys[1],
            "granularity": keys[2],
            "condition": keys[3],
            "dense_reward": (
                str(keys[4]).strip().lower() in ("true", "1", "yes")
                if dense_col is not None
                else False
            ),
            "best_beta": best_beta,
            "mean_metric": float(means.loc[best_beta]),
            "metric": metric,
            "n_trials": int(len(grp[grp[beta_col] == best_beta])),
        }
        rows.append(rec)
    return pd.DataFrame(rows)


def _lookup_best(best: pd.DataFrame, spec: dict, domain_yaml: dict) -> float | None:
    exp = domain_yaml.get("experiment", {})
    domain = str(exp.get("domain", spec.get("domain_key", "")))
    dense = bool(exp.get("dense_reward", False))
    sub = best[
        (best["task"].astype(str) == str(spec["task"]))
        & (best["granularity"].astype(str).str.lower() == str(spec["granularity"]).lower())
        & (best["condition"].astype(str) == str(spec["condition"]))
    ]
    if "domain" in best.columns:
        sub = sub[sub["domain"].astype(str).str.lower().str.startswith(domain[:1].lower())]
    if "dense_reward" in best.columns:
        dense_vals = sub["dense_reward"].map(lambda v: str(v).strip().lower() in ("true", "1", "yes"))
        sub = sub[dense_vals == dense]
    if sub.empty:
        return None
    return float(sub.iloc[0]["best_beta"])


def build_noise_manifest(
    *,
    results_csv: Path,
    sweep_path: Path,
    output_path: Path,
    metric: str = DEFAULT_METRIC,
    noise_vals: list[float] | None = None,
    best_csv: Path | None = None,
) -> tuple[int, pd.DataFrame]:
    results = pd.read_csv(results_csv)
    best = select_best_betas(results, metric=metric)
    if best_csv is not None:
        best_csv.parent.mkdir(parents=True, exist_ok=True)
        best.to_csv(best_csv, index=False)

    sweep = load_sweep(sweep_path)
    sweep["ablations"] = [{"key": ["mlp", "model_noise"], "vals": list(noise_vals or NOISE_VALS)}]
    specs = iter_trial_specs(sweep)
    kept = []
    yaml_cache: dict[str, dict] = {}
    for spec in specs:
        domain_cfg_path = spec.get("domain_config") or ""
        if domain_cfg_path not in yaml_cache:
            path = Path(domain_cfg_path)
            if not path.is_absolute():
                path = REPO_ROOT / path
            with open(path) as f:
                yaml_cache[domain_cfg_path] = yaml.safe_load(f) or {}
        beta = _lookup_best(best, spec, yaml_cache[domain_cfg_path])
        if beta is None:
            continue
        overrides = {}
        if spec.get("overrides"):
            try:
                overrides = json.loads(spec["overrides"]) if isinstance(spec["overrides"], str) else dict(spec["overrides"])
            except Exception:
                overrides = {}
        overrides.setdefault("neural", {})["beta"] = beta
        spec = dict(spec)
        spec["overrides"] = json.dumps(overrides, sort_keys=True)
        kept.append(spec)

    valid = finalize_specs(kept)
    write_manifest(valid, output_path)
    return len(valid), best


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pick best Beta from original experiments and write a noise ablation manifest."
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Merged original-experiment results CSV",
    )
    parser.add_argument(
        "-s",
        "--sweep",
        type=Path,
        default=REPO_ROOT / "configs/experiments/sweep_hpc_PER.yaml",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=REPO_ROOT / "manifests/noise_ablation.csv",
    )
    parser.add_argument(
        "--best-csv",
        type=Path,
        default=REPO_ROOT / "src/results/best_beta_by_condition.csv",
    )
    parser.add_argument("--metric", default=DEFAULT_METRIC)
    parser.add_argument("--noise", nargs="+", type=float, default=NOISE_VALS)
    args = parser.parse_args()

    n, best = build_noise_manifest(
        results_csv=args.results,
        sweep_path=args.sweep,
        output_path=args.output,
        metric=args.metric,
        noise_vals=args.noise,
        best_csv=args.best_csv,
    )
    print(f"Best betas:\n{best.to_string(index=False)}")
    print(f"Wrote {n} noise-ablation trials to {args.output}")


if __name__ == "__main__":
    main()
