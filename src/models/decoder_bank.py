"""Per-participant decoder bank for single-subject and ensemble RL use."""

from __future__ import annotations

from typing import Any

import numpy as np


def normalize_pid(participant) -> str:
    """Map participantKey ('010RW') or int/str id to zero-padded pid ('010')."""
    if participant is None:
        return ""
    s = str(participant)
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return s
    if len(digits) >= 3 and not s.isdigit():
        return digits[:3].zfill(3)
    return digits.zfill(3)


class SubjectDecoderBank:
    """Sklearn-like wrapper over {pid: fitted_estimator}.

    Modes
    -----
    single_subject / matched
        ``predict_for(X, participant)`` uses that subject's model.
        Plain ``predict`` uses the last ``set_participant`` / falls back to majority
        model if unset (prefer passing participant through get_neural_signal).
    ensemble
        Soft-vote (proba mean) or hard-vote / mean for continuous.
    """

    def __init__(
        self,
        models: dict[str, Any],
        *,
        mode: str = "ensemble",
        granularity: str = "binary",
        reports: dict[str, Any] | None = None,
        soft_weights: dict[str, float] | None = None,
    ):
        if not models:
            raise ValueError("SubjectDecoderBank requires at least one fitted model")
        self.models = {normalize_pid(k): v for k, v in models.items()}
        self.mode = str(mode).lower().strip()
        self.granularity = str(granularity).lower().strip()
        self.reports = reports or {}
        self.soft_weights = {
            normalize_pid(k): float(v) for k, v in (soft_weights or {}).items()
        }
        self._active_pid: str | None = None
        self.classes_ = self._infer_classes()

    def soft_weight_for(self, participant=None) -> float:
        """Per-subject soft gate weight (default 1.0 if unset)."""
        pid = normalize_pid(participant) if participant is not None else self._active_pid
        if not pid:
            return 1.0
        if pid in self.soft_weights:
            return float(self.soft_weights[pid])
        return 1.0

    def temporal_shift_for(self, participant=None) -> float | None:
        """Hemodynamic lag selected when this subject's decoder was trained."""
        pid = normalize_pid(participant) if participant is not None else self._active_pid
        if not pid:
            return None
        model = self.models.get(pid)
        if model is not None and getattr(model, "temporal_shift", None) is not None:
            return float(model.temporal_shift)
        report = self.reports.get(pid)
        if report is None:
            report = self.reports.get(str(pid))
        if isinstance(report, dict):
            for key in ("lag_selected", "temporal_shift"):
                if report.get(key) is not None:
                    return float(report[key])
        return None

    def _infer_classes(self):
        for m in self.models.values():
            if hasattr(m, "classes_"):
                return np.asarray(m.classes_)
        if self.granularity.startswith("t"):
            return np.asarray([0, 1, 2])
        if self.granularity.startswith("c"):
            return None
        return np.asarray([0, 1])

    def set_participant(self, participant) -> None:
        self._active_pid = normalize_pid(participant)

    def _resolve(self, participant=None):
        pid = normalize_pid(participant) if participant is not None else self._active_pid
        if pid and pid in self.models:
            return self.models[pid], pid
        if self.mode in ("single_subject", "matched", "per_subject"):
            raise KeyError(
                f"No decoder for participant {pid!r}. "
                f"Available: {sorted(self.models)}"
            )
        # ensemble fallback for unmatched pid: use all models
        return None, pid

    def predict_for(self, X, participant):
        X = np.asarray(X)
        model, _ = self._resolve(participant)
        if model is not None:
            return model.predict(X)
        return self.predict(X)

    def predict_proba_for(self, X, participant):
        X = np.asarray(X)
        model, _ = self._resolve(participant)
        if model is not None:
            if hasattr(model, "predict_proba"):
                return model.predict_proba(X)
            raise AttributeError("model has no predict_proba")
        return self.predict_proba(X)

    def reset_streams(self) -> None:
        """Reset streaming state (e.g. causal EMA) on any child decoders that support it."""
        for m in self.models.values():
            if hasattr(m, "reset_stream"):
                m.reset_stream()

    def predict_and_proba_raw_for(self, X_raw, participant, timestamp=None):
        """Combined raw [T,C] prediction + probability (updates stateful decoders once)."""
        model, _ = self._resolve(participant)
        if model is None:
            usable = [
                (pid, m)
                for pid, m in self.models.items()
                if hasattr(m, "predict_and_proba_raw") or hasattr(m, "predict_raw")
            ]
            if not usable:
                raise AttributeError("no models with raw prediction")
            preds, probas, ws = [], [], []
            for pid, m in usable:
                w_i = self.soft_weight_for(pid)
                if hasattr(m, "predict_and_proba_raw"):
                    p_i, pr_i = m.predict_and_proba_raw(X_raw, timestamp=timestamp)
                    preds.append(p_i[0])
                    probas.append(pr_i[0])
                else:
                    preds.append(m.predict_raw(X_raw)[0])
                    if hasattr(m, "predict_proba_raw"):
                        try:
                            probas.append(m.predict_proba_raw(X_raw)[0])
                        except Exception:
                            pass
                ws.append(w_i)
            w = np.asarray(ws, dtype=float)
            w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
            if self.granularity.startswith("c"):
                return np.asarray([float(np.dot(w, preds))]), "regression"
            if len(probas) == len(usable):
                avg_proba = np.average(probas, axis=0, weights=w)
                cls = self.classes_ if self.classes_ is not None else np.arange(len(avg_proba))
                return np.asarray([cls[int(np.argmax(avg_proba))]]), np.asarray([avg_proba])
            score: dict[int, float] = {}
            for v, w_i in zip(preds, ws):
                iv = int(v)
                score[iv] = score.get(iv, 0.0) + float(w_i)
            return np.asarray([max(score, key=score.get)]), "regression"

        if hasattr(model, "predict_and_proba_raw"):
            return model.predict_and_proba_raw(X_raw, timestamp=timestamp)
        if hasattr(model, "predict_raw"):
            pred = model.predict_raw(X_raw)
            try:
                proba = model.predict_proba_raw(X_raw)
            except Exception:
                proba = "regression"
            return pred, proba
        raise AttributeError("model has no predict_raw")

    def predict_raw_for(self, X_raw, participant, timestamp=None):
        """Predict from raw [T,C] window when subject models expose predict_raw."""
        model, _ = self._resolve(participant)
        if model is None:
            # ensemble raw: soft-weighted vote / mean over subjects
            usable = [(pid, m) for pid, m in self.models.items() if hasattr(m, "predict_raw")]
            if not usable:
                raise AttributeError("no models with predict_raw")
            if self.granularity.startswith("c"):
                preds, ws = [], []
                for pid, m in usable:
                    preds.append(float(m.predict_raw(X_raw)[0]))
                    ws.append(self.soft_weight_for(pid))
                w = np.asarray(ws, dtype=float)
                w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
                return np.asarray([float(np.dot(w, preds))])
            # weighted hard vote
            score: dict[int, float] = {}
            for pid, m in usable:
                if hasattr(m, "predict_and_proba_raw"):
                    v = int(m.predict_raw(X_raw, timestamp=timestamp)[0])
                else:
                    v = int(m.predict_raw(X_raw)[0])
                score[v] = score.get(v, 0.0) + self.soft_weight_for(pid)
            return np.asarray([max(score, key=score.get)])
        if hasattr(model, "predict_and_proba_raw"):
            return model.predict_raw(X_raw, timestamp=timestamp)
        if hasattr(model, "predict_raw"):
            return model.predict_raw(X_raw)
        raise AttributeError("model has no predict_raw")

    def predict_proba_raw_for(self, X_raw, participant, timestamp=None):
        model, _ = self._resolve(participant)
        if model is None:
            usable = [(pid, m) for pid, m in self.models.items() if hasattr(m, "predict_proba_raw")]
            if not usable:
                raise AttributeError("no models with predict_proba_raw")
            probas, ws = [], []
            for pid, m in usable:
                if hasattr(m, "predict_and_proba_raw"):
                    probas.append(m.predict_proba_raw(X_raw, timestamp=timestamp)[0])
                else:
                    probas.append(m.predict_proba_raw(X_raw)[0])
                ws.append(self.soft_weight_for(pid))
            w = np.asarray(ws, dtype=float)
            w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
            return np.asarray([np.average(probas, axis=0, weights=w)])
        if hasattr(model, "predict_and_proba_raw"):
            return model.predict_proba_raw(X_raw, timestamp=timestamp)
        if hasattr(model, "predict_proba_raw"):
            return model.predict_proba_raw(X_raw)
        raise AttributeError("model has no predict_proba_raw")

    def predict(self, X):
        X = np.asarray(X)
        if self.mode in ("single_subject", "matched", "per_subject"):
            model, _ = self._resolve(None)
            return model.predict(X)

        # ensemble
        if self.granularity.startswith("c"):
            preds = np.column_stack([m.predict(X) for m in self.models.values()])
            return preds.mean(axis=1)

        if all(hasattr(m, "predict_proba") for m in self.models.values()):
            proba = self.predict_proba(X)
            return self.classes_[np.argmax(proba, axis=1)]

        # hard vote
        votes = np.column_stack([m.predict(X).astype(int) for m in self.models.values()])
        out = []
        for row in votes:
            vals, counts = np.unique(row, return_counts=True)
            out.append(vals[np.argmax(counts)])
        return np.asarray(out)

    def predict_proba(self, X):
        X = np.asarray(X)
        if self.mode in ("single_subject", "matched", "per_subject"):
            model, _ = self._resolve(None)
            return model.predict_proba(X)

        probas, ws = [], []
        for pid, m in self.models.items():
            if not hasattr(m, "predict_proba"):
                raise AttributeError("ensemble predict_proba requires classifiers with predict_proba")
            p = m.predict_proba(X)
            # align columns to self.classes_
            if self.classes_ is not None and hasattr(m, "classes_"):
                aligned = np.zeros((len(X), len(self.classes_)), dtype=float)
                for j, c in enumerate(m.classes_):
                    if c in self.classes_:
                        aligned[:, list(self.classes_).index(c)] = p[:, j]
                probas.append(aligned)
            else:
                probas.append(p)
            ws.append(self.soft_weight_for(pid))
        w = np.asarray(ws, dtype=float)
        w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
        return np.average(probas, axis=0, weights=w)

    def __repr__(self) -> str:
        return (
            f"SubjectDecoderBank(mode={self.mode!r}, "
            f"n={len(self.models)}, pids={sorted(self.models)})"
        )
