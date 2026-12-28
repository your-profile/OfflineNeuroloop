import pandas as pd
import numpy as np
from typing import Tuple, List
import statistics
import scipy.stats
from src.neural.continuous_labels import canonicalize_continuous_frame

'''
DatasetProcessor():
Proccesses and aligns fNIRS data and Reinforcement Learning (RL) task statistic data by timestamp.
Handles building training set for the MLP decoder.
Includes utilities.
'''
class DatasetProcessor:
    def __init__(self, verbose = False):
        self.neural_channels = None
        self.verbose = verbose
        self.gap_threshold_s = 600
        self.fnirs_df = None
        self.label_df = None

    @staticmethod
    def _normalize_pid(value) -> str:
        from src.models.decoder_bank import normalize_pid

        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return ""
        try:
            num = float(value)
            if np.isfinite(num) and num == int(num):
                return normalize_pid(int(num))
        except (TypeError, ValueError):
            pass
        return normalize_pid(value)

    def _pid_series(self, df: pd.DataFrame) -> pd.Series | None:
        for col in ("pid", "participant_id", "participantKey"):
            if col in df.columns:
                return df[col]
        return None

    def _participant_mask(self, df: pd.DataFrame, participant) -> pd.Series | None:
        if participant is None or df is None or len(df) == 0:
            return None
        series = self._pid_series(df)
        if series is None:
            return None
        want = self._normalize_pid(participant)
        return series.map(self._normalize_pid) == want

    def _decoder_train_mask(self, df: pd.DataFrame, decoder_keys) -> np.ndarray:
        """True on rows whose (pid, episode) is in the decoder-train split."""
        if decoder_keys is None:
            return np.ones(len(df), dtype=bool)
        wanted = {
            (self._normalize_pid(pid), int(ep))
            for pid, ep in decoder_keys
            if ep is not None and str(ep) != "<NA>"
        }
        pid_s = self._pid_series(df)
        ep_s = None
        if "episode" in df.columns:
            ep_s = pd.to_numeric(df["episode"], errors="coerce")
        if "episode_label" in df.columns:
            lab = pd.to_numeric(df["episode_label"], errors="coerce")
            ep_s = lab if ep_s is None else ep_s.fillna(lab)
        if pid_s is None or ep_s is None:
            return np.ones(len(df), dtype=bool)
        mask = np.zeros(len(df), dtype=bool)
        for i, (pid, ep) in enumerate(zip(pid_s.to_numpy(), ep_s.to_numpy())):
            if pd.isna(ep):
                continue
            mask[i] = (self._normalize_pid(pid), int(ep)) in wanted
        return mask

    def _group_keys(self, df: pd.DataFrame) -> list[tuple]:
        pid_s = self._pid_series(df)
        if pid_s is None:
            return [("__all__", df)]
        keys = []
        work = df.copy()
        work["_pid"] = pid_s.map(self._normalize_pid)
        if "condition" in work.columns:
            cond = work["condition"]
            cond = cond.groupby(work["_pid"], sort=False).transform(lambda s: s.ffill().bfill())
            work["_cond"] = cond.astype(str)
            grouped = work.groupby(["_pid", "_cond"], sort=False, dropna=False)
            for key, grp in grouped:
                keys.append((key, grp.drop(columns=["_pid", "_cond"])))
        else:
            grouped = work.groupby("_pid", sort=False, dropna=False)
            for key, grp in grouped:
                keys.append((key, grp.drop(columns=["_pid"])))
        return keys

    # aligns fNIRS and RL task statistics by timestamp
    def align_streams(self, 
                      fnirs_df: pd.DataFrame, 
                      task_df: pd.DataFrame, 
                      labels_df: pd.DataFrame, 
                      resample_rate_hz: float = 5.2, 
                      label_tolerance_s: float = 0.3, 
                      neural_channels: List[str] = ["L_O_DSI", "L_D_DSI", "R_O_DSI", "R_D_DSI"], 
                      gap_threshold_s: float = 600, 
                      verbose = False) -> Tuple[pd.DataFrame, List[str]]:

        if self.neural_channels == None:
            self.neural_channels = neural_channels
        
        # compute sampling period
        period_ms = int(1000.0 / resample_rate_hz)
        rule = f"{period_ms}ms"

        fnirs_df = fnirs_df.copy()
        task_df = task_df.copy()
        labels_df = labels_df.copy()

        fnirs_df['time'] = pd.to_datetime(fnirs_df['time'], utc=True)
        task_df['time'] = pd.to_datetime(task_df['time'], utc=True)
        labels_df['time'] = pd.to_datetime(labels_df['time'], utc=True)

        fnirs_df = fnirs_df.sort_values('time').set_index('time')
        task_df = task_df.sort_values('time').set_index('time')
        labels_df = labels_df.sort_values('time').set_index('time')

        # choose fnirs channels
        fnirs_channels = [c for c in fnirs_df.columns if c in neural_channels]
        fnirs_numeric = fnirs_df[fnirs_channels]

        aligned_segments = []
        # Align per participant first to avoid cross-participant time bleed.
        participant_col = None
        # Prefer numeric participant matching when available.
        if "pid" in fnirs_df.columns and "participant_id" in task_df.columns:
            participant_col = ("pid", "participant_id")
        elif "participant_id" in fnirs_df.columns and "participant_id" in task_df.columns:
            participant_col = ("participant_id", "participant_id")
        elif "pid" in fnirs_df.columns and "participantKey" in task_df.columns:
            participant_col = ("pid", "participantKey")

        if participant_col is None:
            fnirs_groups = [("__all__", fnirs_numeric)]
        else:
            fnirs_id_col, task_id_col = participant_col
            fnirs_groups = list(fnirs_numeric.groupby(fnirs_df[fnirs_id_col]))

        for participant_key, fnirs_part in fnirs_groups:
            if participant_col is None:
                task_part = task_df
                labels_part = labels_df
            else:
                _, task_id_col = participant_col
                task_part = task_df[task_df[task_id_col] == participant_key]
                # labels use 'pid' in this project
                if "pid" in labels_df.columns:
                    labels_part = labels_df[labels_df["pid"] == participant_key]
                elif "participant_id" in labels_df.columns:
                    labels_part = labels_df[labels_df["participant_id"] == participant_key]
                else:
                    labels_part = labels_df

            if fnirs_part.empty:
                continue

            gap = fnirs_part.index.to_series().diff().dt.total_seconds()
            segment_id = (gap > gap_threshold_s).cumsum()

            for seg in segment_id.unique():
                fnirs_seg = fnirs_part[segment_id == seg]
                if fnirs_seg.empty:
                    continue

                start = fnirs_seg.index.min()
                end = fnirs_seg.index.max()

                task_seg = task_part.loc[start:end]
                labels_seg = labels_part.loc[start:end]

                # remove duplicates
                if task_seg.index.has_duplicates:
                    task_seg = task_seg.groupby(level=0).last()
                if labels_seg.index.has_duplicates:
                    labels_seg = labels_seg.groupby(level=0).last()

                if task_seg.empty:
                    if self.verbose or verbose:
                        print(f"Skipping empty task segment for participant {participant_key}")
                    continue

                fnirs_resampled = fnirs_seg.resample(rule).mean().interpolate()
                task_resampled = task_seg.resample(rule).ffill()

                labels_resampled = labels_seg.reindex(
                    fnirs_resampled.index,
                    method='nearest',
                    tolerance=pd.Timedelta(seconds=label_tolerance_s)
                )
                labels_resampled = labels_resampled.ffill().infer_objects(copy=False)

                aligned = fnirs_resampled.join(task_resampled, how='left')
                aligned = aligned.join(labels_resampled, how='left', rsuffix='_label')
                aligned_segments.append(aligned)

                if self.verbose or verbose:
                    print(len(fnirs_resampled), len(task_resampled), len(labels_resampled))
          

        # concat
        if len(aligned_segments) == 0:
            aligned = pd.DataFrame(index=fnirs_numeric.index.copy())
        else:
            aligned = pd.concat([seg for seg in aligned_segments if not seg.empty]).sort_index()
        aligned.index.name = 'time'

        return aligned, fnirs_channels

    # Builds balanced dataset for the decoder via downsampling (with step size)
    def build_balanced_dataset(self, 
            aligned_df: pd.DataFrame,
            fnirs_channels: List[str],
            label_col: str = 'label_shifted',
            window_duration_s: float = 6.0,
            resample_rate_hz: float = 5.2,
            random_state: int | None = None,
            granularity: str = "binary",
            return_indices: bool = False,
            step_size_s: int = 0,
            ):

        X, y_binary, y_ternary, y_continuous = self.build_supervised_dataset(
            aligned_df=aligned_df,
            fnirs_channels=fnirs_channels,
            label_col=label_col,
            window_duration_s=window_duration_s,
            resample_rate_hz=resample_rate_hz,  
            step_size_s=step_size_s,
        )

        gs = str(granularity).strip().lower()
        mode = gs[0] if gs else "b"
        rng = np.random.default_rng(random_state)

        def balanced(class_indices, n_per: int):
            parts = [rng.choice(ix, size=n_per, replace=False) for ix in class_indices]
            sel = np.concatenate(parts)
            rng.shuffle(sel)
            return sel

        def pack(sel_arr: np.ndarray, y_out: np.ndarray):
            if return_indices:
                return X[sel_arr], y_out[sel_arr], sel_arr
            return X[sel_arr], y_out[sel_arr]

        if mode == "b":
            y = y_binary
            classes = np.unique(y)
            if len(classes) != 2:
                raise ValueError(f"Expected exactly 2 classes for binary label, got {classes}.")
            idx0 = np.flatnonzero(y == classes[0])
            idx1 = np.flatnonzero(y == classes[1])
            n_per = min(len(idx0), len(idx1))
            if n_per <= 0:
                raise ValueError("No samples in one or both binary classes.")
            sel = balanced([idx0, idx1], n_per)
            return pack(sel, y)

        if mode == "t":
            y = y_ternary
            classes, counts = np.unique(y, return_counts=True)
            if len(classes) != 3:
                raise ValueError(f"Expected exactly 3 classes for ternary label, got {classes}.")
            min_n = int(counts.min())
            med_n = statistics.median(counts.tolist())
            target_n = int(round((min_n + med_n) / 2))
            class_indices = [np.flatnonzero(y == c) for c in classes]
            n_per = min(target_n, *(len(ix) for ix in class_indices))
            if n_per <= 0:
                raise ValueError("No samples available for ternary balancing.")
            sel = balanced(class_indices, n_per)
            return pack(sel, y)

        if mode == "c":
            y = np.asarray(y_continuous, dtype=float)
            n = len(y)
            if n == 0:
                raise ValueError("No samples for continuous target.")
            edges = np.percentile(y, [100.0 / 3.0, 200.0 / 3.0])
            y_bin = np.digitize(y, edges, right=True)
            y_bin = np.clip(y_bin, 0, 2)
            class_indices = [np.flatnonzero(y_bin == k) for k in (0, 1, 2)]
            n_per = min(len(ix) for ix in class_indices)
            if n_per <= 0:
                sel = np.arange(n)
                rng.shuffle(sel)
                return pack(sel, y)
            sel = balanced(class_indices, n_per)
            print(len(y))
            return pack(sel, y)

        raise ValueError(
            f"Unknown granularity {granularity!r}; use 'binary', 'ternary', or 'continuous'."
        )

    # builds unbalanced, supervised dataset for neural decoder
    def build_supervised_dataset_fnirs(self, 
                                 aligned_df: pd.DataFrame,
                                 fnirs_channels: List[str],
                                 window_duration_s: float = 6.0,
                                 resample_rate_hz: float = 10.0,
                                 step_size_s: int = 0) -> Tuple[np.ndarray, np.ndarray]:

        df = aligned_df.copy()
        df = df.dropna(subset=["states"])

        step_period_s = 1.0 / resample_rate_hz
        window_steps = int(round(window_duration_s / step_period_s))
        step_size = max(1, int(round(step_size_s / step_period_s)))

        fnirs_list: List[np.ndarray] = []
        s_list = []

        values = df[fnirs_channels].to_numpy()
        states = df["states"].to_numpy()

        for end_idx in range(window_steps - 1, len(df), step_size):
            start_idx = end_idx - window_steps + 1
            if start_idx < 0:
                continue
            fnirs_window = values[start_idx:end_idx + 1]
            feats = self.compute_window_features(fnirs_window)
            fnirs_list.append(feats)
            s_list.append(states[end_idx])

        try:
            F_list = np.stack(fnirs_list, axis=0)
        except:
            print(window_steps)

        S_list = np.array(s_list)

        return S_list, F_list

    # shifts labels based on time delay from configuration file
    def shift_labels_for_delay(self, 
                    aligned_df: pd.DataFrame,
                    delay_s: float,
                    label_col_binary: str = 'binary_optimal',
                    label_col_ternary: str = 'discrete_optimal',
                    label_col_continuous: str = 'continuous_optimal',
                    verbose: bool = False,
                    delay_by_pid: dict | None = None,
                    decoder_keys=None,
            ) -> pd.DataFrame:
        """Align labels to delayed hemodynamics.

        After the shift, brain at time ``t`` pairs with the event label from
        ``t - delay_s`` (``label_shifted[t] = label[t - delay]``).

        Continuous labels are canonicalized per participant (and condition when
        present). If ``decoder_keys`` is given, polarity and min/max use only
        decoder-train episodes. ``delay_by_pid`` applies each subject's selected
        hemodynamic lag; otherwise ``delay_s`` is used for every row.
        """
        df = aligned_df.copy()
        delay_by_pid = {
            self._normalize_pid(k): float(v) for k, v in (delay_by_pid or {}).items()
        }
        parts = []
        for key, grp in self._group_keys(df):
            part = grp.copy()
            pid = key[0] if isinstance(key, tuple) else key
            lag = delay_by_pid.get(self._normalize_pid(pid), float(delay_s))
            if label_col_continuous in part.columns:
                fit_mask = self._decoder_train_mask(part, decoder_keys)
                part[label_col_continuous] = canonicalize_continuous_frame(
                    part,
                    continuous_col=label_col_continuous,
                    binary_col=label_col_binary,
                    fit_mask=fit_mask,
                )
            if len(part) < 2:
                continue
            dt = (part.index[1] - part.index[0]).total_seconds()
            if not np.isfinite(dt) or dt <= 0:
                dt = 1.0 / 5.2
            shift_periods = int(round(float(lag) / dt))
            gaps = part.index.to_series().diff().dt.total_seconds()
            segment_id = (gaps > self.gap_threshold_s).cumsum()
            for col_shifted, col_orig in [
                ("binary_label_shifted", label_col_binary),
                ("ternary_label_shifted", label_col_ternary),
                ("continuous_label_shifted", label_col_continuous),
            ]:
                part[col_shifted] = np.nan
                for seg in segment_id.unique():
                    mask = segment_id == seg
                    seg_labels = part.loc[mask, col_orig]
                    part.loc[mask, col_shifted] = seg_labels.shift(+shift_periods).values
            parts.append(part)
            if verbose:
                print(
                    f"shift_labels_for_delay: pid={pid} delay_s={lag} "
                    f"periods={shift_periods} rows={len(part)}"
                )

        if not parts:
            df = df.iloc[0:0].copy()
        else:
            df = pd.concat(parts).sort_index()
        df = df.dropna(subset=['binary_label_shifted', 'ternary_label_shifted', 'continuous_label_shifted'])
        keep_cols = ['binary_label_shifted', 'ternary_label_shifted', 'continuous_label_shifted']
        for col in ("pid", "participant_id", "participantKey", "episode", "episode_label", "condition"):
            if col in df.columns:
                keep_cols.append(col)
        self.label_df = df[keep_cols].copy()
        self.fnirs_df = df

        if verbose:
            print(f"shift_labels_for_delay: rows={len(df)}")

        return df


    '''
    Utilities for finding buffer indices
    '''
    @staticmethod
    def _iloc_nearest_sorted_ns(times_ns: np.ndarray, t_ns: np.int64) -> int:
        """Return iloc index of row whose index time is closest."""
        n = int(times_ns.shape[0])
        if n == 0:
            raise ValueError("empty dataframe for nearest time lookup")
        i = int(np.searchsorted(times_ns, t_ns, side="left"))
        if i <= 0:
            return 0
        if i >= n:
            return n - 1
        left = i - 1
        if (times_ns[i] - t_ns) < (t_ns - times_ns[left]):
            return i
        return left

    def _nearest_iloc_from_datetime_index(self, df: pd.DataFrame, cache_tag: str, target_time) -> int:
        df_id_attr = f"_tslookup_dfid_{cache_tag}"
        times_attr = f"_tslookup_times_ns_{cache_tag}"
        cur_id = id(df)
        if getattr(self, df_id_attr, None) != cur_id:
            setattr(self, df_id_attr, cur_id)
            setattr(self, times_attr, pd.DatetimeIndex(df.index).asi8.astype(np.int64, copy=False))
        times_ns = getattr(self, times_attr)
        t_ns = np.int64(pd.Timestamp(target_time).value)
        return self._iloc_nearest_sorted_ns(times_ns, t_ns)

    def get_fnirs_sample(self,
        timestamp,
        temporal_shift: float = 0.0,
        fnirs_channels: List[str] = ["L_O_DSI", "L_D_DSI", "R_O_DSI", "R_D_DSI"],
        participant=None,
    ):
        df = self.fnirs_df
        mask = self._participant_mask(df, participant)
        if mask is not None:
            df = df.loc[mask]
        if df is None or len(df) == 0:
            return None
        # Convert temporal_shift to Timedelta if it isn't already
        if not isinstance(temporal_shift, pd.Timedelta):
            temporal_shift = pd.Timedelta(seconds=temporal_shift)

        # Find closest fNIRS sample to (timestamp + temporal_shift)
        target_time = timestamp + temporal_shift

        if "time" in df.columns:
            closest_idx = int((df["time"] - target_time).abs().argmin())
        else:
            closest_idx = self._nearest_iloc_from_datetime_index(df, "fnirs", target_time)

        fnirs_neural_data = df.iloc[closest_idx][fnirs_channels]

        return fnirs_neural_data

    def get_fnirs_window(
        self,
        timestamp,
        window_duration_s: float = 8.0,
        fnirs_channels: List[str] | None = None,
        min_fill: float = 0.85,
        temporal_shift: float = 0.0,
        participant=None,
    ):
        """Return raw fNIRS window [T, C] ending at ``timestamp + temporal_shift``.

        ``temporal_shift`` is the hemodynamic lag: for an event at ``timestamp``,
        the delayed brain response is read ``temporal_shift`` seconds later.
        Uses the aligned ``fnirs_df`` stream (not the RL-step buffer), so short
        episodes still see a full context from the continuous recording.
        """
        df = self.fnirs_df
        mask = self._participant_mask(df, participant)
        if mask is not None:
            df = df.loc[mask]
        if df is None or len(df) < 2:
            return None
        channels = list(fnirs_channels or self.neural_channels or [])
        if not channels:
            return None

        target = pd.Timestamp(timestamp) + pd.Timedelta(seconds=float(temporal_shift))
        if target.tzinfo is None:
            target = target.tz_localize("UTC")
        else:
            target = target.tz_convert("UTC")

        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex):
            return None
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        else:
            idx = idx.tz_convert("UTC")

        t0 = target - pd.Timedelta(seconds=float(window_duration_s))
        seg = df.loc[(idx >= t0) & (idx <= target), channels]
        if len(seg) < 2:
            return None
        span = (seg.index[-1] - seg.index[0]).total_seconds()
        if span < float(window_duration_s) * float(min_fill):
            return None
        return seg.to_numpy(dtype=float)

    def get_window_label(
        self,
        timestamp,
        window_duration_s: float = 8.0,
        granularity: str = "binary",
        ambig_lo: float = 0.25,
        ambig_hi: float = 0.75,
        min_majority: float = 0.5,
        temporal_shift: float = 0.0,
        participant=None,
    ):
        """Window-aggregated label matching ``src.eval.features.build_windows``.

        Looks up the pre-shifted label columns over the neural window ending at
        ``timestamp + temporal_shift``. With ``shift_labels_for_delay`` applied,
        that yields the event label from ``timestamp`` (brain lags the event).

        Returns (label, valid). ``valid=False`` for ambiguous binary / weak
        discrete majority (those windows are dropped in eval).
        """
        df = self.label_df
        mask = self._participant_mask(df, participant)
        if mask is not None:
            df = df.loc[mask]
        if df is None or len(df) < 2:
            return None, False
        g = str(granularity).lower().strip()
        if g.startswith("c"):
            col = "continuous_label_shifted"
        elif g.startswith("t") or g.startswith("d"):
            col = "ternary_label_shifted"
        else:
            col = "binary_label_shifted"

        target = pd.Timestamp(timestamp) + pd.Timedelta(seconds=float(temporal_shift))
        if target.tzinfo is None:
            target = target.tz_localize("UTC")
        else:
            target = target.tz_convert("UTC")
        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex):
            return None, False
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        else:
            idx = idx.tz_convert("UTC")

        t0 = target - pd.Timedelta(seconds=float(window_duration_s))
        labs = df.loc[(idx >= t0) & (idx <= target), col].dropna().to_numpy(dtype=float)
        if len(labs) < 5:
            return None, False

        if g.startswith("c"):
            return float(labs.mean()), True
        if g.startswith("t") or g.startswith("d"):
            vals, counts = np.unique(np.round(labs).astype(int), return_counts=True)
            maj = vals[np.argmax(counts)]
            if counts.max() / len(labs) < min_majority:
                return int(maj), False
            return int(maj), True
        m = float(labs.mean())
        if ambig_lo < m < ambig_hi:
            return int(m >= 0.5), False
        return int(m >= 0.5), True

    def get_label_sample(self,
        timestamp,
        temporal_shift: float = 0.0,
        label_types: List[str] = ['binary_label_shifted', 'ternary_label_shifted', 'continuous_label_shifted'],
        participant=None,
    ):
        df = self.label_df
        mask = self._participant_mask(df, participant)
        if mask is not None:
            df = df.loc[mask]
        if df is None or len(df) == 0:
            return None
        # Convert temporal_shift to Timedelta if it isn't already
        if not isinstance(temporal_shift, pd.Timedelta):
            temporal_shift = pd.Timedelta(seconds=temporal_shift)

        # Find closest fNIRS sample to (timestamp + temporal_shift)
        target_time = timestamp + temporal_shift

        if "time" in df.columns:
            closest_idx = int((df["time"] - target_time).abs().argmin())
        else:
            closest_idx = self._nearest_iloc_from_datetime_index(df, "label", target_time)

        label_data = df.iloc[closest_idx][label_types]

        if label_data.isna().any() or label_data.isnull().any():
            return label_data.fillna(0.0)

        return label_data

    def build_supervised_dataset(self, 
                                 aligned_df: pd.DataFrame,
                                 fnirs_channels: List[str],
                                 label_col: str = 'label_shifted',
                                 window_duration_s: float = 6.0,
                                 resample_rate_hz: float = 10.0,
                                 use_shifted_data: bool = True,
                                 step_size_s: int = 0) -> Tuple[np.ndarray, np.ndarray]:
      
        if use_shifted_data:
            binary_label_col = 'binary_'+label_col
            ternary_label_col = 'ternary_'+label_col
            continuous_label_col = 'continuous_'+label_col
        else:
            binary_label_col = 'binary_optimal'
            ternary_label_col = 'discrete_optimal'
            continuous_label_col = 'continuous_optimal'

        df = aligned_df.copy()
        df = df.dropna(subset=[binary_label_col, ternary_label_col, continuous_label_col])

        step_period_s = 1.0 / resample_rate_hz
        window_steps = int(round(window_duration_s / step_period_s))
        step_size = max(1, int(round(step_size_s / step_period_s)))

        X_list: List[np.ndarray] = []
        y_list_binary, y_list_ternary, y_list_continuous = [], [], []

        values = df[fnirs_channels].to_numpy()
        labels_binary = df[binary_label_col].to_numpy()
        labels_ternary = df[ternary_label_col].to_numpy()
        labels_continuous = df[continuous_label_col].to_numpy()

        # Sliding window with configurable step_size
        for end_idx in range(window_steps - 1, len(df), step_size):
            start_idx = end_idx - window_steps + 1
            if start_idx < 0:
                continue
            X_window = values[start_idx:end_idx + 1]
            feats = self.compute_window_features(X_window)
            X_list.append(feats)
            y_list_binary.append(labels_binary[end_idx])
            y_list_ternary.append(labels_ternary[end_idx])
            y_list_continuous.append(labels_continuous[end_idx])

        try:
            X = np.stack(X_list, axis=0)
        except Exception as e:
            print(f"Error stacking X_list, window_steps={window_steps}, error: {e}")

        y_binary = np.array(y_list_binary)
        y_ternary = np.array(y_list_ternary)
        y_continuous = np.array(y_list_continuous)

        return X, y_binary, y_ternary, y_continuous
 

    def compute_window_features(self, X: np.ndarray) -> np.ndarray:
        from scipy.stats import skew, kurtosis

        """compute_window_features(X: ndarray):
            Feature extraction for an offline window from the fnirs buffer [T, C] time x channels."""

        if X is None or len(X) < 2:
            return None

        mean = X.mean(axis=0)
        std = X.std(axis=0)

        t = np.arange(len(X))[:, None]
        t_centered = t - t.mean()
        denom = (t_centered ** 2).sum()

        if denom == 0:
            slope = np.zeros(X.shape[1])
            intercept = mean  # fallback to mean as intercept if no change
        else:
            slope = (t_centered * (X - X.mean(axis=0))).sum(axis=0) / denom
            intercept = X.mean(axis=0) - slope * t.mean()

        # Skewness and kurtosis per channel
        skewness = skew(X, axis=0, bias=False)
        kurt = kurtosis(X, axis=0, fisher=True, bias=False)

        # combine features
        features = np.concatenate([mean, std, slope, intercept, skewness, kurt], axis=0)
        return features