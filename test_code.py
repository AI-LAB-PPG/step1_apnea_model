#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Realtime-style test code

- 앞 90초 calibration으로 ref_mu/ref_sd 계산
- 이후 query 구간은 실시간 sample/packet처럼 순차 처리
- 새 beat가 생길 때마다 최근 context_len=20 beat로 모델 추론
- 긴 결측/저품질 window도 skip하지 않음
- train과 동일하게 NaN/inf는 normalize 후 0으로 처리되어 모델에 들어감
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

import torch
import torch.nn as nn

import matplotlib.pyplot as plt


FS = 25.0
SHORT_GAP_THRESH = 3
BEAT_FEATURES = ["FO_SP_s", "Downstroke_vel", "HR_bpm", "RR_s", "QI"]

RR_MIN_SEC = 0.30
RR_MAX_SEC = 2.00


# ============================================================
# 기본 유틸
# ============================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

# 신호 처리
def butter_bandpass(low: float, high: float, fs: float, order: int = 3):
    nyq = 0.5 * fs
    low_n = max(1e-6, low / nyq)
    high_n = min(0.999, high / nyq)
    return butter(order, [low_n, high_n], btype="band")


def bandpass_filter(x: np.ndarray, fs: float, low: float = 0.5, high: float = 8.0, order: int = 3) -> np.ndarray:
    b, a = butter_bandpass(low, high, fs, order)
    if len(x) < 30:
        return x.astype(float)
    return filtfilt(b, a, x)

# 파형의 1백분위수와 99백분위수를 기준으로 (x-lo)/(hi-lo)를 계산한 후 0~1로 자름
def robust_minmax(x: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)

    lo = np.nanpercentile(x, p_low)
    hi = np.nanpercentile(x, p_high)

    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return np.zeros_like(x, dtype=float)

    y = (x - lo) / (hi - lo)
    return np.clip(y, 0.0, 1.0)


def zero_crossings(x: np.ndarray) -> np.ndarray:
    s = np.sign(x)
    return np.where(np.diff(s) != 0)[0]


def adaptive_prominence(y: np.ndarray, base_prom: float = 0.03) -> float:
    q1, q3 = np.nanquantile(y, [0.25, 0.75])
    iqr = max(1e-6, float(q3 - q1))
    return base_prom * iqr


def detect_sp(ppg_norm: np.ndarray, fs: float, min_rr_sec: float = 0.45, base_prom: float = 0.03) -> np.ndarray:
    min_distance = int(min_rr_sec * fs)
    prom = adaptive_prominence(ppg_norm, base_prom)
    peaks, _ = find_peaks(ppg_norm, distance=max(1, min_distance), prominence=prom)
    return peaks.astype(int)


def refine_sp_indices(ppg_norm: np.ndarray, peaks: np.ndarray, fs: float, window_sec: float = 0.08) -> np.ndarray:
    if window_sec <= 0.0 or peaks.size == 0:
        return peaks

    w = max(1, int(window_sec * fs))
    n = len(ppg_norm)
    refined = []

    for pk in peaks:
        i1, i2 = max(0, pk - w), min(n, pk + w + 1)
        refined.append(i1 + int(np.nanargmax(ppg_norm[i1:i2])))

    return np.array(refined, dtype=int)


@dataclass
class Fiducials:
    FO: Optional[int]
    SP: Optional[int]
    DN: Optional[int]
    DP: Optional[int]


def find_onset_before_peak(ppg_norm, ppg_diff, i_peak, fs, search_sec=0.6):
    i0 = int(max(0, i_peak - search_sec * fs))
    seg = ppg_diff[i0:i_peak + 1]
    zc = zero_crossings(seg)
    cand = [
        i0 + k
        for k in zc
        if k < len(seg) - 1 and seg[k] < 0 <= seg[k + 1]
    ]
    if cand:
        return int(cand[-1])
    return int(i0 + int(np.nanargmin(ppg_norm[i0:i_peak + 1])))


def find_notch_after_peak(ppg_norm, i_peak, fs, search_lo=0.06, search_hi=0.40):
    i1 = i_peak + int(search_lo * fs)
    i2 = min(len(ppg_norm) - 1, i_peak + int(search_hi * fs))
    if i1 >= i2:
        return None
    inv = -ppg_norm[i1:i2]
    mins, _ = find_peaks(inv, prominence=0.005)
    return int(i1 + mins[0]) if mins.size > 0 else None


def _check_fiducial_order(fid: Fiducials) -> bool:
    points = [
        (n, v)
        for n, v in [("FO", fid.FO), ("SP", fid.SP), ("DN", fid.DN), ("DP", fid.DP)]
        if v is not None
    ]
    order = ["FO", "SP", "DN", "DP"]
    prev = -1
    for name, _ in sorted(points, key=lambda x: x[1]):
        curr = order.index(name)
        if curr <= prev:
            return False
        prev = curr
    return True

# 물리적으로 말이 안 되는 fiducial 제거
def clean_fiducials(fid: Fiducials, fs: float) -> Fiducials:
    c = Fiducials(FO=fid.FO, SP=fid.SP, DN=fid.DN, DP=fid.DP)
    if c.FO is not None and c.SP is not None and (c.SP - c.FO) / fs < 0.08:
        c.FO = None
    if c.SP is not None and c.DN is not None and (c.DN - c.SP) / fs < 0.05:
        c.DN = None
    if c.DN is not None and c.DP is not None and (c.DP - c.DN) / fs < 0.04:
        c.DP = None
    if not _check_fiducial_order(c):
        c.DP = None
        if not _check_fiducial_order(c):
            c.DN = None
    return c

def _is_local_minimum(ppg, idx, window_samples=3):
    if idx is None:
        return False

    start = max(0, idx - window_samples)
    end = min(len(ppg), idx + window_samples + 1)

    return ppg[idx] <= np.min(ppg[start:end]) * 1.05


def quality_index(fid: Fiducials, feats: Dict, ppg_norm: np.ndarray, fs: float, rr_s: float = np.nan) -> float:
    if fid.FO is None or fid.SP is None or not _check_fiducial_order(fid):
        return 0.0
    score = 1.0
    amp_sp = feats.get("Amp_SP", np.nan)
    if math.isnan(amp_sp) or amp_sp <= 0:
        score -= 0.4
    t_fo_sp = feats.get("FO_SP_time_s", np.nan)
    if not (0.1 <= t_fo_sp <= 0.6):
        score -= 0.3
    t_sp_dn = feats.get("SP_DN_time_s", np.nan)
    if not math.isnan(t_sp_dn) and not (0.05 <= t_sp_dn <= 0.5):
        score -= 0.1
    if math.isnan(feats.get("Downstroke_vel", np.nan)):
        score -= 0.05
    if fid.DN is not None and not _is_local_minimum(ppg_norm, fid.DN, int(0.04 * fs)):
        score -= 0.2
    # RR 타당성 체크: beat 자체(FO/SP/DN) 모양이 멀쩡해도, 이전 SP와의 간격이
    # 생리적으로 말이 안 되면(missed beat로 RR이 너무 길거나, spurious peak로 너무 짧음)
    # 이 SP를 그대로 믿을 수 없다는 뜻이므로 QI를 깎는다.
    if np.isfinite(rr_s) and not (RR_MIN_SEC <= rr_s <= RR_MAX_SEC):
        score -= 0.4
    return max(0.0, float(score))

# ============================================================
# calibration 90초용 offline beat feature 추출
# ============================================================

def process_raw_to_beat_table_offline(
    raw: np.ndarray,
    fs: float = FS,
    min_rr_sec: float = RR_MIN_SEC,
    max_rr_sec: float = RR_MAX_SEC,
) -> pd.DataFrame:
    raw = np.asarray(raw, dtype=float)
    raw = raw[np.isfinite(raw)]

    if len(raw) < int(fs * 5):
        return pd.DataFrame()

    ppg = bandpass_filter(raw, fs=fs, low=0.5, high=8.0)
    ppg_norm = robust_minmax(ppg)
    diff = np.gradient(ppg_norm) * fs

    sp_idx = detect_sp(ppg_norm, fs, min_rr_sec=0.45, base_prom=0.03)
    sp_idx = refine_sp_indices(ppg_norm, sp_idx, fs, window_sec=0.08)

    if len(sp_idx) < 5:
        return pd.DataFrame()

    rows = []
    prev_sp = None
    beat_idx = 0

    for sp in sp_idx:
        fo = find_onset_before_peak(ppg_norm, diff, sp, fs)
        dn = find_notch_after_peak(ppg_norm, sp, fs)
        fid = clean_fiducials(Fiducials(FO=fo, SP=sp, DN=dn, DP=None), fs)

        def tdiff(a, b):
            return max(0.0, (b - a) / fs) if (a is not None and b is not None) else np.nan

        fo_sp_s = tdiff(fid.FO, fid.SP)
        sp_dn_s = tdiff(fid.SP, fid.DN)

        amp_sp = (
            float(ppg_norm[fid.SP] - ppg_norm[fid.FO])
            if (fid.FO is not None and fid.SP is not None)
            else np.nan
        )

        dn_v = (
            float(np.nanmin(diff[fid.SP: fid.DN + 1]))
            if (fid.SP is not None and fid.DN is not None and fid.DN > fid.SP)
            else np.nan
        )

        rr_raw_for_qi = (
            np.nan
            if prev_sp is None
            else (fid.SP - prev_sp) / fs
        )

        qi = quality_index(
            fid,
            {
                "FO_SP_time_s": fo_sp_s,
                "SP_DN_time_s": sp_dn_s,
                "Amp_SP": amp_sp,
                "Downstroke_vel": dn_v,
            },
            ppg_norm,
            fs,
            rr_s=rr_raw_for_qi,
        )

        rr_s = np.nan if prev_sp is None else (fid.SP - prev_sp) / fs

        # RR sanity check: RealtimeBeatExtractor._extract_new_beats()와 동일한 기준.
        # calibration이 이 체크를 안 거치면 ref_mu/ref_sd가 query와 다른 기준으로
        # 계산되어 normalize 단계에서부터 어긋난다.
        if prev_sp is not None:
            if not np.isfinite(rr_s):
                rr_s = np.nan
            elif rr_s < min_rr_sec:
                # spurious peak로 간주 -> 이 beat 자체를 버림 (prev_sp도 갱신하지 않음)
                continue
            elif rr_s > max_rr_sec:
                # missed beat로 간주 -> RR/HR만 무효화, beat 자체(모양 feature)는 유지
                rr_s = np.nan

        hr_bpm = 60.0 / rr_s if (np.isfinite(rr_s) and rr_s > 0) else np.nan
        prev_sp = fid.SP

        rows.append({
            "FO_SP_s": fo_sp_s,
            "Downstroke_vel": dn_v,
            "HR_bpm": hr_bpm,
            "RR_s": rr_s,
            "QI": qi,
            "sp_sample": int(fid.SP),
            "beat_idx": beat_idx,
        })
        beat_idx += 1

    return pd.DataFrame(rows)


# ============================================================
# train과 비슷한 짧은 결측 보간
# ============================================================

def impute_column_short(col: np.ndarray, thresh: int = SHORT_GAP_THRESH) -> np.ndarray:
    """
    train 코드와 동일한 방향:
    - 1~3 beat 결측: 앞/뒤 값 기반 선형 보간
    - 4 beat 이상 결측: NaN 유지
    """
    col = col.copy().astype(float)
    n = len(col)
    i = 0

    while i < n:
        if not np.isfinite(col[i]):
            j = i
            while j < n and not np.isfinite(col[j]):
                j += 1

            gap_len = j - i

            if gap_len <= thresh:
                v_left = col[i - 1] if i > 0 and np.isfinite(col[i - 1]) else 0.0
                v_right = col[j] if j < n and np.isfinite(col[j]) else 0.0

                for k in range(gap_len):
                    col[i + k] = v_left + (v_right - v_left) * (k + 1) / (gap_len + 1)

            i = j
        else:
            i += 1

    return col


def beat_table_to_seq_for_ref(beat_df: pd.DataFrame) -> np.ndarray:
    if beat_df.empty or len(beat_df) < 5:
        return np.empty((0, len(BEAT_FEATURES)), dtype=np.float32)

    df = beat_df.copy()

    for col in BEAT_FEATURES:
        df[col] = impute_column_short(df[col].to_numpy(float), SHORT_GAP_THRESH)

    return df[BEAT_FEATURES].to_numpy(dtype=np.float32)


def compute_baseline_stats(base_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(base_seq, axis=0)
    sd = np.nanstd(base_seq, axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return mu, sd


def normalize_feature_vector(feat_vec: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """
    train 코드의 normalize_seq와 동일한 핵심:
    - z-score
    - NaN/inf/-inf는 0으로 치환
    """
    out = (feat_vec - mu) / sd
    return np.where(np.isfinite(out), out, 0.0).astype(np.float32)


class CausalFeatureImputer:
    """
    실시간용 짧은 결측 처리.

    주의:
    - 진짜 실시간에서는 미래값을 모르기 때문에 train의 선형보간을 즉시 재현하기 어려움.
    - 여기서는 1~3 beat 결측은 직전 정상값 forward fill.
    - 4 beat 이상 결측은 NaN 유지.
    - 이후 normalize_feature_vector에서 NaN은 0으로 들어감.
    """

    def __init__(self, feature_cols: List[str], max_gap: int = 3):
        self.feature_cols = feature_cols
        self.max_gap = max_gap
        self.last_valid = {c: np.nan for c in feature_cols}
        self.gap_count = {c: 0 for c in feature_cols}

    def transform_one(self, feat: Dict) -> Dict:
        out = dict(feat)

        for c in self.feature_cols:
            v = out.get(c, np.nan)

            if np.isfinite(v):
                self.last_valid[c] = float(v)
                self.gap_count[c] = 0
            else:
                self.gap_count[c] += 1

                if np.isfinite(self.last_valid[c]) and self.gap_count[c] <= self.max_gap:
                    out[c] = self.last_valid[c]
                else:
                    out[c] = np.nan

        return out


# ============================================================
# 모델
# ============================================================

class CausalTransformerBinary(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        context_len: int,
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        causal = torch.triu(
            torch.full((context_len, context_len), float("-inf")),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x):
        n = x.shape[1]
        pos = torch.arange(n, device=x.device)

        h = self.input_proj(x) + self.pos_emb(pos)
        h = self.encoder(h, mask=self.causal_mask)

        return self.head(h[:, -1, :]).squeeze(-1)


# ============================================================
# smoothing + hysteresis
# ============================================================

class RealtimeSmoother:
    def __init__(self, win: int = 5):
        self.win = max(1, int(win))
        self.q = deque(maxlen=self.win)

    def update(self, p: float) -> float:
        self.q.append(float(p))
        return float(np.mean(self.q))


class RealtimeHysteresis:
    def __init__(self, hi: float, lo: float, min_run: int):
        self.hi = float(hi)
        self.lo = float(lo)
        self.min_run = int(min_run)

        self.state = 0
        self.hi_count = 0
        self.lo_count = 0

    def update(self, p_smooth: float) -> int:
        if self.state == 0:
            if p_smooth >= self.hi:
                self.hi_count += 1
            else:
                self.hi_count = 0

            if self.hi_count >= self.min_run:
                self.state = 1
                self.hi_count = 0
                self.lo_count = 0

        else:
            if p_smooth <= self.lo:
                self.lo_count += 1
            else:
                self.lo_count = 0

            if self.lo_count >= self.min_run:
                self.state = 0
                self.hi_count = 0
                self.lo_count = 0

        return int(self.state)


# ============================================================
# 실시간 beat extractor
# ============================================================

class RealtimeBeatExtractor:
    """
    CSV를 실시간 sample stream처럼 처리하기 위한 beat extractor.

    - 최근 rolling_seconds raw buffer 유지
    - buffer에 bandpass + robust minmax 적용
    - SP peak detection
    - 이미 처리한 SP는 제외
    - safe_margin_seconds 만큼 최근 구간은 peak 확정 보류
    """

    def __init__(
            self,
            fs: float = FS,
            rolling_seconds: float = 20.0,
            safe_margin_seconds: float = 1.0,
            min_rr_sec: float = 0.45,
            max_rr_sec: float = 1.5,
    ):
        self.fs = fs
        self.rolling_n = int(rolling_seconds * fs)
        self.safe_margin_n = int(safe_margin_seconds * fs)

        self.min_rr_sec = float(min_rr_sec)
        self.max_rr_sec = float(max_rr_sec)

        self.raw_buffer = deque(maxlen=self.rolling_n)
        self.global_sample_idx = -1
        self.buffer_start_global_idx = 0

        self.last_processed_sp_global: Optional[int] = None
        self.prev_sp_global: Optional[int] = None
        self.beat_idx = 0

    def feed_sample(self, value: float) -> List[Dict]:
        self.global_sample_idx += 1
        self.raw_buffer.append(float(value))
        self.buffer_start_global_idx = self.global_sample_idx - len(self.raw_buffer) + 1

        return self._extract_new_beats()

    def feed_packet(self, values: np.ndarray) -> List[Dict]:
        new_beats = []

        for v in values:
            new_beats.extend(self.feed_sample(float(v)))

        return new_beats

    def _extract_new_beats(self) -> List[Dict]:
        if len(self.raw_buffer) < int(self.fs * 5):
            return []

        raw = np.asarray(self.raw_buffer, dtype=float)

        if not np.all(np.isfinite(raw)):
            raw = raw[np.isfinite(raw)]

        if len(raw) < int(self.fs * 5):
            return []

        ppg = bandpass_filter(raw, fs=self.fs, low=0.5, high=8.0)
        ppg_norm = robust_minmax(ppg)
        diff = np.gradient(ppg_norm) * self.fs

        sp_local = detect_sp(ppg_norm, self.fs, min_rr_sec=0.45, base_prom=0.03)
        sp_local = refine_sp_indices(ppg_norm, sp_local, self.fs, window_sec=0.08)

        if len(sp_local) == 0:
            return []

        new_rows = []
        latest_allowed_local = len(raw) - 1 - self.safe_margin_n

        for sp in sp_local:
            if sp > latest_allowed_local:
                continue

            sp_global = self.buffer_start_global_idx + int(sp)

            if self.last_processed_sp_global is not None and sp_global <= self.last_processed_sp_global:
                continue

            fo = find_onset_before_peak(ppg_norm, diff, int(sp), self.fs)
            dn = find_notch_after_peak(ppg_norm, int(sp), self.fs)
            fid = clean_fiducials(Fiducials(FO=fo, SP=int(sp), DN=dn, DP=None), self.fs)

            def tdiff(a, b):
                return max(0.0, (b - a) / self.fs) if (a is not None and b is not None) else np.nan

            fo_sp_s = tdiff(fid.FO, fid.SP)
            sp_dn_s = tdiff(fid.SP, fid.DN)

            amp_sp = (
                float(ppg_norm[fid.SP] - ppg_norm[fid.FO])
                if (fid.FO is not None and fid.SP is not None)
                else np.nan
            )

            dn_v = (
                float(np.nanmin(diff[fid.SP: fid.DN + 1]))
                if (fid.SP is not None and fid.DN is not None and fid.DN > fid.SP)
                else np.nan
            )
            rr_raw_for_qi = (
                np.nan
                if self.prev_sp_global is None
                else (sp_global - self.prev_sp_global) / self.fs
            )

            qi = quality_index(
                fid,
                {
                    "FO_SP_time_s": fo_sp_s,
                    "SP_DN_time_s": sp_dn_s,
                    "Amp_SP": amp_sp,
                    "Downstroke_vel": dn_v,
                },
                ppg_norm,
                self.fs,
                rr_s=rr_raw_for_qi,
            )

            rr_s = (
                np.nan
                if self.prev_sp_global is None
                else (sp_global - self.prev_sp_global) / self.fs
            )

            # RR sanity check: 너무 가까운 가짜 peak / 너무 먼 peak 제거
            if self.prev_sp_global is not None:
                if not np.isfinite(rr_s):
                    rr_s = np.nan

                elif rr_s < self.min_rr_sec:
                    continue

                elif rr_s > self.max_rr_sec:
                    rr_s = np.nan

            hr_bpm = 60.0 / rr_s if (np.isfinite(rr_s) and rr_s > 0) else np.nan

            row = {
                "FO_SP_s": fo_sp_s,
                "Downstroke_vel": dn_v,
                "HR_bpm": hr_bpm,
                "RR_s": rr_s,
                "QI": qi,
                "sp_sample": int(sp_global),
                "beat_idx": self.beat_idx,
            }

            self.beat_idx += 1
            self.prev_sp_global = sp_global
            self.last_processed_sp_global = sp_global

            new_rows.append(row)

        return new_rows


# ============================================================
# 실시간 detector
# ============================================================

class RealtimeApneaDetector:
    def __init__(
        self,
        model: nn.Module,
        context_len: int,
        ref_mu: np.ndarray,
        ref_sd: np.ndarray,
        threshold_from_train: float,
        hi: Optional[float] = None,
        lo: Optional[float] = None,
        smooth_win: int = 5,
        min_run: int = 3,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()

        self.context_len = int(context_len)
        self.ref_mu = ref_mu.astype(np.float32)
        self.ref_sd = ref_sd.astype(np.float32)

        self.threshold_from_train = float(threshold_from_train)
        self.hi = float(hi) if hi is not None else max(0.55, self.threshold_from_train)
        self.lo = float(lo) if lo is not None else min(0.45, self.threshold_from_train - 0.1)

        self.smoother = RealtimeSmoother(win=smooth_win)
        self.hysteresis = RealtimeHysteresis(hi=self.hi, lo=self.lo, min_run=min_run)

        self.imputer = CausalFeatureImputer(BEAT_FEATURES, max_gap=SHORT_GAP_THRESH)

        self.beat_window = deque(maxlen=self.context_len)
        self.raw_feature_window = deque(maxlen=self.context_len)

        self.device = device

    def prefill_with_ref(self, ref_seq: np.ndarray):
        """
        ref 마지막 (context_len - 1) beat를 정규화 후 beat_window에 push.
        첫 query beat가 들어오면 [ref 19개 + 새 beat 1개] = 20개로 즉시 추론 가능.
        ref_seq는 정규화 전 raw feature (N, 5).
        """
        if len(ref_seq) == 0:
            return

        take = min(self.context_len - 1, len(ref_seq))
        tail = ref_seq[-take:]

        for raw_vec in tail:
            norm_vec = normalize_feature_vector(
                raw_vec.astype(np.float32),
                self.ref_mu,
                self.ref_sd,
            )
            self.beat_window.append(norm_vec)

    def update_with_beat(self, beat_feat: Dict) -> Optional[Dict]:
        """
        train과 동일한 방향으로:
        - 짧은 결측은 causal ffill
        - 긴 결측은 NaN 유지
        - normalize_feature_vector에서 NaN/inf는 0으로 치환
        - low_quality_skip 없이 무조건 추론 진행
        """
        imputed_feat = self.imputer.transform_one(beat_feat)

        raw_vec = np.array([imputed_feat[c] for c in BEAT_FEATURES], dtype=np.float32)

        norm_vec = normalize_feature_vector(raw_vec, self.ref_mu, self.ref_sd)

        self.raw_feature_window.append(imputed_feat)
        self.beat_window.append(norm_vec)

        time_sec = float(beat_feat["sp_sample"]) / FS

        if len(self.beat_window) < self.context_len:
            return {
                "time_sec": time_sec,
                "p_apnea": np.nan,
                "p_apnea_smooth": np.nan,
                "pred_label": None,
                "status": "warming_up",
            }

        x = np.stack(list(self.beat_window), axis=0).astype(np.float32)
        x_t = torch.from_numpy(x[None, :, :]).to(self.device)

        with torch.no_grad():
            logit = self.model(x_t)
            p = torch.sigmoid(logit).cpu().numpy()[0].item()

        p_smooth = self.smoother.update(float(p))
        label = self.hysteresis.update(p_smooth)

        return {
            "time_sec": time_sec,
            "p_apnea": float(p),
            "p_apnea_smooth": float(p_smooth),
            "pred_label": int(label),
            "status": "ok",
        }


# ============================================================
# segment / plot
# ============================================================

def segments_from_labels(times_sec: np.ndarray, labels: np.ndarray) -> List[Dict]:
    valid = np.isfinite(times_sec) & np.isfinite(labels)
    times_sec = times_sec[valid]
    labels = labels[valid].astype(int)

    segments = []

    if len(labels) == 0:
        return segments

    start = 0
    curr = labels[0]

    for i in range(1, len(labels)):
        if labels[i] != curr:
            segments.append({
                "label": int(curr),
                "start_sec": float(times_sec[start]),
                "end_sec": float(times_sec[i - 1]),
            })
            start = i
            curr = labels[i]

    segments.append({
        "label": int(curr),
        "start_sec": float(times_sec[start]),
        "end_sec": float(times_sec[-1]),
    })

    return segments


def plot_realtime_result(
    raw: np.ndarray,
    pred_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    summary: Dict,
    out_png: str,
    ref_seconds: float,
):
    t = np.arange(len(raw)) / FS

    fig = plt.figure(figsize=(16, 9))

    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(t, raw, linewidth=1.0)
    ax1.axvspan(0, ref_seconds, alpha=0.15, color="green", label="Calibration reference")

    for _, row in seg_df.iterrows():
        s = float(row["start_sec"])
        e = float(row["end_sec"])
        lab = int(row["label"])

        if lab == 1:
            ax1.axvspan(s, e, alpha=0.25, color="red", label="Predicted apnea")
        else:
            ax1.axvspan(s, e, alpha=0.08, color="blue", label="Predicted normal")

    onset_sec = summary.get("apnea_onset_sec", None)

    if onset_sec is not None:
        ax1.axvline(
            float(onset_sec),
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Detected onset: {onset_sec:.1f}s",
        )

    ax1.set_title("Realtime-style apnea detection on raw PPG")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("PPG value")

    handles, labels = ax1.get_legend_handles_labels()
    uniq = {}

    for h, l in zip(handles, labels):
        if l not in uniq:
            uniq[l] = h

    ax1.legend(uniq.values(), uniq.keys(), loc="upper right")

    ax2 = plt.subplot(2, 1, 2, sharex=ax1)

    ok_df = pred_df[pred_df["status"] == "ok"].copy()

    if len(ok_df):
        ax2.plot(ok_df["time_sec"], ok_df["p_apnea"], linewidth=1.0, alpha=0.5, label="p_apnea")
        ax2.plot(ok_df["time_sec"], ok_df["p_apnea_smooth"], linewidth=2.0, label="p_apnea_smooth")

    ax2.axhline(float(summary["hi"]), color="red", linestyle="--", linewidth=1.5, label=f"hi={summary['hi']:.2f}")
    ax2.axhline(float(summary["lo"]), color="orange", linestyle="--", linewidth=1.5, label=f"lo={summary['lo']:.2f}")

    if onset_sec is not None:
        ax2.axvline(float(onset_sec), color="red", linestyle="--", linewidth=2)

    ax2.set_title("Realtime apnea probability")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Probability")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="upper right")

    # 위(raw PPG) 그래프와 x축 범위를 완전히 동일하게 고정.
    # sharex만으로는 ok_df가 raw보다 좁은 구간(calibration 이후부터)만 갖고 있어서
    # autoscale이 서로 다른 범위로 잡힐 수 있으므로, raw 신호 전체 구간(0 ~ 끝)을
    # 명시적으로 양쪽 axes에 적용해 픽셀 단위로 정렬시킨다.
    x_min = 0.0
    x_max = float(t[-1]) if len(t) else 0.0
    ax1.set_xlim(x_min, x_max)
    ax2.set_xlim(x_min, x_max)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# main
# ============================================================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--input_csv", type=str, required=True)
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--outdir", type=str, default="test_outputs_realtime_stream")

    ap.add_argument("--ref_seconds", type=float, default=90.0)
    ap.add_argument("--packet_size", type=int, default=5)

    ap.add_argument("--rolling_seconds", type=float, default=20.0)
    ap.add_argument("--safe_margin_seconds", type=float, default=1.0)

    ap.add_argument("--smooth_win", type=int, default=5)
    ap.add_argument("--hi", type=float, default=None)
    ap.add_argument("--lo", type=float, default=None)
    ap.add_argument("--min_run", type=int, default=3)

    args = ap.parse_args()

    ensure_dir(args.outdir)

    df = pd.read_csv(args.input_csv)

    if "value" not in df.columns:
        raise ValueError("input_csv must contain 'value' column")

    raw = df["value"].astype(float).to_numpy()
    ref_n = int(args.ref_seconds * FS)

    if len(raw) <= ref_n + int(10 * FS):
        raise ValueError("input is too short for reference + query")

    # ------------------------------------------------------------
    # 1. 앞 90초 calibration
    # ------------------------------------------------------------
    ref_raw = raw[:ref_n]

    ref_bt = process_raw_to_beat_table_offline(ref_raw, fs=FS)
    ref_seq = beat_table_to_seq_for_ref(ref_bt)

    if len(ref_seq) < 20:
        raise ValueError("reference beat sequence too short. Check 90s calibration quality.")

    ref_mu, ref_sd = compute_baseline_stats(ref_seq)

    ref_quality = {
        "num_ref_beats": int(len(ref_seq)),
        "ref_qi_mean": float(np.nanmean(ref_bt["QI"].to_numpy())) if "QI" in ref_bt.columns and len(ref_bt) else None,
        "ref_hr_mean": float(np.nanmean(ref_bt["HR_bpm"].to_numpy())) if "HR_bpm" in ref_bt.columns and len(ref_bt) else None,
    }

    # ------------------------------------------------------------
    # 2. 모델 로드
    # ------------------------------------------------------------
    ckpt = torch.load(args.model_path, map_location="cpu")
    cfg = ckpt["config"]

    context_len = int(cfg["context_len"])
    threshold_from_train = float(cfg.get("threshold", 0.5))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CausalTransformerBinary(
        input_dim=len(BEAT_FEATURES),
        d_model=int(cfg["d_model"]),
        nhead=int(cfg["nhead"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
        context_len=context_len,
    )

    model.load_state_dict(ckpt["model_state"])

    detector = RealtimeApneaDetector(
        model=model,
        context_len=context_len,
        ref_mu=ref_mu,
        ref_sd=ref_sd,
        threshold_from_train=threshold_from_train,
        hi=args.hi,
        lo=args.lo,
        smooth_win=args.smooth_win,
        min_run=args.min_run,
        device=device,
    )

    detector.prefill_with_ref(ref_seq)

    extractor = RealtimeBeatExtractor(
        fs=FS,
        rolling_seconds=args.rolling_seconds,
        safe_margin_seconds=args.safe_margin_seconds,
        min_rr_sec=RR_MIN_SEC,
        max_rr_sec=RR_MAX_SEC,
    )

    # ------------------------------------------------------------
    # 3. 실시간 stream 시뮬레이션
    # ------------------------------------------------------------
    pred_rows = []
    beat_rows = []

    query_raw = raw[ref_n:]
    global_query_start = ref_n

    # 전체 파일 기준 sample index 유지
    extractor.global_sample_idx = global_query_start - 1

    for start in range(0, len(query_raw), args.packet_size):
        packet = query_raw[start:start + args.packet_size]
        new_beats = extractor.feed_packet(packet)

        for beat_feat in new_beats:
            beat_rows.append(beat_feat)

            result = detector.update_with_beat(beat_feat)

            if result is not None:
                pred_rows.append(result)

    pred_df = pd.DataFrame(pred_rows)
    beat_df = pd.DataFrame(beat_rows)

    pred_csv = os.path.join(args.outdir, "realtime_window_predictions.csv")
    beat_csv = os.path.join(args.outdir, "realtime_beat_features.csv")

    pred_df.to_csv(pred_csv, index=False)
    beat_df.to_csv(beat_csv, index=False)

    # ------------------------------------------------------------
    # 4. segment 생성
    # ------------------------------------------------------------
    valid_pred = pred_df[pred_df["pred_label"].notna()].copy()

    if len(valid_pred):
        segs = segments_from_labels(
            valid_pred["time_sec"].to_numpy(dtype=float),
            valid_pred["pred_label"].to_numpy(dtype=float),
        )
    else:
        segs = []

    seg_df = pd.DataFrame(segs)

    seg_csv = os.path.join(args.outdir, "realtime_segment_predictions.csv")
    seg_df.to_csv(seg_csv, index=False)

    apnea_seg = seg_df[seg_df["label"] == 1] if len(seg_df) else pd.DataFrame()
    onset_sec = None if apnea_seg.empty else float(apnea_seg.iloc[0]["start_sec"])

    summary = {
        "input_csv": args.input_csv,
        "model_path": args.model_path,
        "mode": "realtime_style_streaming_test_no_skip_train_like_zero_fill",
        "fs": FS,
        "ref_seconds": args.ref_seconds,
        "context_len": context_len,
        "packet_size": args.packet_size,
        "rolling_seconds": args.rolling_seconds,
        "safe_margin_seconds": args.safe_margin_seconds,
        "threshold_from_train": threshold_from_train,
        "hi": detector.hi,
        "lo": detector.lo,
        "smooth_win": args.smooth_win,
        "min_run": args.min_run,
        "num_ref_beats": ref_quality["num_ref_beats"],
        "ref_qi_mean": ref_quality["ref_qi_mean"],
        "ref_hr_mean": ref_quality["ref_hr_mean"],
        "num_query_beats_detected": int(len(beat_df)),
        "num_predictions": int(len(pred_df)),
        "num_ok_predictions": int((pred_df["status"] == "ok").sum()) if len(pred_df) else 0,
        "num_warming_up": int((pred_df["status"] == "warming_up").sum()) if len(pred_df) else 0,
        "onset_detected": onset_sec is not None,
        "apnea_onset_sec": onset_sec,
        "final_label": int(valid_pred["pred_label"].iloc[-1]) if len(valid_pred) else None,
    }

    summary_json = os.path.join(args.outdir, "summary.json")

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------
    # 5. plot
    # ------------------------------------------------------------
    out_png = os.path.join(args.outdir, "realtime_result_visualization.png")

    if len(pred_df):
        plot_realtime_result(
            raw=raw,
            pred_df=pred_df,
            seg_df=seg_df,
            summary=summary,
            out_png=out_png,
            ref_seconds=args.ref_seconds,
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved predictions: {pred_csv}")
    print(f"Saved beat features: {beat_csv}")
    print(f"Saved segments: {seg_csv}")
    print(f"Saved summary: {summary_json}")
    print(f"Saved plot: {out_png}")


if __name__ == "__main__":
    main()