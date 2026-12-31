#!/usr/bin/env python3
"""A1 + IMU V6 offline fusion & Manhattan wall extraction pipeline.

Fixes verified against V5-R1/R2/R3 on `imu-20261229_5-来回两圈+45度倾斜+上下.json.gz`:
  1. Remove dead code branch & mirror sign bug; use proper right-handed SO(3)
     quaternion integration + Mahony adaptive gravity correction.
  2. Auto-select the quietest static window across the recording for gyro bias.
  3. ESP32 monotonic clock lower-envelope regression to suppress WiFi arrival jitter.
  4. Correct scan deskew direction (`reverse=True`, tunable/auto `offset_ms`).
  5. Height-band filtering (`|z|`) + cv2.line Log-Odds ray-carving grid
     (eliminates 45-deg tilted floor/ceiling hits & permanent first-hit ghosts).
  6. Wide (tx, ty, yaw) relocalization across telemetry gaps (`esp_dt > 0.4s`).
  7. Global [-45°, +45°) Manhattan wall extraction with band-contiguous runs
     (no `percentile(2,98)` stretching across empty space), bidirectional L/T
     corner snap + overhang trim, doorway detection, short furniture-hint split,
     and optional 0°/90° CAD alignment.

Usage:
    python fuse_v6.py --input "path/to/imu-xxx.json.gz" --out "./out_v6"
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Data loading & clock sync
# ---------------------------------------------------------------------------

def load_recording(path: str) -> dict:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sync_esp_clock(pm: np.ndarray, esp: np.ndarray) -> Tuple[np.ndarray, dict]:
    """Map hardware `esp_ms` to `phone_mono` via lower-envelope linear fit.

    WiFi delivery latency is one-sided (packets arrive late, never early), so
    using a low quantile (p5) of the residual removes burst jitter while keeping
    the exact hardware scan cadence.
    """
    t_esp = esp - esp[0]
    t_pm = pm - pm[0]
    if len(pm) < 10 or (t_esp[-1] - t_esp[0]) < 1000:
        return pm.copy(), {"synced": False}
    k = max(5, min(30, len(pm) // 6))
    slope = float(
        (np.median(t_pm[-k:]) - np.median(t_pm[:k]))
        / max(1.0, np.median(t_esp[-k:]) - np.median(t_esp[:k]))
    )
    resid = t_pm - slope * t_esp
    delay_p5 = float(np.percentile(resid, 5))
    pm_clean = pm[0] + slope * t_esp + delay_p5
    info = {
        "synced": True,
        "slope": round(slope, 6),
        "delay_p5_ms": round(delay_p5, 2),
        "max_late_ms": round(float(np.max(resid - delay_p5)), 2),
        "jitter_std_ms": round(float(np.std(resid)), 2),
        "esp_dt_med_ms": round(float(np.median(np.diff(esp))), 2),
    }
    return pm_clean, info


def find_quietest_bias(
    mono: np.ndarray, gyro: np.ndarray, acc: np.ndarray, win_samples: int = 80
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Find the quietest contiguous static window anywhere in the recording."""
    gn = np.linalg.norm(gyro, axis=1)
    an = np.linalg.norm(acc, axis=1)
    g_med = float(np.median(an))
    static = (gn < 4.0) & (np.abs(an - g_med) < 0.45)

    best_score = float("inf")
    best_sel = None
    best_label = "fallback"

    # Scan sliding windows inside static candidates (prefer lowest max std)
    if static.sum() >= 20:
        n = len(mono)
        step = max(1, win_samples // 4)
        for i in range(0, max(1, n - win_samples + 1), step):
            sl = slice(i, min(n, i + win_samples))
            if static[sl].mean() < 0.85:
                continue
            dt_span = mono[sl.stop - 1] - mono[sl.start]
            if dt_span > 2500:
                continue
            g_w = gyro[sl][static[sl]]
            std = g_w.std(axis=0)
            score = float(np.linalg.norm(std))
            if score < best_score:
                best_score = score
                idx = np.arange(i, min(n, i + win_samples))[static[sl]]
                best_sel = idx
                best_label = f"window[{i}:{i + len(g_w)}]"

    if best_sel is None:
        # Fallback: all quiet samples or zero bias
        idx = np.where((gn < 6.0) & (np.abs(an - g_med) < 0.7))[0]
        if len(idx) >= 15:
            best_sel = idx
            best_label = "relaxed_global"
        else:
            return np.zeros(3), np.arange(min(20, len(mono))), {
                "label": "zero_fallback", "n": 0, "std": [0.0, 0.0, 0.0]
            }

    bias = np.median(gyro[best_sel], axis=0)
    info = {
        "label": best_label,
        "n": int(len(best_sel)),
        "t_rel_s": [
            round(float((mono[best_sel[0]] - mono[0]) / 1000.0), 2),
            round(float((mono[best_sel[-1]] - mono[0]) / 1000.0), 2),
        ],
        "bias_deg_s": np.round(bias, 3).tolist(),
        "gyro_std_deg_s": np.round(gyro[best_sel].std(axis=0), 3).tolist(),
        "acc_norm_mean": round(float(an[best_sel].mean()), 3),
    }
    return bias, best_sel, info


def verify_imu_chirality(mono: np.ndarray, gyro: np.ndarray, acc: np.ndarray) -> dict:
    """Empirically verify gyro-to-acc handedness using d(acc_hat)/dt ≈ -ω × acc_hat."""
    an = np.linalg.norm(acc, axis=1)
    gn = np.linalg.norm(gyro, axis=1)
    u = acc / np.maximum(an[:, None], 1e-6)
    g_med = float(np.median(an))
    idx = [
        i for i in range(4, len(mono) - 4)
        if 0.02 < (mono[i + 3] - mono[i - 3]) / 1000.0 < 0.25
        and abs(an[i] - g_med) < 0.8
        and gn[i] > 15.0
    ]
    if len(idx) < 30:
        return {"checked": False, "n_samples": len(idx)}
    obs = np.array([(u[i + 3] - u[i - 3]) / ((mono[i + 3] - mono[i - 3]) / 1000.0) for i in idx])
    u_m = u[idx]
    g_m = np.radians(gyro[idx])
    pred = -np.cross(g_m, u_m)
    corr = float(np.sum(obs * pred) / max(1e-12, math.sqrt(np.sum(obs**2) * np.sum(pred**2))))
    return {
        "checked": True,
        "n_samples": len(idx),
        "right_handed_corr": round(corr, 4),
        "acc_z_rest_sign": -1 if float(np.median(acc[:, 2])) < 0 else 1,
    }


# ---------------------------------------------------------------------------
# Proper SO(3) quaternion attitude estimator (Mahony adaptive gravity fusion)
# ---------------------------------------------------------------------------

def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def qmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def q_align(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / np.linalg.norm(v_from)
    b = v_to / np.linalg.norm(v_to)
    c = float(a @ b)
    if c > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if c < -0.999999:
        ax = np.cross(a, np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0]))
        return np.array([0.0, *(ax / np.linalg.norm(ax))])
    ax = np.cross(a, b)
    s = math.sqrt((1.0 + c) * 2.0)
    return np.array([s / 2.0, *(ax / s)])


def slerp(qa: np.ndarray, qb: np.ndarray, t: float) -> np.ndarray:
    dot = float(qa @ qb)
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.9995:
        q = qa + t * (qb - qa)
        return q / np.linalg.norm(q)
    th = math.acos(max(-1.0, min(1.0, dot)))
    return (math.sin((1.0 - t) * th) * qa + math.sin(t * th) * qb) / math.sin(th)


def estimate_so3_attitude(
    mono: np.ndarray,
    gyro: np.ndarray,
    acc: np.ndarray,
    bias: np.ndarray,
    alpha: float = 0.015,
    up_sign: Optional[float] = None,
) -> List[np.ndarray]:
    """Integrate proper right-handed gyro in SO(3) with adaptive gravity feedback."""
    an = np.linalg.norm(acc, axis=1)
    g_ref = float(np.median(an))
    if up_sign is None:
        # Handle upside-down mounting / gravity-down convention automatically
        up_sign = -1.0 if float(np.median(acc[:min(50, len(acc)), 2])) < 0 else 1.0

    acc_init = np.median(acc[:min(30, len(acc))], axis=0)
    up0 = up_sign * acc_init / np.linalg.norm(acc_init)
    q = q_align(up0, np.array([0.0, 0.0, 1.0]))
    qs = [q.copy()]

    for i in range(1, len(mono)):
        dt = (mono[i] - mono[i - 1]) / 1000.0
        if 0.0 < dt < 0.1:
            om = np.radians(gyro[i] - bias)
            ang = float(np.linalg.norm(om)) * dt
            if ang > 1e-9:
                ax = om / np.linalg.norm(om)
                q = qmul(q, np.array([math.cos(ang / 2.0), *(ax * math.sin(ang / 2.0))]))
                q /= np.linalg.norm(q)
            an_i = float(an[i])
            if alpha > 0.0 and an_i > 1.0:
                up_meas = up_sign * acc[i] / an_i
                R = qmat(q)
                up_pred = R.T @ np.array([0.0, 0.0, 1.0])
                gn_i = float(np.linalg.norm(gyro[i] - bias))
                w = alpha * math.exp(-((an_i - g_ref) / 0.45) ** 2) / (1.0 + (gn_i / 60.0) ** 2)
                delta = w * np.cross(up_meas, up_pred)
                da = float(np.linalg.norm(delta))
                if da > 1e-12:
                    q = qmul(q, np.array([math.cos(da / 2.0), *(delta / da * math.sin(da / 2.0))]))
                    q /= np.linalg.norm(q)
        qs.append(q.copy())
    return qs


def quat_at(mono_list: List[float], mono_arr: np.ndarray, qs: List[np.ndarray], t_ms: float) -> np.ndarray:
    i = bisect.bisect_left(mono_list, t_ms)
    if i <= 0:
        return qs[0]
    if i >= len(qs):
        return qs[-1]
    t = (t_ms - mono_arr[i - 1]) / max(1e-6, mono_arr[i] - mono_arr[i - 1])
    return slerp(qs[i - 1], qs[i], min(1.0, max(0.0, t)))


# ---------------------------------------------------------------------------
# Deskewed frame generation & auto offset calibration
# ---------------------------------------------------------------------------

def ortho_sharpness(pts2d: np.ndarray) -> float:
    if len(pts2d) < 50:
        return 0.0
    best = 0
    for deg in range(0, 90, 2):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        b0 = np.floor((pts2d[:, 0] * c + pts2d[:, 1] * s) / 0.04).astype(np.int32)
        b1 = np.floor((-pts2d[:, 0] * s + pts2d[:, 1] * c) / 0.04).astype(np.int32)
        _, c0 = np.unique(b0, return_counts=True)
        _, c1 = np.unique(b1, return_counts=True)
        sc = int((c0 * c0).sum() + (c1 * c1).sum())
        if sc > best:
            best = sc
    return best / (len(pts2d) ** 2)


def build_deskewed_frames(
    a1: list,
    pm_clean: np.ndarray,
    mono_arr: np.ndarray,
    qs: List[np.ndarray],
    scan_period_ms: float,
    offset_ms: float,
    reverse: bool,
    min_range: float = 0.15,
    max_range: float = 8.0,
) -> List[dict]:
    mono_list = mono_arr.tolist()
    frames = []
    for fi, f in enumerate(a1):
        t_end = float(pm_clean[fi]) + offset_ms
        R_ref = qmat(quat_at(mono_list, mono_arr, qs, t_end))
        tilt_deg = math.degrees(math.acos(min(1.0, abs(float(R_ref[2, 2])))))
        ranges = f["frame"]["data"]["ranges"]
        n_beams = len(ranges)
        pts = []
        for k, v in enumerate(ranges):
            if not v or not (min_range < v < max_range):
                continue
            kk = (n_beams - 1 - k) if reverse else k
            ti = t_end - scan_period_ms + (kk / max(1, n_beams)) * scan_period_ms
            R_ti = qmat(quat_at(mono_list, mono_arr, qs, ti))
            ang = k * (2.0 * math.pi / max(1, n_beams))
            local = np.array([math.sin(ang) * v, math.cos(ang) * v, 0.0])
            pts.append(R_ti @ local)
        pw = np.array(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)
        frames.append({
            "fi": fi,
            "t_s": float((pm_clean[fi] - pm_clean[0]) / 1000.0),
            "tilt_deg": tilt_deg,
            "pw": pw,
        })
    return frames


def auto_calibrate_deskew(
    a1: list,
    pm_clean: np.ndarray,
    mono_arr: np.ndarray,
    gyro: np.ndarray,
    qs: List[np.ndarray],
    scan_period_ms: float,
) -> Tuple[bool, float, dict]:
    """Select `(reverse, offset_ms)` maximizing orthogonality sharpness on fast flat frames."""
    gn = np.linalg.norm(gyro, axis=1)
    mono_list = mono_arr.tolist()
    fast_fis = []
    for fi in range(len(a1)):
        R = qmat(quat_at(mono_list, mono_arr, qs, float(pm_clean[fi])))
        tilt = math.degrees(math.acos(min(1.0, abs(float(R[2, 2])))))
        i = bisect.bisect_left(mono_list, float(pm_clean[fi]))
        i0 = max(0, i - 12)
        if tilt < 18.0 and i > i0 and float(np.mean(gn[i0:i])) > 45.0:
            fast_fis.append(fi)
    if len(fast_fis) < 3:
        return True, 60.0, {"auto": False, "reason": f"only {len(fast_fis)} fast flat frames"}

    sub_a1 = [a1[i] for i in fast_fis]
    sub_pm = pm_clean[fast_fis]
    best = (-1.0, True, 60.0)
    table = []
    for rev in (False, True):
        for off in range(-60, 161, 20):
            frs = build_deskewed_frames(sub_a1, sub_pm, mono_arr, qs, scan_period_ms, float(off), rev)
            sc = float(np.mean([ortho_sharpness(fr["pw"][:, :2]) for fr in frs]))
            if off in (-40, 0, 40, 60, 80, 120):
                table.append({"reverse": rev, "offset_ms": off, "sharpness": round(sc, 4)})
            if sc > best[0]:
                best = (sc, rev, float(off))
    return best[1], best[2], {
        "auto": True,
        "n_fast_frames": len(fast_fis),
        "best_reverse": best[1],
        "best_offset_ms": best[2],
        "best_sharpness": round(best[0], 4),
        "sweep_sample": table,
    }


# ---------------------------------------------------------------------------
# 2D ICP + Gap Relocalization + Log-Odds Ray-Carving Occupancy Grid
# ---------------------------------------------------------------------------

def icp_2d(
    pts_xy: np.ndarray,
    map_pts: np.ndarray,
    x: float,
    y: float,
    dyaw: float,
    max_da: float = 0.12,
    max_dt: float = 0.35,
) -> Tuple[float, float, float, float, float, np.ndarray]:
    tree = cKDTree(map_pts)
    tx, ty, ta = x, y, dyaw
    sub = pts_xy[::2]
    for it in range(15):
        c, s = math.cos(ta), math.sin(ta)
        p = sub @ np.array([[c, -s], [s, c]]).T + np.array([tx, ty])
        dist, idx = tree.query(p)
        thr = 0.25 if it < 6 else 0.10
        m = dist < thr
        if m.sum() < 25:
            break
        A, B = p[m], map_pts[idx[m]]
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        da = max(-max_da, min(max_da, math.atan2(R[1, 0], R[0, 0])))
        ta += da
        c2, s2 = math.cos(da), math.sin(da)
        R2 = np.array([[c2, -s2], [s2, c2]])
        tn = R2 @ np.array([tx, ty]) + (cb - R2 @ ca)
        dx, dy = float(tn[0] - tx), float(tn[1] - ty)
        step_d = math.hypot(dx, dy)
        if step_d > max_dt:
            dx *= max_dt / step_d
            dy *= max_dt / step_d
        tx += dx
        ty += dy
    c, s = math.cos(ta), math.sin(ta)
    wpts = pts_xy @ np.array([[c, -s], [s, c]]).T + np.array([tx, ty])
    dist, _ = tree.query(wpts)
    return tx, ty, ta, float(np.median(dist)), float(np.mean(dist < 0.08)), wpts


def coarse_relocalize(
    pts_xy: np.ndarray, map_pts: np.ndarray, x: float, y: float, dyaw: float, rad: float
) -> Tuple[float, float, float]:
    tree = cKDTree(map_pts)
    sub = pts_xy[::5]
    best = (-1.0, x, y, dyaw)
    for ddeg in np.arange(-25.0, 25.1, 5.0):
        a = dyaw + math.radians(ddeg)
        c, s = math.cos(a), math.sin(a)
        rp = sub @ np.array([[c, -s], [s, c]]).T
        for ddx in np.arange(-rad, rad + 1e-6, 0.2):
            for ddy in np.arange(-rad, rad + 1e-6, 0.2):
                dd, _ = tree.query(rp + np.array([x + ddx, y + ddy]))
                sc = float(np.mean(dd < 0.12))
                if sc > best[0]:
                    best = (sc, x + ddx, y + ddy, a)
    return best[1], best[2], best[3]


def ray_update_logodds(
    grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    x0: float,
    y0: float,
    pts_xy: np.ndarray,
    w_hit: float,
    w_miss: float,
) -> None:
    H, W = grid.shape
    cx = int(math.floor((x0 - ox) / res))
    cy = int(math.floor((y0 - oy) / res))
    if not (0 <= cx < W and 0 <= cy < H):
        return
    miss = np.zeros((H, W), dtype=np.uint8)
    hit_x, hit_y = [], []
    for px, py in pts_xy:
        ex = int(math.floor((px - ox) / res))
        ey = int(math.floor((py - oy) / res))
        dx, dy = ex - cx, ey - cy
        ln = math.hypot(dx, dy)
        if ln > 2.0:
            ex2 = int(round(cx + dx * (ln - 1.5) / ln))
            ey2 = int(round(cy + dy * (ln - 1.5) / ln))
            cv2.line(miss, (cx, cy), (ex2, ey2), 1, 1)
        if 0 <= ex < W and 0 <= ey < H:
            hit_x.append(ex)
            hit_y.append(ey)
    grid -= w_miss * miss
    if hit_x:
        grid[hit_y, hit_x] += w_hit
    np.clip(grid, -4.0, 8.0, out=grid)


# ---------------------------------------------------------------------------
# Global Manhattan wall extractor (band-contiguous runs, doorway, furniture split)
# ---------------------------------------------------------------------------

def _has_free_space_through_gap(
    grid: np.ndarray, ox: float, oy: float, res: float,
    p1: Tuple[float, float], p2: Tuple[float, float],
    nx: float, ny: float, free_thr: float = -0.3,
) -> bool:
    """Return True if rays frequently traverse freely across the gap segment."""
    H, W = grid.shape
    n_s = max(5, int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / res))
    free_cnt = 0
    tot_cnt = 0
    for t in np.linspace(0.15, 0.85, n_s):
        gx = p1[0] + (p2[0] - p1[0]) * t
        gy = p1[1] + (p2[1] - p1[1]) * t
        side_free = 0
        for s in (-0.18, -0.09, 0.0, 0.09, 0.18):
            ix = int(math.floor((gx + nx * s - ox) / res))
            iy = int(math.floor((gy + ny * s - oy) / res))
            if 0 <= ix < W and 0 <= iy < H and grid[iy, ix] < free_thr:
                side_free += 1
        tot_cnt += 1
        if side_free >= 3:
            free_cnt += 1
    return (free_cnt / max(1, tot_cnt)) >= 0.5


def extract_manhattan_walls(
    grid: np.ndarray,
    ox: float,
    oy: float,
    res: float = 0.03,
    occ_thr: float = 1.8,
    min_neighbors: int = 2,
    merge_radius_m: float = 0.18,
    bridge_gap_m: float = 0.28,
    doorway_min_m: float = 0.55,
    doorway_max_m: float = 1.20,
    min_wall_len_m: float = 0.45,
    furniture_max_len_m: float = 0.70,
    snap_dist_m: float = 0.30,
) -> dict:
    occ = (grid > occ_thr).astype(np.uint8)
    nb = cv2.boxFilter(occ, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    occ = (occ == 1) & (nb >= min_neighbors)
    ys, xs = np.where(occ)
    if len(xs) < 50:
        return {"walls": [], "furniture_hint": [], "doorways": [], "theta0_deg": 0.0}

    pts = np.column_stack([(xs + 0.5) * res, (ys + 0.5) * res])
    sub = pts[::max(1, len(pts) // 4000)]

    def score(th: float) -> int:
        c, s = math.cos(th), math.sin(th)
        b0 = np.floor((sub[:, 0] * c + sub[:, 1] * s) / res).astype(np.int32)
        b1 = np.floor((-sub[:, 0] * s + sub[:, 1] * c) / res).astype(np.int32)
        _, c0 = np.unique(b0, return_counts=True)
        _, c1 = np.unique(b1, return_counts=True)
        return int((c0 * c0).sum() + (c1 * c1).sum())

    # Full [-45°, +45°) search covers all 360° orientations for Manhattan layouts
    best_sc, best_th = -1, 0.0
    for deg in np.arange(-45.0, 45.0, 0.5):
        th = math.radians(deg)
        sc = score(th)
        if sc > best_sc:
            best_sc, best_th = sc, th
    for ddeg in np.arange(-0.5, 0.51, 0.1):
        th = best_th + math.radians(ddeg)
        sc = score(th)
        if sc > best_sc:
            best_sc, best_th = sc, th

    c, s = math.cos(-best_th), math.sin(-best_th)
    rot = np.column_stack([pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c])
    minx, miny = float(rot[:, 0].min()), float(rot[:, 1].min())
    gx = np.floor((rot[:, 0] - minx) / res).astype(np.int32)
    gy = np.floor((rot[:, 1] - miny) / res).astype(np.int32)
    cell_set = set(zip(gy.tolist(), gx.tolist()))

    def band_runs(transpose: bool) -> List[list]:
        bridge = max(1, round(bridge_gap_m / res))
        rows: Dict[int, List[int]] = {}
        for yv, xv in cell_set:
            r, col = (xv, yv) if transpose else (yv, xv)
            rows.setdefault(r, []).append(col)
        row_runs = []
        for r, cols in rows.items():
            cols.sort()
            st = 0
            for i in range(1, len(cols) + 1):
                if i == len(cols) or cols[i] - cols[i - 1] > bridge + 1:
                    lo, hi, n = cols[st], cols[i - 1], i - st
                    if hi - lo + 1 >= 5 and n >= 0.35 * (hi - lo + 1):
                        row_runs.append([r, lo, hi, n])
                    st = i
        row_runs.sort(key=lambda z: -z[3])
        mrows = max(1, round(merge_radius_m / res))
        used_r = [False] * len(row_runs)
        out = []
        for i in range(len(row_runs)):
            if used_r[i]:
                continue
            grp = [row_runs[i]]
            used_r[i] = True
            changed = True
            while changed:
                changed = False
                lo = min(z[1] for z in grp)
                hi = max(z[2] for z in grp)
                tot0 = sum(z[3] for z in grp)
                cy = sum(z[0] * z[3] for z in grp) / tot0
                for j in range(len(row_runs)):
                    if used_r[j] or abs(row_runs[j][0] - cy) > mrows:
                        continue
                    ov = min(hi, row_runs[j][2]) - max(lo, row_runs[j][1])
                    if ov >= -bridge:
                        grp.append(row_runs[j])
                        used_r[j] = True
                        changed = True
            # Collect true occupied columns inside this band (NEVER stretch across empty gaps)
            col_hits: Dict[int, int] = {}
            for r0, lo0, hi0, _ in grp:
                for col in rows[r0]:
                    if lo0 <= col <= hi0:
                        col_hits[col] = col_hits.get(col, 0) + 1
            tot = sum(z[3] for z in grp)
            cy2 = sum(z[0] * z[3] for z in grp) / tot
            rms_cm = math.sqrt(sum(((z[0] - cy2) ** 2) * z[3] for z in grp) / tot) * res * 100.0
            scols = sorted(col_hits.keys())
            st = 0
            for k in range(1, len(scols) + 1):
                if k == len(scols) or scols[k] - scols[k - 1] > bridge + 1:
                    lo2, hi2 = scols[st], scols[k - 1]
                    length = (hi2 - lo2 + 1) * res
                    if length >= min_wall_len_m:
                        sup_pts = sum(col_hits[xv] for xv in scols[st:k])
                        out.append([(cy2 + 0.5) * res, lo2 * res, (hi2 + 1) * res, rms_cm, sup_pts])
                    st = k
        return out

    # [x1, y1, x2, y2, is_horiz, rms_cm, pts]
    segs = []
    for r in band_runs(False):
        segs.append([minx + r[1], miny + r[0], minx + r[2], miny + r[0], True, r[3], r[4]])
    for r in band_runs(True):
        segs.append([minx + r[0], miny + r[1], minx + r[0], miny + r[2], False, r[3], r[4]])

    # Bidirectional L/T corner snap AND overhang trim
    for a in segs:
        for b in segs:
            if a[4] == b[4]:
                continue
            ix = b[0] if a[4] else a[0]
            iy = a[1] if a[4] else b[1]
            along = ix if a[4] else iy
            lo, hi = (a[0], a[2]) if a[4] else (a[1], a[3])
            blo, bhi = (b[1], b[3]) if a[4] else (b[0], b[2])
            cross = iy if a[4] else ix
            if not (blo - snap_dist_m <= cross <= bhi + snap_dist_m):
                continue
            if lo - snap_dist_m <= along <= lo + snap_dist_m and along < hi - min_wall_len_m * 0.6:
                if a[4]: a[0] = ix
                else: a[1] = iy
            elif hi - snap_dist_m <= along <= hi + snap_dist_m and along > lo + min_wall_len_m * 0.6:
                if a[4]: a[2] = ix
                else: a[3] = iy

    segs = [z for z in segs if math.hypot(z[2] - z[0], z[3] - z[1]) >= min_wall_len_m]

    # Classify isolated short segments as furniture hints (keep corner-connected walls!)
    def touches_other(idx: int, tol: float = 0.22) -> int:
        a = segs[idx]
        hits = 0
        for j, b in enumerate(segs):
            if j == idx or a[4] == b[4]:
                continue
            ix = b[0] if a[4] else a[0]
            iy = a[1] if a[4] else b[1]
            on_a = (a[0] - tol <= ix <= a[2] + tol) if a[4] else (a[1] - tol <= iy <= a[3] + tol)
            on_b = (b[1] - tol <= iy <= b[3] + tol) if a[4] else (b[0] - tol <= ix <= b[2] + tol)
            if on_a and on_b:
                hits += 1
        return hits

    c2, s2 = math.cos(best_th), math.sin(best_th)
    def back_world(x: float, y: float) -> Tuple[float, float]:
        return (ox + x * c2 - y * s2, oy + x * s2 + y * c2)

    # Detect doorway candidates between collinear segments with free-space traversal
    doorways = []
    for hf in (True, False):
        same = sorted(
            [z for z in segs if z[4] == hf],
            key=lambda z: (z[1], z[0]) if hf else (z[0], z[1]),
        )
        for i in range(len(same) - 1):
            a, b = same[i], same[i + 1]
            fa, fb = (a[1], b[1]) if hf else (a[0], b[0])
            gap = (b[0] - a[2]) if hf else (b[1] - a[3])
            if abs(fa - fb) <= merge_radius_m and doorway_min_m <= gap <= doorway_max_m:
                p1 = back_world(a[2], a[1]) if hf else back_world(a[0], a[3])
                p2 = back_world(b[0], b[1]) if hf else back_world(b[0], b[1])
                nx, ny = (-s2, c2) if hf else (c2, s2)
                if _has_free_space_through_gap(grid, ox, oy, res, p1, p2, nx, ny):
                    doorways.append({
                        "start": [round(p1[0], 3), round(p1[1], 3)],
                        "end": [round(p2[0], 3), round(p2[1], 3)],
                        "width_m": round(float(gap), 2),
                    })

    walls, furniture = [], []
    for i, z in enumerate(segs):
        length = math.hypot(z[2] - z[0], z[3] - z[1])
        p1, p2 = back_world(z[0], z[1]), back_world(z[2], z[3])
        rec = {
            "start": [round(p1[0], 3), round(p1[1], 3)],
            "end": [round(p2[0], 3), round(p2[1], 3)],
            "length_m": round(float(length), 2),
            "angle_deg": round(float(math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0), 1),
            "rms_cm": round(float(z[5]), 1),
            "support_pts": int(z[6]),
        }
        if length <= furniture_max_len_m and touches_other(i) == 0:
            furniture.append(rec)
        else:
            walls.append(rec)

    walls.sort(key=lambda w: -w["length_m"])
    for idx, w in enumerate(walls):
        w["id"] = f"W{idx + 1}"
    furniture.sort(key=lambda w: -w["length_m"])
    return {
        "walls": walls,
        "furniture_hint": furniture,
        "doorways": doorways,
        "theta0_deg": round(math.degrees(best_th), 2),
    }


def rotate_xy(x: float, y: float, angle_rad: float) -> Tuple[float, float]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (x * c - y * s, x * s + y * c)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_panel(
    title: str,
    pts_xy: np.ndarray,
    walls: List[dict],
    furniture: Optional[List[dict]] = None,
    doorways: Optional[List[dict]] = None,
    traj: Optional[List[Tuple[float, float]]] = None,
    free_xy: Optional[np.ndarray] = None,
    wall_col: Tuple[int, int, int] = (250, 250, 250),
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> np.ndarray:
    PH, PW = 520, 520
    img = np.full((PH, PW, 3), (28, 16, 10), dtype=np.uint8)
    if len(pts_xy) == 0:
        return img
    if bounds is None:
        minx, maxx = float(pts_xy[:, 0].min()) - 0.35, float(pts_xy[:, 0].max()) + 0.35
        miny, maxy = float(pts_xy[:, 1].min()) - 0.35, float(pts_xy[:, 1].max()) + 0.35
    else:
        minx, maxx, miny, maxy = bounds
    sc = min((PW - 48) / max(0.5, maxx - minx), (PH - 72) / max(0.5, maxy - miny))

    def uv(x: float, y: float) -> Tuple[int, int]:
        return (
            int(PW / 2 + (x - (minx + maxx) / 2) * sc),
            int(PH / 2 + 16 - (y - (miny + maxy) / 2) * sc),
        )

    if free_xy is not None and len(free_xy):
        for x, y in free_xy[::2]:
            u, v = uv(float(x), float(y))
            if 0 <= u < PW and 0 <= v < PH:
                img[v, u] = (54, 32, 18)

    for x, y in pts_xy:
        u, v = uv(float(x), float(y))
        if 1 <= u < PW - 1 and 1 <= v < PH - 1:
            img[v - 1 : v + 1, u - 1 : u + 1] = (100, 220, 75)

    if traj:
        tp = np.array([uv(p[0], p[1]) for p in traj], dtype=np.int32)
        cv2.polylines(img, [tp], False, (65, 195, 250), 1, cv2.LINE_AA)

    if furniture:
        for w in furniture:
            cv2.line(img, uv(*w["start"]), uv(*w["end"]), (130, 130, 150), 1, cv2.LINE_AA)

    if doorways:
        for dw in doorways:
            cv2.line(img, uv(*dw["start"]), uv(*dw["end"]), (60, 170, 255), 2, cv2.LINE_AA)

    for w in walls:
        cv2.line(img, uv(*w["start"]), uv(*w["end"]), wall_col, 2, cv2.LINE_AA)

    cv2.putText(img, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 248), 1, cv2.LINE_AA)
    return img


def render_z_histogram(z_tilted: np.ndarray, z_band: float = 0.22) -> np.ndarray:
    img = np.full((520, 480, 3), (28, 16, 10), dtype=np.uint8)
    if len(z_tilted) == 0:
        cv2.putText(img, "No tilted frames (>=25 deg)", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        return img
    hist, edges = np.histogram(z_tilted, bins=np.arange(-2.0, 2.05, 0.05))
    mxh = max(1, int(hist.max()))
    for i, cnt in enumerate(hist):
        y_px = int(475 - (edges[i] + 2.0) / 4.0 * 415)
        w_px = int(cnt / mxh * 330)
        if abs(edges[i]) <= z_band:
            col = (80, 225, 100)   # wall band kept
        elif edges[i] < -z_band:
            col = (80, 140, 255)   # floor / furniture dropped
        else:
            col = (255, 165, 80)   # ceiling dropped
        cv2.rectangle(img, (85, y_px - 3), (85 + w_px, y_px + 2), col, -1)
    for zv in (-1.5, -1.0, -0.5, -z_band, 0.0, z_band, 0.5, 1.0, 1.5):
        y_px = int(475 - (zv + 2.0) / 4.0 * 415)
        cv2.line(img, (75, y_px), (440, y_px), (85, 85, 95), 1)
        cv2.putText(img, f"{zv:+.2f}m", (10, y_px + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (205, 210, 220), 1)
    cv2.putText(img, f"Tilted(>=25deg) Z hist (green=|z|<={z_band:.2f}m)", (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 244, 248), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_v6(
    input_path: str,
    out_dir: str,
    res: float = 0.03,
    offset_ms: Optional[float] = None,
    reverse: Optional[bool] = None,
    alpha: float = 0.015,
    z_flat: float = 0.35,
    z_tilt: float = 0.22,
    tilt_skip_deg: float = 50.0,
    align_manhattan: bool = True,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    d = load_recording(input_path)
    imu = d["imu"]
    a1 = d["a1"]

    mono = np.array([r["mono"] for r in imu], dtype=np.float64)
    gyro = np.array([r["gyro"] for r in imu], dtype=np.float64)
    acc = np.array([r["acc"] for r in imu], dtype=np.float64)
    pm = np.array([f["phone_mono"] for f in a1], dtype=np.float64)
    esp = np.array([f["frame"]["esp_ms"] for f in a1], dtype=np.float64)

    pm_clean, sync_info = sync_esp_clock(pm, esp)
    scan_period_ms = float(np.median(np.diff(esp)))
    chirality = verify_imu_chirality(mono, gyro, acc)
    bias, _, bias_info = find_quietest_bias(mono, gyro, acc)
    qs = estimate_so3_attitude(mono, gyro, acc, bias, alpha=alpha)

    if offset_ms is None or reverse is None:
        auto_rev, auto_off, deskew_info = auto_calibrate_deskew(a1, pm_clean, mono, gyro, qs, scan_period_ms)
        if reverse is None:
            reverse = auto_rev
        if offset_ms is None:
            offset_ms = auto_off
    else:
        deskew_info = {"auto": False, "reverse": reverse, "offset_ms": offset_ms}

    frames = build_deskewed_frames(a1, pm_clean, mono, qs, scan_period_ms, float(offset_ms), bool(reverse))

    # Dynamic canvas sizing from first ~10 frames + comfortable margin
    ox, oy, W, H = -2.6, -2.6, 240, 260
    grid = np.zeros((H, W), dtype=np.float32)

    x = y = dyaw = 0.0
    traj = []
    frame_pts = []  # per-frame world pts (x,y,z_rel) for frontend v6
    inls, meds = [], []
    used = 0
    skipped = {"tilt": 0, "few": 0, "icp": 0}
    gaps = []
    z_tilted_all = []

    for fi, fr in enumerate(frames):
        pw = fr["pw"]
        if fr["tilt_deg"] >= 25.0 and len(pw):
            z_tilted_all.append(pw[:, 2])
        if fr["tilt_deg"] > tilt_skip_deg:
            skipped["tilt"] += 1
            frame_pts.append([])
            traj.append((x, y, dyaw))
            continue

        zb = z_flat if fr["tilt_deg"] < 15.0 else z_tilt
        pw_use = pw[np.abs(pw[:, 2]) <= zb] if len(pw) else pw
        if len(pw_use) < 40:
            skipped["few"] += 1
            frame_pts.append([])
            traj.append((x, y, dyaw))
            continue

        esp_dt = float(esp[fi] - esp[fi - 1]) if fi > 0 else 0.0
        if esp_dt > 400.0:
            gaps.append({"fi": fi, "t_s": round(fr["t_s"], 2), "esp_dt_ms": round(esp_dt, 1)})

        ys_m, xs_m = np.where(grid > 1.2)
        if len(xs_m) >= 80:
            mpts = np.column_stack([ox + (xs_m + 0.5) * res, oy + (ys_m + 0.5) * res])
            nx, ny, nta, med, inl8, wpts = icp_2d(pw_use[:, :2], mpts, x, y, dyaw)
            if inl8 < 0.55 or esp_dt > 400.0:
                rad = 0.8 if esp_dt > 400.0 else 0.35
                cx, cy, ca = coarse_relocalize(pw_use[:, :2], mpts, x, y, dyaw, rad=rad)
                nx, ny, nta, med, inl8, wpts = icp_2d(pw_use[:, :2], mpts, cx, cy, ca, max_dt=0.60)
            if inl8 < 0.45 and used >= 8:
                skipped["icp"] += 1
                frame_pts.append([])
                traj.append((x, y, dyaw))
                continue
            x, y, dyaw = nx, ny, nta
            inls.append(inl8)
            meds.append(med)
        else:
            c, s = math.cos(dyaw), math.sin(dyaw)
            wpts = pw_use[:, :2] @ np.array([[c, -s], [s, c]]).T + np.array([x, y])

        w_sc = 1.0 if fr["tilt_deg"] <= 18.0 else 0.45
        ray_update_logodds(grid, ox, oy, res, x, y, wpts, w_hit=0.90 * w_sc, w_miss=0.20 * w_sc)
        used += 1
        frame_pts.append([[round(float(wpts[i,0]),3),round(float(wpts[i,1]),3),round(float(pw_use[i,2])+1.7,3)] for i in range(len(wpts))])
        traj.append((x, y, dyaw))

    extracted = extract_manhattan_walls(grid, ox, oy, res=res, occ_thr=1.8)
    ys_occ, xs_occ = np.where(grid > 1.8)
    occ_pts = np.column_stack([ox + (xs_occ + 0.5) * res, oy + (ys_occ + 0.5) * res])
    ys_free, xs_free = np.where(grid < -0.5)
    free_pts = np.column_stack([ox + (xs_free + 0.5) * res, oy + (ys_free + 0.5) * res])

    # Optional global CAD rotation so output walls are strictly 0° / 90°
    th_align = -math.radians(extracted["theta0_deg"]) if align_manhattan else 0.0
    def rot_list(items: List[dict]) -> List[dict]:
        out = []
        for it in items:
            s1 = rotate_xy(it["start"][0], it["start"][1], th_align)
            e1 = rotate_xy(it["end"][0], it["end"][1], th_align)
            cp = dict(it)
            cp["start"] = [round(s1[0], 3), round(s1[1], 3)]
            cp["end"] = [round(e1[0], 3), round(e1[1], 3)]
            if "angle_deg" in cp:
                ang = math.degrees(math.atan2(e1[1] - s1[1], e1[0] - s1[0])) % 180.0
                cp["angle_deg"] = round(ang, 1)
            out.append(cp)
        return out

    walls_out = rot_list(extracted["walls"])
    furn_out = rot_list(extracted["furniture_hint"])
    doors_out = rot_list(extracted["doorways"])
    traj_out = [list(rotate_xy(p[0], p[1], th_align)) for p in traj]
    occ_rot = np.array([rotate_xy(float(p[0]), float(p[1]), th_align) for p in occ_pts]) if len(occ_pts) else occ_pts
    free_rot = np.array([rotate_xy(float(p[0]), float(p[1]), th_align) for p in free_pts]) if len(free_pts) else free_pts

    tilts = [fr["tilt_deg"] for fr in frames]
    metrics = {
        "frames_total": len(frames),
        "frames_used": used,
        "frames_skipped": skipped,
        "tilt_max_deg": round(max(tilts), 1),
        "tilt_gt_15": sum(t > 15.0 for t in tilts),
        "tilt_gt_25": sum(t > 25.0 for t in tilts),
        "tilt_gt_40": sum(t > 40.0 for t in tilts),
        "icp_resid_med_cm": round(float(np.median(meds) * 100.0), 2) if meds else None,
        "icp_resid_p90_cm": round(float(np.percentile(meds, 90) * 100.0), 2) if meds else None,
        "icp_inlier_8cm_mean": round(float(np.mean(inls)), 3) if inls else None,
        "occ_cells_gt_1_8": int(len(occ_pts)),
        "walls_count": len(walls_out),
        "wall_total_len_m": round(sum(w["length_m"] for w in walls_out), 2),
        "wall_rms_avg_cm": round(float(np.mean([w["rms_cm"] for w in walls_out])), 2) if walls_out else None,
        "furniture_hint_count": len(furn_out),
        "doorway_count": len(doors_out),
        "theta0_raw_deg": extracted["theta0_deg"],
        "aligned_to_0_90": align_manhattan,
        "raw_end_xy_m": [round(x, 3), round(y, 3)],
        "raw_closure_m": round(math.hypot(x, y), 3),
        "raw_end_dyaw_deg": round(math.degrees(dyaw), 2),
        "gaps_gt_400ms": gaps,
        "clock_sync": sync_info,
        "bias_selected": bias_info,
        "chirality": chirality,
        "deskew": deskew_info,
    }

    result = {
        "version": "V6",
        "source_file": os.path.basename(input_path),
        "metrics": metrics,
        "walls": walls_out,
        "furniture_hint": furn_out,
        "doorways": doors_out,
        "traj": [[round(p[0], 3), round(p[1], 3)] for p in traj_out],
        "occ_points": np.round(occ_rot, 3).tolist() if len(occ_rot) else [],
        "frame_pts": [[[round(rotate_xy(pt[0],pt[1],th_align)[0],3),round(rotate_xy(pt[0],pt[1],th_align)[1],3),pt[2]] for pt in fp] for fp in frame_pts],
        "pose6": [[round(traj_out[i][0],3),round(traj_out[i][1],3),round(math.degrees(traj[i][2]),1)] for i in range(len(traj))],
    }
    json_path = os.path.join(out_dir, "result_v6.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)

    # Render outputs
    p_aligned = render_panel(
        f"V6 CAD-Aligned ({len(walls_out)} walls, {len(doors_out)} doors, {len(furn_out)} furn)",
        occ_rot, walls_out, furniture=furn_out, doorways=doors_out,
        traj=[(p[0], p[1]) for p in traj_out], free_xy=free_rot,
    )
    cv2.imwrite(os.path.join(out_dir, "v6_floorplan_aligned.png"), p_aligned)

    if d.get("walls"):
        bounds = (
            min(float(occ_pts[:, 0].min()), -1.2) - 0.25,
            max(float(occ_pts[:, 0].max()), 2.2) + 0.25,
            min(float(occ_pts[:, 1].min()), -1.2) - 0.25,
            max(float(occ_pts[:, 1].max()), 3.6) + 0.25,
        )
        old_walls = [{"start": w["start"], "end": w["end"]} for w in d["walls"]]
        p_old = render_panel(
            f"OLD V5-R3: {len(old_walls)} walls (phantom cross)",
            occ_pts, old_walls, wall_col=(255, 0, 255), bounds=bounds,
        )
        p_new = render_panel(
            f"NEW V6: {used}/{len(frames)}f, {len(extracted['walls'])}w, {len(extracted['doorways'])}d",
            occ_pts, extracted["walls"], furniture=extracted["furniture_hint"],
            doorways=extracted["doorways"], traj=[(p[0], p[1]) for p in traj],
            free_xy=free_pts, wall_col=(250, 250, 250), bounds=bounds,
        )
        cv2.imwrite(os.path.join(out_dir, "v6_before_after.png"), np.hstack([p_old, p_new]))

    z_arr = np.concatenate(z_tilted_all) if z_tilted_all else np.array([])
    cv2.imwrite(os.path.join(out_dir, "v6_z_hist.png"), render_z_histogram(z_arr, z_band=z_tilt))

    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="A1+IMU V6 offline fusion & Manhattan walls")
    ap.add_argument("--input", required=True, help="Path to imu-*.json.gz or .json")
    ap.add_argument("--out", default="./out_v6", help="Output directory")
    ap.add_argument("--res", type=float, default=0.03)
    ap.add_argument("--offset-ms", type=float, default=None, help="Override deskew offset ms (auto if omitted)")
    ap.add_argument("--reverse", type=str, default=None, choices=["true", "false"], help="Override scan reverse flag")
    ap.add_argument("--alpha", type=float, default=0.015, help="Mahony gravity gain")
    ap.add_argument("--z-flat", type=float, default=0.35)
    ap.add_argument("--z-tilt", type=float, default=0.22)
    ap.add_argument("--tilt-skip-deg", type=float, default=50.0)
    ap.add_argument("--no-align", action="store_true", help="Do not rotate output to 0/90 deg")
    args = ap.parse_args()

    rev = None if args.reverse is None else (args.reverse == "true")
    metrics = run_v6(
        input_path=args.input,
        out_dir=args.out,
        res=args.res,
        offset_ms=args.offset_ms,
        reverse=rev,
        alpha=args.alpha,
        z_flat=args.z_flat,
        z_tilt=args.z_tilt,
        tilt_skip_deg=args.tilt_skip_deg,
        align_manhattan=not args.no_align,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
