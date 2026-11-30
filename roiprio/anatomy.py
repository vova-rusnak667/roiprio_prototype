"""Анатомічний поділ постаті на ділянки за ключовими точками скелета."""
import numpy as np

from . import config as C

# Індекси ключових точок моделі MediaPipe Pose (33 точки)
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
L_FOOT, R_FOOT, L_HAND, R_HAND = 31, 32, 19, 20


def skeleton_segments(k):
    """Формує відрізки скелета (p0, p1, відносний радіус) для 12 ділянок."""
    sh_mid = (k[L_SH, :2] + k[R_SH, :2]) / 2
    hip_mid = (k[L_HIP, :2] + k[R_HIP, :2]) / 2
    head = (k[NOSE, :2] + k[L_EAR, :2] + k[R_EAR, :2]) / 3
    neck_top = sh_mid + 0.55 * (head - sh_mid)
    torso_mid = (sh_mid + hip_mid) / 2

    def ext(a, b, t):  # продовження відрізка a->b на частку t
        return b + t * (b - a)

    segs = [
        (head, head + 0.15 * (head - sh_mid), 0.42),       # голова
        (sh_mid, neck_top, 0.20),                          # шия
        (sh_mid, torso_mid, 0.48),                         # грудна клітка
        (torso_mid, hip_mid, 0.48),                        # живіт і таз
        (k[L_SH, :2], k[L_EL, :2], 0.16),                  # ліве плече
        (k[L_EL, :2], ext(k[L_EL, :2], k[L_WR, :2], 0.35), 0.14),
        (k[R_SH, :2], k[R_EL, :2], 0.16),                  # праве плече
        (k[R_EL, :2], ext(k[R_EL, :2], k[R_WR, :2], 0.35), 0.14),
        (k[L_HIP, :2], k[L_KN, :2], 0.22),                 # ліве стегно
        (k[L_KN, :2], ext(k[L_KN, :2], k[L_AN, :2], 0.25), 0.17),
        (k[R_HIP, :2], k[R_KN, :2], 0.22),                 # праве стегно
        (k[R_KN, :2], ext(k[R_KN, :2], k[R_AN, :2], 0.25), 0.17),
    ]
    return segs


def point_segment_distance(px, py, a, b):
    """Відстань від масиву точок до відрізка ab (векторизовано)."""
    ab = b - a
    denom = float(ab @ ab) + 1e-9
    t = ((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / denom
    t = np.clip(t, 0.0, 1.0)
    dx = px - (a[0] + t * ab[0])
    dy = py - (a[1] + t * ab[1])
    return np.sqrt(dx * dx + dy * dy)


def partition(person, kps):
    """Повертає карту ділянок (H, W): -1 поза постаттю, 0..11 – ділянки.

    Кожен піксель постаті належить ділянці з мінімальною нормованою
    відстанню d_k = dist(p, s_k) / r_k, де r_k – очікуваний півпоперечник
    ділянки, пропорційний ширині плечей. За відсутності скелета
    застосовується пропорційний поділ за висотою постаті.
    """
    h, w = person.shape
    out = np.full((h, w), -1, np.int8)
    ys, xs = np.nonzero(person)
    if len(xs) == 0:
        return out
    if kps is None or not _pose_valid(kps):
        out[ys, xs] = _fallback(person, ys, xs)
        return out
    sw = np.linalg.norm(kps[L_SH, :2] - kps[R_SH, :2])
    sw = max(sw, 0.18 * (ys.max() - ys.min() + 1))
    px, py = xs.astype(np.float32), ys.astype(np.float32)
    best = np.full(len(xs), np.inf, np.float32)
    lab = np.zeros(len(xs), np.int8)
    for i, (a, b, r) in enumerate(skeleton_segments(kps)):
        d = point_segment_distance(px, py, a, b) / (r * sw)
        m = d < best
        best[m] = d[m]
        lab[m] = i
    out[ys, xs] = lab
    return out


def _pose_valid(k):
    core = [L_SH, R_SH, L_HIP, R_HIP]
    return bool(np.all(k[core, 2] > 0.2))


def _fallback(person, ys, xs):
    """Резервний поділ за антропометричними пропорціями висоти тіла."""
    top, bot = ys.min(), ys.max()
    hgt = bot - top + 1
    rel = (ys - top) / hgt
    cx = np.median(xs)
    left = xs > cx  # ліва сторона людини праворуч на зображенні
    lab = np.full(len(xs), 3, np.int8)
    lab[rel < 0.13] = 0
    lab[(rel >= 0.13) & (rel < 0.18)] = 1
    lab[(rel >= 0.18) & (rel < 0.36)] = 2
    lab[(rel >= 0.36) & (rel < 0.52)] = 3
    lab[(rel >= 0.52) & (rel < 0.76)] = np.where(left[(rel >= 0.52) & (rel < 0.76)], 8, 10)
    lab[rel >= 0.76] = np.where(left[rel >= 0.76], 9, 11)
    return lab


def region_weights():
    return np.array(C.ANATOMICAL_WEIGHT, np.float32)
