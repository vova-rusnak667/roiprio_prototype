"""Ознаки інформативності комірок постаті."""
import numpy as np
import cv2

from . import config as C

FEATURE_NAMES = [
    "c_p95",     # 95-й процентиль локального хроматичного контрасту
    "c_nb",      # c_p95 відносно медіани сусідніх комірок 5x5
    "a_nb",      # a_p95 відносно медіани сусідніх комірок 5x5
    "v_p95",     # 95-й процентиль локального стандартного відхилення a* (зернистість)
    "a_mean",    # середня хроматична аномалія відносно моделі шкіри
    "a_p95",     # 95-й процентиль хроматичної аномалії
    "a_rel",     # відхилення аномалії від медіани анатомічної ділянки
    "r_p95",     # індекс почервоніння (a*) відносно шкіри
    "d_p95",     # індекс потемніння (L*) відносно шкіри
    "s_mean",    # спектрально-залишкова візуальна виразність
    "t_mean",    # енергія градієнта (текстурна неоднорідність)
    "skin_frac", # частка відкритої шкіри в комірці
    "pers_frac", # частка постаті в комірці
]

_SAL = cv2.saliency.StaticSaliencySpectralResidual_create()


def skin_model(lab, skin_raw, person):
    """Робастна модель кольору шкіри конкретної особи в просторі CIELAB."""
    src = skin_raw if skin_raw.sum() > 300 else person
    x = lab[src].astype(np.float64)
    x[:, 0] *= 0.5                                   # послаблення впливу освітленості
    mu = np.median(x, axis=0)
    cov = np.cov(x.T) + np.eye(3) * 1e-3
    d = np.sqrt(np.einsum("ij,jk,ik->i", x - mu, np.linalg.inv(cov), x - mu))
    inl = x[d < np.percentile(d, 85)]                # відсікання викидів
    mu = np.median(inl, axis=0)
    cov = np.cov(inl.T) + np.eye(3) * 1.0
    sd = np.sqrt(np.diag(np.cov(lab[src].astype(np.float64).T))) + 1.0
    return mu, np.linalg.inv(cov), np.median(lab[src], axis=0), sd


def local_contrast(lab, skin, sigma):
    """Локальний хроматичний контраст відносно шкіри в околі (нормована згортка)."""
    k = skin.astype(np.float32)
    den = cv2.GaussianBlur(k, (0, 0), sigma) + 1e-3
    bg = np.stack([cv2.GaussianBlur(lab[..., i] * k, (0, 0), sigma) / den for i in range(3)], -1)
    d = lab - bg
    return np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def pixel_maps(rgb, person, skin_raw, skin=None, cell=24):
    """Піксельні карти: аномалія A, почервоніння R, потемніння D, локальний контраст C,
    виразність S, текстура T."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    mu, icov, med, sd = skin_model(lab, skin_raw, person)
    x = lab.reshape(-1, 3).astype(np.float64)
    x[:, 0] *= 0.5
    diff = x - mu
    A = np.sqrt(np.einsum("ij,jk,ik->i", diff, icov, diff)).reshape(lab.shape[:2])
    A = np.clip(A, 0, 12).astype(np.float32)
    R = np.clip((lab[..., 1] - med[1]) / sd[1], 0, 6).astype(np.float32)
    D = np.clip((med[0] - lab[..., 0]) / sd[0], 0, 6).astype(np.float32)
    # виразність обчислюється в межах габаритів постаті
    ys, xs = np.nonzero(person)
    S = np.zeros(person.shape, np.float32)
    if len(xs):
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        bgr = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
        ok, sal = _SAL.computeSaliency(bgr)
        if ok:
            sal = cv2.GaussianBlur(sal.astype(np.float32), (0, 0), 3)
            S[y0:y1, x0:x1] = sal / (sal.max() + 1e-6)
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    T = np.sqrt(gx * gx + gy * gy)
    T = T / (np.median(T[person]) + 1.0) if person.any() else T
    Cm = local_contrast(lab, skin if skin is not None else skin_raw, 1.5 * cell)
    Cm = np.clip(Cm, 0, 60).astype(np.float32)
    a = lab[..., 1]
    mu_a = cv2.blur(a, (7, 7))
    V = np.sqrt(np.maximum(cv2.blur(a * a, (7, 7)) - mu_a * mu_a, 0)).astype(np.float32)
    return {"A": A, "R": R, "D": D, "S": S, "T": np.clip(T, 0, 20).astype(np.float32), "C": Cm,
            "V": np.clip(V, 0, 30)}


def cell_size(person, p: C.MethodParams):
    ys = np.nonzero(person.any(axis=1))[0]
    hgt = (ys.max() - ys.min() + 1) if len(ys) else person.shape[0]
    return int(max(p.cell_min, round(hgt * p.cell_rel)))


def _blocks(m, s, ny, nx):
    return m[: ny * s, : nx * s].reshape(ny, s, nx, s).swapaxes(1, 2).reshape(ny, nx, s * s)


def _neigh_median(v, iy, ix, ny, nx, use=None, r=2):
    """Медіана значень у вікні (2r+1)x(2r+1) серед комірок зі шкірою (use=True)."""
    g = np.full((ny + 2 * r, nx + 2 * r), np.nan, np.float32)
    use = np.ones(len(v), bool) if use is None else use
    g[iy[use] + r, ix[use] + r] = v[use]
    stack = np.stack([g[dy:dy + ny, dx:dx + nx] for dy in range(2 * r + 1) for dx in range(2 * r + 1)])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(stack, axis=0)[iy, ix]
    return np.nan_to_num(med, nan=0.0)


def cell_features(maps, person, skin, regions, p: C.MethodParams):
    """Агрегує піксельні карти в комірки сітки та повертає таблицю ознак.

    Повертає словник: features (N, 9), boxes (N, 4) у координатах робочої
    копії, region (N,), cell size s, grid shape та індекси комірок.
    """
    s = cell_size(person, p)
    h, w = person.shape
    ny, nx = int(np.ceil(h / s)), int(np.ceil(w / s))
    pad = ((0, ny * s - h), (0, nx * s - w))

    def P(m):
        return np.pad(m, pad)

    pm = _blocks(P(person.astype(np.float32)), s, ny, nx)
    km = _blocks(P(skin.astype(np.float32)), s, ny, nx)
    pers_frac = pm.mean(-1)
    valid = pers_frac >= p.min_person_frac
    iy, ix = np.nonzero(valid)
    feats = {}
    # хроматичні та текстурні ознаки агрегуються лише по пікселях відкритої шкіри,
    # оскільки одяг і волосся завжди відрізняються від моделі шкіри
    cnt = km.sum(-1) + 1e-6
    for key in ("A", "R", "D", "C", "V"):
        b = _blocks(P(maps[key]), s, ny, nx) * km
        sub = b[iy, ix]
        if key == "A":
            feats["a_mean"] = (b.sum(-1) / cnt)[iy, ix]
            feats["a_p95"] = np.percentile(sub, 95, axis=-1)
        elif key == "R":
            feats["r_p95"] = np.percentile(sub, 95, axis=-1)
        elif key == "D":
            feats["d_p95"] = np.percentile(sub, 95, axis=-1)
        elif key == "C":
            feats["c_p95"] = np.percentile(sub, 95, axis=-1)
        else:
            feats["v_p95"] = np.percentile(sub, 95, axis=-1)
    sk = km.mean(-1)[iy, ix] >= 0.15
    feats["c_nb"] = feats["c_p95"] - _neigh_median(feats["c_p95"], iy, ix, ny, nx, sk)
    feats["a_nb"] = feats["a_p95"] - _neigh_median(feats["a_p95"], iy, ix, ny, nx, sk)
    feats["s_mean"] = _blocks(P(maps["S"]), s, ny, nx).mean(-1)[iy, ix]
    feats["t_mean"] = ((_blocks(P(maps["T"]), s, ny, nx) * km).sum(-1) / cnt)[iy, ix]
    feats["skin_frac"] = km.mean(-1)[iy, ix]
    feats["pers_frac"] = pers_frac[iy, ix]
    # анатомічна ділянка комірки – мода міток пікселів постаті
    rb = _blocks(np.pad(regions, pad, constant_values=-1), s, ny, nx)[iy, ix]
    reg = np.array([np.bincount(r[r >= 0], minlength=12).argmax() if (r >= 0).any() else 3
                    for r in rb], np.int16)
    # відносна аномалія в межах ділянки
    a_rel = feats["a_mean"].copy()
    for r in np.unique(reg):
        m = reg == r
        a_rel[m] -= np.median(feats["a_mean"][m])
    feats["a_rel"] = a_rel
    X = np.stack([feats[n] for n in FEATURE_NAMES], 1).astype(np.float32)
    boxes = np.stack([ix * s, iy * s, np.minimum(ix * s + s, w), np.minimum(iy * s + s, h)], 1)
    return {"X": X, "boxes": boxes, "region": reg, "s": s, "grid": (ny, nx), "iy": iy, "ix": ix}
