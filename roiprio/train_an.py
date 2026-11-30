"""Навчання гібридного модуля детального аналізу уражень.

Етапи: обчислення патч-ознак DINOv2-S, проєкція на 32 головні компоненти,
вибірка пікселів (ураження, оточення ураження, постать, тло, червонувате тло),
навчання бустингу, один раунд добору складних негативних прикладів,
вибір порогу за максимумом коефіцієнта Дайса на валідаційній вибірці.
"""
import time
import numpy as np
import cv2

from . import config as C
from .analyzer import InjuryAnalyzer, DinoEncoder
from .train import load, names, ART

CACHE = C.DATA_DIR / "deepcache"
N_PCA = 32


def cache_split(split, enc, pca=None, fit_n=50):
    """Кешує спроєктовані сітки глибоких ознак; за потреби навчає PCA."""
    (CACHE / split).mkdir(parents=True, exist_ok=True)
    lst = names(split)
    raw = []
    if pca is None:
        for n in lst[:fit_n]:
            img, _, _ = load(split, n)
            tok = enc(img)
            raw.append((n, tok))
        sample = np.concatenate([t.reshape(-1, 384)[::3] for _, t in raw])
        mean = sample.mean(0)
        u, s, vt = np.linalg.svd(sample - mean, full_matrices=False)
        pca = {"mean": mean.astype(np.float32), "comp": vt[:N_PCA].astype(np.float32),
               "explained": float((s[:N_PCA] ** 2).sum() / (s ** 2).sum())}
        print("PCA explained", round(pca["explained"], 3), flush=True)
    done = {n for n, _ in raw}
    for n, tok in raw:
        z = (tok.reshape(-1, 384) - pca["mean"]) @ pca["comp"].T
        np.save(CACHE / split / f"{n}.npy", z.reshape(tok.shape[0], tok.shape[1], -1).astype(np.float16))
    for i, n in enumerate(lst):
        if n in done or (CACHE / split / f"{n}.npy").exists():
            continue
        img, _, _ = load(split, n)
        tok = enc(img)
        z = (tok.reshape(-1, 384) - pca["mean"]) @ pca["comp"].T
        np.save(CACHE / split / f"{n}.npy", z.reshape(tok.shape[0], tok.shape[1], -1).astype(np.float16))
        if i % 50 == 0:
            print(split, i, flush=True)
    return pca


def sample(split, an, rng, model=None, per_hard=400):
    X, y = [], []
    for n in names(split):
        img, gt, par = load(split, n)
        grid = np.load(CACHE / split / f"{n}.npy").astype(np.float32)
        F = an.features(img, grid)
        lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
        ring = cv2.dilate(gt.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool) & ~gt
        groups = [(gt, 700, 1), (ring, 300, 0), ((par > 0) & ~gt, 500, 0), (par == 0, 300, 0),
                  ((par == 0) & (lab[..., 1] > 15), 300, 0), (~gt, 600, 0)]
        if model is not None:     # складні негативні приклади попередньої моделі
            st = 4
            p = model.predict_proba(F[::st, ::st].reshape(-1, F.shape[-1]))[:, 1]
            p = cv2.resize(p.reshape(F[::st, ::st].shape[:2]).astype(np.float32),
                           (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            groups.append(((p > 0.3) & ~gt, per_hard, 0))
        for m, k, lbl in groups:
            idx = np.argwhere(m)
            if len(idx):
                idx = idx[rng.choice(len(idx), min(len(idx), k), replace=False)]
                X.append(F[idx[:, 0], idx[:, 1]])
                y.append(np.full(len(idx), lbl, np.uint8))
    return np.concatenate(X), np.concatenate(y)


def tune_threshold(an, split="val"):
    """Поріг з максимальним коефіцієнтом Дайса в режимі повного кадру."""
    stats = {t: [0, 0, 0] for t in np.arange(0.3, 0.96, 0.05).round(2)}
    for n in names(split):
        img, gt, _ = load(split, n)
        grid = np.load(CACHE / split / f"{n}.npy").astype(np.float32)
        F = an.features(img, grid)
        st = an.p.stride
        sub = F[st // 2::st, st // 2::st]
        p = an.model.predict_proba(sub.reshape(-1, F.shape[-1]))[:, 1].reshape(sub.shape[:2])
        p = cv2.resize(p.astype(np.float32), (gt.shape[1], gt.shape[0]))
        for t in stats:
            an.p.threshold = t
            pr = an.segment(p)
            stats[t][0] += (pr & gt).sum()
            stats[t][1] += (pr & ~gt).sum()
            stats[t][2] += (~pr & gt).sum()
    best = max(stats, key=lambda t: 2 * stats[t][0] / (2 * stats[t][0] + stats[t][1] + stats[t][2]))
    for t, (tp, fp, fn) in stats.items():
        print(f"t={t:.2f} P={tp / max(tp + fp, 1):.3f} R={tp / max(tp + fn, 1):.3f} "
              f"Dice={2 * tp / max(2 * tp + fp + fn, 1):.3f}")
    return float(best), stats


def main():
    t0 = time.time()
    enc = DinoEncoder()
    pca = cache_split("train", enc)
    cache_split("val", enc, pca)
    print("cache", f"{time.time() - t0:.0f}s", flush=True)
    an = InjuryAnalyzer(model=None, pca=pca, encoder=enc)
    rng = np.random.default_rng(3)
    X, y = sample("train", an, rng)
    an.fit(X, y)
    print("round1", X.shape, round(y.mean(), 3), f"{time.time() - t0:.0f}s", flush=True)
    X2, y2 = sample("train", an, rng, model=an.model)
    an.fit(np.concatenate([X, X2]), np.concatenate([y, y2]))
    print("round2", X2.shape, f"{time.time() - t0:.0f}s", flush=True)
    best, _ = tune_threshold(an)
    an.p.threshold = best
    an.save(ART / "analyzer.pkl")
    print("threshold", best, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
