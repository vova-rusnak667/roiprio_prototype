"""Експериментальне порівняння повного аналізу кадру та аналізу відібраних ділянок."""
import time
import numpy as np
import pandas as pd
import cv2

from . import config as C
from .analyzer import InjuryAnalyzer
from .pipeline import Prioritizer, SCORERS
from .ranking import InformativenessModel
from .features import FEATURE_NAMES
from .metrics import (components, roi_union, coverage, pixel_counts, lesion_stats,
                      first_hit_rank, ndcg)
from .train import load, names, ART

RES = C.RES_DIR
BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.00]
GROUPS = {"голова": [0, 1], "тулуб": [2, 3], "руки": [4, 5, 6, 7], "ноги": [8, 9, 10, 11]}
ATR_GROUPS = {"голова": [1, 2, 3, 11], "тулуб": [4, 8], "руки": [14, 15], "ноги": [6, 9, 10, 12, 13]}
ABLATIONS = {
    "без хроматичних ознак": ["c_p95", "c_nb", "a_nb", "a_mean", "a_p95", "a_rel", "r_p95", "d_p95"],
    "без контекстних ознак": ["c_nb", "a_nb", "a_rel"],
    "без текстурних ознак": ["v_p95", "t_mean"],
    "без виразності": ["s_mean"],
    "без ознак шкіри": ["skin_frac", "pers_frac"],
}


def wound_weight(g, par):
    """Умовна клінічна вага ураження за класом ATR і положенням у межах кінцівки."""
    ys, xs = np.nonzero(g)
    cls = np.bincount(par[ys, xs], minlength=20)[[11, 12, 13, 14, 15]].argmax()
    if cls == 0:
        return 1.0
    atr = [11, 12, 13, 14, 15][cls]
    ly = np.nonzero(par == atr)[0]
    proximal = ys.mean() < (ly.min() + ly.max()) / 2 if len(ly) else True
    if atr in (12, 13):
        return 0.85 if proximal else 0.60
    return 0.75 if proximal else 0.60


def ablation_models():
    d = np.load(ART / "cells_train.npz")
    out = {}
    for name, drop in ABLATIONS.items():
        keep = [i for i, f in enumerate(FEATURE_NAMES) if f not in drop]
        X = d["X"].copy()
        X[:, [FEATURE_NAMES.index(f) for f in drop]] = 0.0
        m = InformativenessModel().fit(X, d["y"])
        out[name] = (m, [FEATURE_NAMES.index(f) for f in drop], keep)
    return out


def run(split="test", limit=None):
    RES.mkdir(parents=True, exist_ok=True)
    pr = Prioritizer(ART / "informativeness.json")
    an = InjuryAnalyzer.load(ART / "analyzer.pkl")
    abl = ablation_models()
    rows_img, rows_cov, rows_part, rows_cells = [], [], [], []
    lst = names(split)[:limit] if limit else names(split)
    # прогрів моделей
    img, _, _ = load(split, lst[0])
    pr.run(img)
    an.probability(img[:200, :200])
    for n in lst:
        img, gt, par = load(split, n)
        H, W = gt.shape
        gtc = components(gt)
        weights = [wound_weight(g, par) for g in gtc]
        person_gt = par > 0
        d = pr.describe(img)
        # 1. перевірка анатомічного поділу за розміткою ATR
        reg_full = cv2.resize(d["regions"].astype(np.int16), (W, H), interpolation=cv2.INTER_NEAREST)
        for gname, ids in GROUPS.items():
            pm = np.isin(reg_full, ids)
            am = np.isin(par, ATR_GROUPS[gname])
            ev = np.isin(par, sum(ATR_GROUPS.values(), []))
            inter, union = (pm & am & ev).sum(), ((pm | am) & ev).sum()
            rows_part.append({"img": n, "group": gname, "iou": inter / union if union else np.nan,
                              "pose": d["kps"] is not None})
        # 2. мітки комірок для оцінювання моделей інформативності
        g_work = cv2.resize(gt.astype(np.float32), (d["work"].shape[1], d["work"].shape[0]),
                            interpolation=cv2.INTER_AREA)
        cell_y = np.array([g_work[y0:y1, x0:x1].mean() >= 0.04 for x0, y0, x1, y1 in d["cf"]["boxes"]])
        rows_cells.append((d["cf"]["X"], cell_y))
        gw = g_work >= 0.5
        seg_counts = np.bincount(d["cat"][gw], minlength=6) if gw.any() else np.zeros(6, int)
        skin_cov = int((d["skin"] & gw).sum())
        # 3. криві покриття для різних способів оцінювання
        for sc in SCORERS:
            for b in BUDGETS:
                s = pr.select(d, sc, budget=b)
                u = roi_union(s["rois"], (H, W))
                rows_cov.append({"img": n, "scorer": sc, "budget": b, "frame_frac": u.mean(),
                                 "cov": coverage(gtc, u), "n_wounds": len(gtc),
                                 "hit": first_hit_rank(s["rois"], gtc) if gtc else None,
                                 "n_rois": len(s["rois"])})
        for name, (m, drop, _) in abl.items():
            X0 = d["cf"]["X"].copy()
            X0[:, drop] = 0.0
            model_bak = pr.model
            pr.model = m
            dd = dict(d)
            dd["cf"] = dict(d["cf"], X=X0)
            s = pr.select(dd, "proposed", budget=0.20)
            pr.model = model_bak
            u = roi_union(s["rois"], (H, W))
            rows_cov.append({"img": n, "scorer": name, "budget": 0.20, "frame_frac": u.mean(),
                             "cov": coverage(gtc, u), "n_wounds": len(gtc),
                             "hit": first_hit_rank(s["rois"], gtc) if gtc else None,
                             "n_rois": len(s["rois"])})
        # 4. адаптивний режим: ранжування з апріорною вагою та без неї
        s_ad = pr.select(d, "proposed")
        t_sel = sum(d["t"].values())
        s_np = pr.select(d, "proposed", use_prior=False)
        # 5. детальний аналіз: повний кадр і відібрані ділянки
        t0 = time.perf_counter()
        prob_full, _ = an.probability(img)
        pred_full = an.segment(prob_full)
        t_full = time.perf_counter() - t0
        t0 = time.perf_counter()
        prob_roi, frac = an.probability(img, s_ad["rois"])
        pred_roi = an.segment(prob_roi)
        t_roi = time.perf_counter() - t0
        u_ad = roi_union(s_ad["rois"], (H, W))
        row = {"img": n, "n_wounds": len(gtc), "pose": d["kps"] is not None,
               "t_perception": d["t"]["perception"], "t_partition": d["t"]["partition"],
               "t_features": d["t"]["features"], "t_ranking": d["t"]["ranking"],
               "t_select": t_sel, "t_full": t_full, "t_roi_an": t_roi,
               "roi_frame_frac": u_ad.mean(), "processed_frac": frac,
               "person_frame_frac": (d["person"].mean()), "n_rois": len(s_ad["rois"]),
               "cov_adaptive": coverage(gtc, u_ad), "cell": d["cf"]["s"],
               "wpx": int(gw.sum()), "wpx_skin_filled": skin_cov,
               **{f"wpx_cls{c}": int(seg_counts[c]) for c in range(6)}}
        for tag, pred in (("full", pred_full), ("roi", pred_roi),
                          ("mask", pred_full & u_ad)):
            tp, fp, fn = pixel_counts(pred, gt)
            det, fpp, fpb = lesion_stats(pred, gtc, person_gt)
            row.update({f"{tag}_tp": tp, f"{tag}_fp": fp, f"{tag}_fn": fn,
                        f"{tag}_det": det, f"{tag}_fp_person": fpp, f"{tag}_fp_bg": fpb})
        if gtc:
            row["hit_prior"] = first_hit_rank(s_ad["rois"], gtc)
            row["hit_noprior"] = first_hit_rank(s_np["rois"], gtc)
            row["ndcg_prior"] = ndcg(s_ad["rois"], gtc, weights)
            row["ndcg_noprior"] = ndcg(s_np["rois"], gtc, weights)
        rows_img.append(row)
        print(n, f"sel {t_sel*1e3:.0f} full {t_full*1e3:.0f} roi {t_roi*1e3:.0f} frac {frac:.2f}",
              flush=True)
    pd.DataFrame(rows_img).to_csv(RES / f"{split}_images.csv", index=False)
    pd.DataFrame(rows_cov).to_csv(RES / f"{split}_coverage.csv", index=False)
    pd.DataFrame(rows_part).to_csv(RES / f"{split}_partition.csv", index=False)
    Xc = np.concatenate([x for x, _ in rows_cells])
    yc = np.concatenate([y for _, y in rows_cells])
    np.savez(RES / f"{split}_cells.npz", X=Xc, y=yc)


def resolution_study(split="test", count=10, factors=(1.0, 1.5, 2.0)):
    """Залежність часу аналізу від роздільної здатності кадру."""
    pr = Prioritizer(ART / "informativeness.json")
    an = InjuryAnalyzer.load(ART / "analyzer.pkl")
    rows = []
    for n in names(split)[:count]:
        img0, _, _ = load(split, n)
        for f in factors:
            img = cv2.resize(img0, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC) if f != 1 else img0
            t0 = time.perf_counter()
            d = pr.run(img)
            t_sel = time.perf_counter() - t0
            t0 = time.perf_counter()
            an.segment(an.probability(img, d["rois"])[0])
            t_roi = time.perf_counter() - t0
            t0 = time.perf_counter()
            an.segment(an.probability(img)[0])
            t_full = time.perf_counter() - t0
            rows.append({"img": n, "factor": f, "mpix": img.shape[0] * img.shape[1] / 1e6,
                         "t_sel": t_sel, "t_roi": t_roi, "t_full": t_full})
            print(n, f, round(t_sel, 3), round(t_roi, 3), round(t_full, 3), flush=True)
    pd.DataFrame(rows).to_csv(RES / "resolution.csv", index=False)


def tau_study(split="val", taus=(0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9)):
    """Калібрування порогу адаптивного відбору tau на валідаційній вибірці."""
    pr = Prioritizer(ART / "informativeness.json")
    cache = []
    for n in names(split):
        img, gt, _ = load(split, n)
        d = pr.describe(img)
        d.pop("maps", None)
        cache.append((d, components(gt), gt.shape))
    rows = []
    for tau in taus:
        pr.p.tau = tau
        covs, fr, nr = [], [], []
        for d, gtc, sh in cache:
            s = pr.select(d, "proposed")
            u = roi_union(s["rois"], sh)
            fr.append(u.mean())
            nr.append(len(s["rois"]))
            c = coverage(gtc, u)
            if c is not None:
                covs.append(c)
        rows.append({"tau": tau, "cov": round(float(np.mean(covs)), 3),
                     "frame": round(float(np.mean(fr)), 3), "rois": round(float(np.mean(nr)), 1)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / f"{split}_tau.csv", index=False)


def extra_stats(split="test"):
    """Розміри комірок і постаті, розподіл пікселів уражень за класами сегментатора."""
    pr = Prioritizer(ART / "informativeness.json")
    rows = []
    for n in names(split):
        img, gt, _ = load(split, n)
        d = pr.describe(img)
        g = cv2.resize(gt.astype(np.float32), (d["work"].shape[1], d["work"].shape[0]),
                       interpolation=cv2.INTER_AREA) >= 0.5
        cnt = np.bincount(d["cat"][g], minlength=6) if g.any() else np.zeros(6, int)
        rows.append({"img": n, "cell": d["cf"]["s"], "n_cells": len(d["cf"]["X"]),
                     "person_px": int(d["person"].sum()), "wpx": int(g.sum()),
                     "wpx_skin_filled": int((d["skin"] & g).sum()),
                     **{f"wpx_cls{c}": int(cnt[c]) for c in range(6)}})
    pd.DataFrame(rows).to_csv(RES / f"{split}_extra.csv", index=False)


if __name__ == "__main__":
    import sys
    RES.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "res":
        resolution_study()
    elif cmd == "tau":
        tau_study()
    elif cmd == "extra":
        extra_stats(sys.argv[2] if len(sys.argv) > 2 else "test")
    else:
        run(cmd, int(sys.argv[2]) if len(sys.argv) > 2 else None)
