"""Навчання моделі інформативності комірок (модуль аналізу навчається в train_an.py)."""
import json
import time
import numpy as np
import cv2

from . import config as C
from .pipeline import Prioritizer
from .ranking import InformativenessModel
from .features import FEATURE_NAMES

DATA = C.DATA_DIR / "synth"
ART = C.ART_DIR


def load(split, name):
    img = cv2.imread(str(DATA / split / "images" / f"{name}.jpg"))[:, :, ::-1].copy()
    gt = cv2.imread(str(DATA / split / "gt" / f"{name}.png"), 0) > 127
    par = cv2.imread(str(DATA / split / "parse" / f"{name}.png"), 0)
    return img, gt, par


def names(split):
    with open(DATA / split / "meta.json", encoding="utf8") as f:
        return [m["name"] for m in json.load(f)["items"]]


def collect_cells(split, pr, frac=0.04):
    X, y = [], []
    for n in names(split):
        img, gt, _ = load(split, n)
        d = pr.describe(img)
        g = cv2.resize(gt.astype(np.float32), (d["work"].shape[1], d["work"].shape[0]),
                       interpolation=cv2.INTER_AREA)
        cf = d["cf"]
        b = cf["boxes"]
        lab = np.array([g[y0:y1, x0:x1].mean() >= frac for x0, y0, x1, y1 in b], np.uint8)
        X.append(cf["X"])
        y.append(lab)
    return np.concatenate(X), np.concatenate(y)


def main():
    ART.mkdir(parents=True, exist_ok=True)
    t = time.time()
    pr = Prioritizer()
    Xc, yc = collect_cells("train", pr)
    np.savez(ART / "cells_train.npz", X=Xc, y=yc)
    m = InformativenessModel().fit(Xc, yc)
    m.save(ART / "informativeness.json")
    print("cells", Xc.shape, yc.mean(), f"{time.time() - t:.0f}s")
    print(dict(zip(FEATURE_NAMES, np.round(m.coef, 3))), round(m.intercept, 3))


if __name__ == "__main__":
    main()
