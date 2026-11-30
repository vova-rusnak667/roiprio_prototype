"""Конвеєр: селекція пріоритетних ділянок і подальший детальний аналіз."""
import time
import numpy as np
import cv2

from . import config as C
from .segmentation import BodyPerception, person_and_skin
from .anatomy import partition
from .features import pixel_maps, cell_features, cell_size, FEATURE_NAMES
from .ranking import InformativenessModel, priority, select_cells, build_rois

SCORERS = ("proposed", "saliency", "color", "random")


class Prioritizer:
    """Реалізує етапи 1–5 методу визначення пріоритетних ділянок."""

    def __init__(self, model_path=None, params=None, perception=None, seed=0):
        self.p = params or C.MethodParams()
        self.perception = perception or BodyPerception()
        self.model = InformativenessModel.load(model_path) if model_path else None
        self.rng = np.random.default_rng(seed)

    def describe(self, rgb_full):
        """Етапи 1–3: робоча копія, сегментація, анатомічний поділ, ознаки комірок."""
        t = {}
        H, W = rgb_full.shape[:2]
        scale = H / self.p.work_height
        t0 = time.perf_counter()
        work = cv2.resize(rgb_full, (int(round(W / scale)), self.p.work_height),
                          interpolation=cv2.INTER_AREA)
        cat, kps = self.perception(work)
        t["perception"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        person, skin = person_and_skin(cat)
        skin_raw = (cat == C.SEG_BODY_SKIN) | (cat == C.SEG_FACE_SKIN)
        regions = partition(person, kps)
        t["partition"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        cell = cell_size(person, self.p)
        maps = pixel_maps(work, person, skin_raw, skin, cell)
        cf = cell_features(maps, person, skin, regions, self.p)
        t["features"] = time.perf_counter() - t0
        return {"work": work, "scale": scale, "cat": cat, "kps": kps, "person": person,
                "skin": skin, "regions": regions, "maps": maps, "cf": cf, "t": t,
                "full_shape": (H, W)}

    def score(self, d, scorer="proposed"):
        X = d["cf"]["X"]
        if scorer == "proposed":
            return self.model.predict(X)
        if scorer == "saliency":
            v = X[:, FEATURE_NAMES.index("s_mean")]
        elif scorer == "color":
            v = X[:, FEATURE_NAMES.index("a_p95")]
        else:
            v = self.rng.random(len(X))
        return (v - v.min()) / (v.max() - v.min() + 1e-9)

    def select(self, d, scorer="proposed", budget=None, use_prior=True):
        """Етапи 4–5: оцінювання, ранжування, відбір комірок, формування ROI."""
        t0 = time.perf_counter()
        cf = d["cf"]
        prob = self.score(d, scorer)
        lam = self.p.lam if use_prior else 1.0
        prio = priority(prob, cf["region"], lam)
        areas = ((cf["boxes"][:, 2] - cf["boxes"][:, 0]) * (cf["boxes"][:, 3] - cf["boxes"][:, 1])
                 * cf["X"][:, FEATURE_NAMES.index("pers_frac")])
        sel = select_cells(prio, prob, areas, d["person"].sum(), self.p, budget)
        rois = build_rois(cf, sel, prob, prio, d["scale"], d["full_shape"], self.p)
        d["t"]["ranking"] = time.perf_counter() - t0
        return {"prob": prob, "prio": prio, "sel": sel, "rois": rois,
                "t_select": sum(d["t"].values())}

    def run(self, rgb_full, scorer="proposed", budget=None):
        d = self.describe(rgb_full)
        s = self.select(d, scorer, budget)
        d.update(s)
        return d
