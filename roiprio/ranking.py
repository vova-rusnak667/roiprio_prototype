"""Оцінювання інформативності, ранжування та формування областей інтересу."""
from dataclasses import dataclass, asdict
import json
import numpy as np
import cv2

from . import config as C
from .features import FEATURE_NAMES


class InformativenessModel:
    """Логістична модель імовірності наявності ураження в комірці.

    Ваги ознак навчаються на навчальній вибірці; модель зберігається в JSON,
    що забезпечує прозорість та відтворюваність коефіцієнтів.
    """

    def __init__(self, mean=None, scale=None, coef=None, intercept=0.0):
        self.mean, self.scale, self.coef, self.intercept = mean, scale, coef, intercept

    def fit(self, X, y, C_reg=1.0):
        from sklearn.linear_model import LogisticRegression
        self.mean = X.mean(0)
        self.scale = X.std(0) + 1e-6
        lr = LogisticRegression(C=C_reg, class_weight="balanced", max_iter=2000)
        lr.fit((X - self.mean) / self.scale, y)
        self.coef, self.intercept = lr.coef_[0], float(lr.intercept_[0])
        return self

    def predict(self, X):
        z = ((X - self.mean) / self.scale) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"features": FEATURE_NAMES, "mean": self.mean.tolist(),
                       "scale": self.scale.tolist(), "coef": self.coef.tolist(),
                       "intercept": self.intercept}, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf8") as f:
            d = json.load(f)
        return cls(np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]), d["intercept"])


@dataclass
class ROI:
    rank: int
    x0: int
    y0: int
    x1: int
    y1: int
    score: float
    priority: float
    region: str
    cells: int

    def to_dict(self):
        return asdict(self)


def priority(prob, region, lam):
    """Пріоритет комірки: P = I * (lam + (1 - lam) * w(r))."""
    w = np.asarray(C.ANATOMICAL_WEIGHT, np.float32)[region]
    return prob * (lam + (1.0 - lam) * w)


def select_cells(prio, prob, areas, person_area, p: C.MethodParams, budget=None):
    """Відбір комірок: фіксований бюджет площі або адаптивний поріг tau."""
    order = np.argsort(-prio)
    cum = np.cumsum(areas[order]) / max(person_area, 1)
    sel = np.zeros(len(prio), bool)
    if budget is not None:                       # режим фіксованого бюджету
        k = int(np.searchsorted(cum, budget) + 1)
        sel[order[:k]] = True
        return sel
    k_min = int(np.searchsorted(cum, p.budget_min) + 1)
    k_max = int(np.searchsorted(cum, p.budget_max) + 1)
    k_tau = int((prob[order] >= p.tau).sum())
    sel[order[: max(k_min, min(k_tau, k_max))]] = True
    return sel


def build_rois(cf, sel, prob, prio, scale, full_shape, p: C.MethodParams):
    """Об'єднує відібрані комірки у прямокутні ROI та впорядковує їх за пріоритетом.

    Сусідні комірки зливаються морфологічним замиканням сітки; компонента з
    низьким коефіцієнтом заповнення габаритного прямокутника розбивається на
    макроблоки, щоб не включати до аналізу порожні проміжки між комірками.
    """
    ny, nx = cf["grid"]
    s = cf["s"]
    core = np.zeros((ny, nx), np.uint8)
    gp = np.zeros((ny, nx), np.float32)
    gs = np.zeros((ny, nx), np.float32)
    gr = np.full((ny, nx), -1, np.int16)
    core[cf["iy"][sel], cf["ix"][sel]] = 1
    gp[cf["iy"], cf["ix"]] = prio
    gs[cf["iy"], cf["ix"]] = prob
    gr[cf["iy"], cf["ix"]] = cf["region"]
    k = 2 * p.context_cells + 1
    merged = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) | core
    n, lab = cv2.connectedComponents(merged, connectivity=8)
    boxes = []
    for c in range(1, n):
        cy, cx = np.nonzero((lab == c) & (core > 0))
        if len(cy) == 0:
            continue
        by0, by1, bx0, bx1 = cy.min(), cy.max() + 1, cx.min(), cx.max() + 1
        fill = len(cy) / ((by1 - by0) * (bx1 - bx0))
        if fill >= p.min_fill or max(by1 - by0, bx1 - bx0) <= p.tile_cells:
            boxes.append((by0, by1, bx0, bx1))
            continue
        t = p.tile_cells
        for ty in range(by0, by1, t):
            for tx in range(bx0, bx1, t):
                m = (cy >= ty) & (cy < ty + t) & (cx >= tx) & (cx < tx + t)
                if m.any():
                    boxes.append((cy[m].min(), cy[m].max() + 1, cx[m].min(), cx[m].max() + 1))
    H, W = full_shape
    rois = []
    for by0, by1, bx0, bx1 in boxes:
        blk = (slice(by0, by1), slice(bx0, bx1))
        cm = core[blk] > 0
        regs = gr[blk][cm]
        regs = regs[regs >= 0]
        reg = int(np.bincount(regs, minlength=12).argmax()) if len(regs) else 3
        X0 = max(0, int(bx0 * s * scale) - p.roi_pad)
        Y0 = max(0, int(by0 * s * scale) - p.roi_pad)
        X1 = min(W, int(bx1 * s * scale) + p.roi_pad)
        Y1 = min(H, int(by1 * s * scale) + p.roi_pad)
        rois.append(ROI(0, X0, Y0, X1, Y1, float(gs[blk][cm].max()), float(gp[blk][cm].max()),
                        C.REGIONS[reg], int(cm.sum())))
    rois.sort(key=lambda r: -r.priority)
    for i, r in enumerate(rois):
        r.rank = i + 1
    return rois
