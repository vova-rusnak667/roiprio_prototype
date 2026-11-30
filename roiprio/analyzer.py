"""Модуль детального аналізу уражень.

Гібридний аналізатор поєднує семантичні ознаки самонавчального трансформера
зору DINOv2-S (патчі 14x14, квантована INT8-версія ONNX) з піксельними ознаками
кольору, контексту та текстури. Класифікація виконується градієнтним бустингом
з кроком дискретизації stride, після чого карта ймовірності інтерполюється
до повної роздільної здатності.
"""
import pickle
import numpy as np
import cv2

from . import config as C

DINO_MODEL = C.MODELS_DIR / "dinov2_small_int8.onnx"
PATCH, TILE = 14, 448
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

AN_FEATURES = ["L", "a", "b", "S", "V",
               "L5", "a5", "b5", "L11", "a11", "b11", "L23", "a23", "b23",
               "sdL11", "sda11", "sdb11", "g", "g11", "da", "dL", "db"]


def pixel_features(rgb):
    """Стек із 22 піксельних ознак кольору, контексту та текстури (H, W, 22)."""
    f = rgb.astype(np.float32) / 255.0
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
    chans = [lab[..., 0], lab[..., 1], lab[..., 2], hsv[..., 1], hsv[..., 2]]
    boxes = {}
    for k in (5, 11, 23):
        bl = cv2.blur(lab, (k, k))
        boxes[k] = bl
        chans += [bl[..., 0], bl[..., 1], bl[..., 2]]
    sq = cv2.blur(lab * lab, (11, 11))
    sd = np.sqrt(np.maximum(sq - boxes[11] ** 2, 0))
    chans += [sd[..., 0], sd[..., 1], sd[..., 2]]
    L = lab[..., 0]
    g = np.sqrt(cv2.Sobel(L, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(L, cv2.CV_32F, 0, 1) ** 2)
    chans += [g, cv2.blur(g, (11, 11))]
    d = boxes[5] - boxes[23]
    chans += [d[..., 1], d[..., 0], d[..., 2]]
    return np.stack(chans, -1)


class DinoEncoder:
    """Обчислення патч-ознак DINOv2-S для фрагмента довільного розміру (тайлами 448x448)."""

    def __init__(self, path=DINO_MODEL, threads=2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        H, W = int(np.ceil(h / PATCH)) * PATCH, int(np.ceil(w / PATCH)) * PATCH
        x = cv2.copyMakeBorder(rgb, 0, H - h, 0, W - w, cv2.BORDER_REFLECT)
        x = ((x.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        out = np.zeros((H // PATCH, W // PATCH, 384), np.float32)
        for y0 in range(0, H, TILE):
            for x0 in range(0, W, TILE):
                t = x[:, :, y0:y0 + TILE, x0:x0 + TILE]
                gh, gw = t.shape[2] // PATCH, t.shape[3] // PATCH
                tok = self.sess.run(None, {"pixel_values": np.ascontiguousarray(t)})[0][0, 1:]
                out[y0 // PATCH:y0 // PATCH + gh, x0 // PATCH:x0 // PATCH + gw] = tok.reshape(gh, gw, 384)
        return out


class InjuryAnalyzer:
    """Гібридний класифікатор пікселів (DINOv2-S + піксельні ознаки + бустинг)."""

    def __init__(self, params: C.AnalyzerParams = None, model=None, pca=None, encoder=None):
        self.p = params or C.AnalyzerParams()
        self.model, self.pca = model, pca
        self.encoder = encoder or DinoEncoder()

    # --- ознаки ---------------------------------------------------------
    def deep_grid(self, rgb):
        """Патч-ознаки, спроєктовані на головні компоненти (gh, gw, k)."""
        tok = self.encoder(rgb)
        gh, gw, _ = tok.shape
        z = (tok.reshape(-1, 384) - self.pca["mean"]) @ self.pca["comp"].T
        return z.reshape(gh, gw, -1).astype(np.float32)

    def features(self, rgb, grid=None):
        """Повний стек ознак для фрагмента: піксельні + інтерпольовані глибокі."""
        if grid is None:
            grid = self.deep_grid(rgb)
        h, w = rgb.shape[:2]
        gh, gw, k = grid.shape
        up = np.concatenate([cv2.resize(grid[..., i:i + 4], (gw * PATCH, gh * PATCH),
                                        interpolation=cv2.INTER_LINEAR).reshape(gh * PATCH, gw * PATCH, -1)
                             for i in range(0, k, 4)], -1)[:h, :w]
        return np.concatenate([pixel_features(rgb), up], -1)

    # --- навчання та збереження ----------------------------------------------
    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, max_leaf_nodes=48,
            l2_regularization=1.0, random_state=0)
        self.model.fit(X, y)
        return self

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "pca": self.pca, "params": self.p}, f)

    @classmethod
    def load(cls, path, params=None):
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(params or d["params"], d["model"], d["pca"])

    # --- застосування ---------------------------------------------------------
    def _prob_crop(self, rgb):
        st = self.p.stride
        F = self.features(rgb)
        sub = F[st // 2::st, st // 2::st]
        gh, gw = sub.shape[:2]
        prob = self.model.predict_proba(sub.reshape(-1, F.shape[-1]))[:, 1].reshape(gh, gw)
        return cv2.resize(prob.astype(np.float32), (rgb.shape[1], rgb.shape[0]),
                          interpolation=cv2.INTER_LINEAR)

    def probability(self, rgb, rois=None, pad=28):
        """Карта ймовірності для всього кадру (rois=None) або лише для ROI.

        Повертає карту та частку площі кадру, яку фактично оброблено.
        """
        H, W = rgb.shape[:2]
        if rois is None:
            return self._prob_crop(rgb), 1.0
        prob = np.zeros((H, W), np.float32)
        done = np.zeros((H, W), bool)
        for r in rois:
            x0, y0 = max(0, r.x0 - pad), max(0, r.y0 - pad)
            x1, y1 = min(W, r.x1 + pad), min(H, r.y1 + pad)
            pc = self._prob_crop(rgb[y0:y1, x0:x1])
            sl = (slice(r.y0, r.y1), slice(r.x0, r.x1))
            prob[sl] = np.maximum(prob[sl], pc[r.y0 - y0:r.y1 - y0, r.x0 - x0:r.x1 - x0])
            done[y0:y1, x0:x1] = True
        return prob, float(done.mean())

    def segment(self, prob):
        """Порогова сегментація з морфологічною фільтрацією та відсіюванням дрібних компонент."""
        m = (prob >= self.p.threshold).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= self.p.min_area
        return keep[lab]
