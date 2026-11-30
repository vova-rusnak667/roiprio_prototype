"""Метрики оцінювання точності сегментації, покриття та ранжування."""
import numpy as np
import cv2


def components(mask):
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return [lab == i for i in range(1, n)]


def roi_union(rois, shape):
    m = np.zeros(shape, bool)
    for r in rois:
        m[r.y0:r.y1, r.x0:r.x1] = True
    return m


def coverage(gt_comps, union, thr=0.5):
    """Частка уражень, щонайменше thr пікселів яких потрапили в ROI."""
    if not gt_comps:
        return None
    return float(np.mean([(union & g).sum() / g.sum() >= thr for g in gt_comps]))


def pixel_counts(pred, gt):
    tp = int((pred & gt).sum())
    return tp, int((pred & ~gt).sum()), int((~pred & gt).sum())


def lesion_stats(pred, gt_comps, person, min_cov=0.2):
    """Виявлені ураження та хибні компоненти (на постаті / на тлі)."""
    det = sum((pred & g).sum() / g.sum() >= min_cov for g in gt_comps)
    gt_any = np.zeros(pred.shape, bool)
    for g in gt_comps:
        gt_any |= g
    fp_p = fp_b = 0
    for c in components(pred):
        if (c & gt_any).any():
            continue
        if (c & person).sum() >= 0.5 * c.sum():
            fp_p += 1
        else:
            fp_b += 1
    return int(det), fp_p, fp_b


def first_hit_rank(rois, gt_comps, thr=0.5):
    """Ранг першої ROI, що містить ураження (None, якщо такої немає)."""
    for r in rois:
        for g in gt_comps:
            if g[r.y0:r.y1, r.x0:r.x1].sum() >= thr * g.sum():
                return r.rank
    return None


def ndcg(rois, gt_comps, wound_weights, k=5, thr=0.5):
    """nDCG@k з релевантністю ROI, що дорівнює клінічній вазі уражень у ній."""
    rel = []
    for r in rois[:k]:
        w = [wound_weights[i] for i, g in enumerate(gt_comps)
             if g[r.y0:r.y1, r.x0:r.x1].sum() >= thr * g.sum()]
        rel.append(max(w) if w else 0.0)
    dcg = sum(v / np.log2(i + 2) for i, v in enumerate(rel))
    ideal = sorted(wound_weights, reverse=True)[:k]
    idcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
    return dcg / idcg if idcg > 0 else None
